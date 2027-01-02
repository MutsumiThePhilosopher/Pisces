"""A local text desktop driven by the action and perception streams of Pisces P0."""

import argparse
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import re
import sqlite3
import threading
import time

from . import pisces_3stream_p0 as p0


HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE.parent / '.pisces' / 'text-desktop' / 'notes.sqlite3'
DESK_CHECKPOINT = DEFAULT_DATA.parent / 'p0-desk'
KEY = re.compile(r'[a-z][a-z0-9]{0,15}\Z')
BODY_LIMIT = 512
FEEDBACK_TOKENS = 8
HELP = '''show                  show notes and the current selection
edit NAME TEXT        create or edit a note
find NAME             ask P0 to open and read a note
set NAME TEXT         ask P0 to write to an existing note
watch NAME            ask P0 to look up a note after it changes
streams               show the latest perception, thought and action streams
wait                  wait for the current task
stop                  end the current task
quit                  close the desktop'''


def task_prompt(kind, key, value=None):
    if kind == 'find':
        return f'Find the code for {key}.\n'
    if kind == 'set':
        return f'Set the code for {key} to {value}.\n'
    if kind == 'watch':
        return f'Watch for a change to {key}.\n'
    raise ValueError('Unknown task.')


def validate_key(key):
    if not KEY.fullmatch(key):
        raise ValueError('Start the 1–16 character note name with a lowercase ASCII letter, followed by letters or digits.')


def validate_body(body):
    if not body or len(body) > BODY_LIMIT or not body.isprintable():
        raise ValueError('Use one printable line of 1–512 characters.')


@dataclass(frozen=True)
class Note:
    key: str
    body: str
    revision: int


class StaleNote(ValueError):
    pass


class NoteStore:
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        with self.db:
            self.db.execute('''CREATE TABLE IF NOT EXISTS notes (
                key TEXT PRIMARY KEY, body TEXT NOT NULL, revision INTEGER NOT NULL
            )''')

    def get(self, key):
        with self.lock:
            row = self.db.execute('SELECT key, body, revision FROM notes WHERE key = ?', (key,)).fetchone()
        return Note(*row) if row else None

    def all(self):
        with self.lock:
            rows = self.db.execute('SELECT key, body, revision FROM notes ORDER BY key').fetchall()
        return [Note(*row) for row in rows]

    def put(self, key, body, expected=None):
        validate_key(key)
        validate_body(body)
        with self.lock, self.db:
            # Reserve the write transaction before checking the revision.
            self.db.execute('BEGIN IMMEDIATE')
            previous = self.get(key)
            if expected is not None and (previous is None or previous.revision != expected):
                raise StaleNote(key)
            if previous and previous.body == body:
                return previous, False
            revision = previous.revision + 1 if previous else 1
            self.db.execute('''INSERT INTO notes VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET body = excluded.body, revision = excluded.revision''',
                (key, body, revision))
            return Note(key, body, revision), True

    def close(self):
        with self.lock:
            self.db.close()


@dataclass
class Frame:
    kind: str
    text: str
    tokens: deque
    queued_at: int
    due: int
    key: str | None = None
    first_row: int | None = None


class Perception:
    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.silent = tokenizer.eos_token_id
        self.special = set(tokenizer.all_special_ids)
        self.pending = []
        self.active = None

    def encode(self, text):
        tokens = p0.encode(self.tok, text)
        if not tokens or self.special.intersection(tokens):
            raise ValueError('The text contains a reserved model token.')
        return tokens

    def push(self, kind, text, row, *, delay=0, key=None):
        tokens = self.encode(text)
        if kind != 'task' and len(tokens) > FEEDBACK_TOKENS:
            raise ValueError(f'Perception frame exceeds {FEEDBACK_TOKENS} tokens.')
        if kind == 'change':
            self.pending = [f for f in self.pending if not (f.kind == kind and f.key == key)]
        self.pending.append(Frame(kind, text, deque(tokens), row, row + delay, key))

    def take(self, row):
        if self.active is None:
            for index, candidate in enumerate(self.pending):
                if candidate.due <= row:
                    self.active = self.pending.pop(index)
                    self.active.first_row = row
                    break
        if self.active is None:
            return self.silent, None
        token = self.active.tokens.popleft()
        if self.active.tokens:
            return token, None
        completed, self.active = self.active, None
        return token, completed

    def page(self, body, number):
        for page in range(1, number + 1):
            complete = f'result:{body}\n'
            if len(self.encode(complete)) <= FEEDBACK_TOKENS:
                return complete if page == number else 'err:page\n'
            # Find a character boundary that fits even for multibyte text.
            size = 1
            for cut in range(2, len(body) + 1):
                if len(self.encode(f'more:{body[:cut]}\n')) <= FEEDBACK_TOKENS:
                    size = cut
                else:
                    break
            if size < len(body) and body[size] != ' ':
                word_boundary = body.rfind(' ', 0, size)
                if word_boundary > 0:
                    size = word_boundary + 1
            if page == number:
                return f'more:{body[:size]}\n'
            body = body[size:]
        return 'err:page\n'


class ActionLines:
    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.ids = []
        self.consumed = 0
        self.first_row = None

    def push(self, token, row):
        if token == self.tok.eos_token_id:
            return []
        if self.first_row is None:
            self.first_row = row
        self.ids.append(token)
        text = self.tok.decode(self.ids, clean_up_tokenization_spaces=False)
        end = text.rfind('\n') + 1
        if end <= self.consumed:
            return []
        lines = text[self.consumed:end - 1].split('\n')
        framed = [(line, self.first_row if index == 0 else row) for index, line in enumerate(lines)]
        self.consumed = end
        self.first_row = row if end < len(text) else None
        return framed


class P0Model:
    def __init__(self, args):
        self.torch, self.model, self.tok, self.channel = p0.load_checkpoint(args, local=True)
        self.device = args.device
        self.cache_kw = p0.cache_argument(self.model)

    def predictor(self):
        past = None

        def predict(rows):
            nonlocal past
            with self.torch.inference_mode():
                row = self.torch.tensor([rows[-1]], dtype=self.torch.long, device=self.device)
                logits, past = p0.cached_row_forward(self.model, self.channel, row, len(rows) - 1,
                                                    past, self.cache_kw)
                return logits[0].argmax(-1).tolist()

        return predict


class Session:
    def __init__(self, model, notes, kind, key, value=None, *, delay=8, rows=96, report=None):
        validate_key(key)
        if kind == 'set':
            validate_body(value or '')
        self.model = model
        self.notes = notes
        self.kind = kind
        self.key = key
        self.delay = delay
        self.max_rows = rows
        self.report = report
        self.lock = threading.RLock()
        self.wake = threading.Event()
        self.stop = threading.Event()
        self.inbox = Perception(model.tok)
        prompt = task_prompt(kind, key, value)
        if kind == 'set':
            minimum = len(self.inbox.encode(prompt)) + len(self.inbox.encode(f'write:{key}:{value}\n'))
            if minimum + delay + 8 >= rows:
                raise ValueError('The write task exceeds the inference window. Use shorter text or more rows.')
        self.inbox.push('task', prompt, 0)
        self.actions = ActionLines(model.tok)
        self.thought = []
        self.thought_rows = []
        self.perceived = []
        self.trace = []
        self.row = 0
        self.focus = None
        self.revisions = {}
        initial = notes.get(key)
        if initial is not None:
            self.revisions[key] = initial.revision
        self.answer = None
        self.change_seen = False
        self.last_receipt_row = None
        self.started = time.perf_counter()

    def event(self, event, **fields):
        record = dict(event=event, row=self.row, seconds=round(time.perf_counter() - self.started, 4), **fields)
        self.trace.append(record)
        if self.report:
            self.report(record)

    def edit(self, key, body):
        with self.lock:
            self.inbox.encode(body)
            note, changed = self.notes.put(key, body)
            if changed and self.answer is None and not self.stop.is_set():
                notice = f'change:{key}\n'
                if len(self.inbox.encode(notice)) > FEEDBACK_TOKENS:
                    notice = 'change\n'
                self.inbox.push('change', notice, self.row, key=key)
                self.event('external_edit', key=key, revision=note.revision)
                self.wake.set()
            return note

    def receipt(self, text):
        self.inbox.push('receipt', text, self.row, delay=self.delay)

    def read(self, key, page=1):
        validate_key(key)
        note = self.notes.get(key)
        if not note:
            self.receipt('err:note\n')
            return
        self.focus = key
        self.revisions[key] = note.revision
        self.event('read', key=key, page=page, revision=note.revision)
        self.receipt(self.inbox.page(note.body, page))

    def write(self, key, body):
        validate_key(key)
        self.inbox.encode(body)
        previous = self.notes.get(key)
        if previous is None:
            self.receipt('err:note\n')
            return
        note, changed = self.notes.put(key, body, expected=self.revisions.get(key, previous.revision))
        self.revisions[key] = note.revision
        self.focus = key
        self.event('write', key=key, changed=changed, revision=note.revision)
        self.receipt('ok\n')

    def dispatch(self, line, first_row):
        self.event('action', text=line, first_row=first_row)
        command, _, payload = line.partition(':')
        try:
            if command == 'lookup':
                self.read(payload)
            elif command == 'read':
                key, _, page = payload.partition(':')
                if not re.fullmatch(r'[1-9][0-9]{0,2}', page) or int(page) > BODY_LIMIT:
                    raise ValueError('Invalid page.')
                self.read(key, int(page))
            elif command == 'write':
                key, _, body = payload.partition(':')
                self.write(key, body)
            elif command == 'answer':
                validate_body(payload)
                undelivered = any(f.kind == 'receipt' for f in self.inbox.pending)
                if self.inbox.active and self.inbox.active.kind == 'receipt':
                    undelivered = True
                too_soon = self.last_receipt_row is not None and first_row < self.last_receipt_row + 2
                if undelivered or too_soon or (self.kind == 'watch' and not self.change_seen):
                    self.event('premature_answer', text=payload, first_row=first_row)
                    return
                self.answer = payload
                self.event('answer', text=payload, first_row=first_row)
            else:
                raise ValueError('Unknown command.')
        except StaleNote:
            self.event('rejected', reason='stale')
            self.receipt('err:stale\n')
        except (ValueError, sqlite3.Error) as exc:
            self.event('rejected', reason=str(exc))
            self.receipt('err:cmd\n')

    def run(self, before_step=None, *, wait_for_change=False):
        silence = self.inbox.silent
        rows = [[silence] * p0.C]
        predict = self.model.predictor()
        for row in range(1, self.max_rows):
            if before_step:
                before_step(self, row)
            if self.stop.is_set():
                break
            # A watcher can wait without spending its short inference window on silence.
            if wait_for_change and self.kind == 'watch' and row >= 24 and not self.change_seen:
                with self.lock:
                    pending = self.inbox.active is not None or bool(self.inbox.pending)
                    if not pending and not self.stop.is_set():
                        self.wake.clear()
                        self.event('waiting_for_change')
                if not pending and not self.stop.is_set():
                    self.wake.wait()
                if self.stop.is_set():
                    break
            thought, action = predict(rows)
            with self.lock:
                if self.stop.is_set():
                    break
                self.row = row
                token, complete = self.inbox.take(row)
                rows.append([token, thought, action])
                if thought != silence:
                    self.thought.append(thought)
                    self.thought_rows.append(row)
                if token != silence:
                    self.perceived.append(token)
                if complete:
                    self.event('perception', kind=complete.kind, text=complete.text,
                               tokens=row - complete.first_row + 1,
                               wait_rows=complete.first_row - complete.queued_at)
                    if complete.kind == 'change' and complete.key == self.key:
                        self.change_seen = True
                    if complete.kind == 'receipt':
                        self.last_receipt_row = row
                for line, first_row in self.actions.push(action, row):
                    self.dispatch(line, first_row)
                    if self.answer is not None:
                        break
                if self.answer is not None:
                    break
        self.event('ended', reason='answered' if self.answer is not None else
                   'stopped' if self.stop.is_set() else 'row limit', perception_tokens=len(self.perceived))
        return self.answer

    def cancel(self):
        with self.lock:
            self.stop.set()
            self.wake.set()

    def streams(self):
        with self.lock:
            return {name: self.model.tok.decode(ids, clean_up_tokenization_spaces=False)
                    for name, ids in [('perception', self.perceived), ('thought', self.thought),
                                      ('action', self.actions.ids)]}


def show_report(event):
    if event['event'] == 'answer':
        print(f"\nP0: {event['text']}", flush=True)
    elif event['event'] == 'read':
        print(f"\nP0 opened {event['key']} (page {event['page']}).", flush=True)
    elif event['event'] == 'write':
        print(f"\nP0 saved {event['key']} (revision {event['revision']}).", flush=True)
    elif event['event'] == 'rejected':
        print(f"\nP0 tool error: {event['reason']}", flush=True)
    elif event['event'] == 'ended':
        print(f"\nP0 {event['reason']} after {event['row']} steps, "
              f"{event['perception_tokens']} perception tokens.", flush=True)
    elif event['event'] == 'waiting_for_change':
        print('\nP0 is waiting for an edit.', flush=True)


def desktop(args):
    model = P0Model(args)
    notes = NoteStore(args.data)
    session = worker = None
    print(HELP)
    try:
        while True:
            command, _, tail = input('desk> ').lstrip().partition(' ')
            key, _, value = tail.partition(' ')
            active = worker is not None and worker.is_alive()
            try:
                if command == 'quit':
                    break
                if command == 'help':
                    print(HELP)
                elif command == 'show':
                    for note in notes.all():
                        focus = '*' if session and session.focus == note.key else ' '
                        print(f'{focus} {note.key}  {note.body}')
                elif command == 'edit':
                    if active:
                        session.edit(key, value)
                    else:
                        Perception(model.tok).encode(value)
                        notes.put(key, value)
                    print(f'Saved {key}.')
                elif command in {'find', 'set', 'watch'}:
                    if active:
                        raise ValueError('Wait for the current task or stop it first.')
                    session = Session(model, notes, command, key, value if command == 'set' else None,
                                      delay=args.delay, rows=args.rows, report=show_report)
                    worker = threading.Thread(target=session.run, kwargs={'wait_for_change': True})
                    worker.start()
                elif command == 'streams' and session:
                    for name, stream in session.streams().items():
                        print(f'{name}: {stream.rstrip()}')
                elif command == 'wait' and active:
                    worker.join()
                elif command == 'stop' and active:
                    session.cancel()
                    worker.join()
                elif command not in {'streams', 'wait', 'stop', ''}:
                    print('Unknown command. Type help.')
            except (ValueError, sqlite3.Error) as exc:
                print(f'Error: {exc}')
    except (EOFError, KeyboardInterrupt):
        print()
    finally:
        if worker and worker.is_alive():
            session.cancel()
            worker.join()
        notes.close()


def model_options(parser):
    default_checkpoint = DESK_CHECKPOINT if (DESK_CHECKPOINT / 'config.json').exists() else HERE / 'p0'
    parser.add_argument('--checkpoint', dest='out', type=Path, default=default_checkpoint)
    parser.add_argument('--device', default='cpu', choices=('cpu', 'cuda'))
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--rows', type=int, default=96)
    parser.add_argument('--delay', type=int, default=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_options(parser)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    if args.rows < 32 or args.delay < 1 or args.threads < 1:
        parser.error('Use at least 32 rows, one delay step and one thread.')
    desktop(args)


if __name__ == '__main__':
    main()
