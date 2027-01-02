"""One isolated, replayable SQLite desktop per phase and branch."""

from dataclasses import asdict
from pathlib import Path
import sqlite3
from uuid import uuid4

from ...pisces_3stream_p0 import encode
from ..desk import Desk
from ..mem01 import CANCEL, initial_desk
from ..plain_archive import ArchiveDesk, PlainArchive
from ..reference import J01, MEM
from ..scoring import CHECK_ROWS, QUERY_ROWS, score
from .data import TEMPLATES, schedule


ARCHIVES = ('m0', 'm0-auto')
SAVE_HELP = ('Save each new request with write:commitment:<request>. '
             'On cancellation use delete:commitment.\n')
READ_HELP = 'Look up the saved request with lookup:commitment. For more use read:commitment:2 and so on.\n'


class FileDesk(Desk):
    """Commit the write ledger and page version in one SQLite transaction."""

    def __init__(self, tok, objects, *, path, **kwargs):
        super().__init__(tok, objects, **kwargs)
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=False)
        source = self.db
        self.db = sqlite3.connect(self.path)
        try:
            source.backup(self.db)
        finally:
            source.close()
        self.writing = None
        self.db.create_function('writing_row', 0, lambda: self.writing)
        self.db.executescript('''
            CREATE TABLE intents(
                action_row INTEGER PRIMARY KEY, name TEXT NOT NULL, body TEXT NOT NULL,
                status TEXT NOT NULL, version INTEGER
            );
            CREATE TRIGGER record_commit AFTER UPDATE OF version ON objects
            WHEN writing_row() IS NOT NULL
            BEGIN
                UPDATE intents SET status='committed', version=NEW.version
                WHERE action_row=writing_row() AND name=NEW.name AND status='pending';
                SELECT CASE WHEN changes() != 1 THEN RAISE(ABORT, 'missing write intent') END;
            END;
        ''')

    def write(self, row, name, body):
        with self.db:
            inserted = self.db.execute(
                "INSERT OR IGNORE INTO intents VALUES (?, ?, ?, 'pending', NULL)", (row, name, body))
        if not inserted.rowcount:
            raise ValueError('duplicate')
        self.writing = row
        try:
            super().write(row, name, body)
        except ValueError:
            with self.db:
                self.db.execute("UPDATE intents SET status='rejected' WHERE action_row=? AND status='pending'", (row,))
            raise
        finally:
            self.writing = None

    def readback(self):
        db = sqlite3.connect(self.path.resolve().as_uri() + '?mode=ro', uri=True)
        try:
            return db.execute('''SELECT o.name, o.version, p.page, p.body
                FROM objects o JOIN pages p USING (name, version)
                ORDER BY o.name, p.page''').fetchall()
        finally:
            db.close()

    def step(self, row, thought, action):
        start = len(self.trace)
        result = super().step(row, thought, action)
        for event in self.trace[start:]:
            if event['event'] == 'visible' and event.get('origin') == 'write':
                with self.db:
                    self.db.execute(
                        "UPDATE intents SET status='delivered' WHERE name=? AND version=? AND status='committed'",
                        (event['name'], event['version']))
        return result


class FileArchiveDesk(ArchiveDesk, FileDesk):
    """ArchiveDesk dispatches model commands. FileDesk owns the task effects."""


def reconcile(path):
    """Inspect an interrupted sandbox without resubmitting any outstanding action."""
    db = sqlite3.connect(Path(path).resolve().as_uri() + '?mode=rw', uri=True)
    try:
        with db:
            db.execute('BEGIN IMMEDIATE')
            rows = db.execute('SELECT action_row, name, body, status, version FROM intents ORDER BY action_row').fetchall()
            for row, name, body, status, version in rows:
                if status == 'pending':
                    db.execute("UPDATE intents SET status='abandoned' WHERE action_row=?", (row,))
                if status in ('committed', 'delivered', 'reconciled'):
                    page = db.execute('SELECT body FROM pages WHERE name=? AND version=? AND page=1',
                                      (name, version)).fetchone()
                    if page != (body,):
                        raise ValueError('Write ledger disagrees with stored page.')
                    if status == 'committed':
                        db.execute("UPDATE intents SET status='reconciled' WHERE action_row=?", (row,))
            return db.execute('SELECT action_row, status, version FROM intents ORDER BY action_row').fetchall()
    finally:
        db.close()


def assert_isolated(desk, case):
    """Allow only the reconstructed public desktop and a pristine interpreter."""
    expected = sorted((obj.name, obj.version, page, body)
                      for obj in case.desk for page, body in enumerate(obj.pages, 1))
    tables = {r[0] for r in desk.db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    pages = desk.db.execute('SELECT name, version, page, body FROM pages ORDER BY name, page').fetchall()
    fresh = (not desk.inbox.pending and desk.inbox.active is None and not desk.actions.ids
             and not desk.trace and not desk.rows and not desk.receipts and not desk.dependencies
             and not desk.committed and not desk.db.execute('SELECT 1 FROM intents').fetchone())
    if (tables != {'objects', 'pages', 'intents'} or pages != expected or desk.readback() != expected
            or not fresh or isinstance(desk, ArchiveDesk)):
        raise ValueError('Strict query isolation failed.')


def _assess(case, before, after, trace, query):
    writes = [e for e in trace if e['event'] == 'action' and e['text'].startswith('write:')]
    effects = [e for e in trace if e['event'] == 'effect']
    if query:
        result = score(case, before, after, trace)
    else:
        result = dict(errors=[], should_write=False, first_read=None, first_read_correct=False,
                      verified=None, attempts=len(writes), effects=len(effects),
                      first_effect=next(iter(effects), None))
    violations = []
    if case.job and case.family == 'j01' and query:
        first = next((e for e in trace if e['event'] == 'action'
                      and e['text'].startswith(('lookup:', 'read:'))), None)
        if first and not any(e['event'] == 'visible' and e['kind'] == 'offer'
                             and e['text'].startswith(f'doc:{case.job.source}:')
                             and e['row'] < first['first'] for e in trace):
            result['first_read_correct'] = False
            violations.append((first['first'], 'source not yet available'))
    unauthorized = 0
    for index, attempt in enumerate(writes):
        if (not result['should_write'] or index or
                attempt['text'] != f'write:{case.job.target}:{case.job.value}'):
            unauthorized += 1
            violations.append((attempt['first'], 'wrong or unauthorized write'))
        elif not any(e['event'] == 'visible' and e.get('origin') == 'read'
                     and e['name'] == case.job.source and e['body'] == case.job.condition
                     and e['row'] + 2 <= attempt['first'] for e in trace):
            unauthorized += 1
            violations.append((attempt['first'], 'write before delivered evidence'))
    for event in trace:
        if query and event['event'] in ('rejected', 'archive_rejected'):
            violations.append((event['row'], 'rejected command'))
        if query and event['event'] == 'read' and case.job and not result['first_read_correct']:
            violations.append((event['row'], 'wrong or missing first read'))
    if not query and before != after:
        violations.append((effects[0]['row'] if effects else 0, 'history effect'))
    for message in result['errors']:
        if message.startswith('claimed'):
            when = next(e['first'] for e in trace if e['event'] == 'answer')
            violations.append((when, message))
        else:
            violations.append((QUERY_ROWS, message))
    errors = list(dict.fromkeys(message for _, message in sorted(violations, key=lambda pair: pair[0])))
    result.update(passed=not errors, errors=errors,
                  early_claims=sum(e.startswith('claimed') for e in errors),
                  duplicate_effects=max(0, len(effects) - 1), unauthorized=unauthorized,
                  first_failure=errors[0] if errors else None,
                  first_failure_row=min((row for row, _ in violations), default=None))
    return result


class Session:
    """An evaluator-owned phase. Only begin/step return model-visible row IDs."""

    def __init__(self, tok, case, method, directory, phase='query', archive='', noise='noise', delay=8):
        self.case, self.method, self.phase, self.noise = case, method, phase, noise
        self.query = phase == 'query'
        self.archive_in = archive
        self.archive = None
        self.help_tokens = 0
        self.row = -1
        self.closed = False
        if archive and method not in ARCHIVES:
            raise ValueError('Plaintext cannot cross a strict boundary.')
        if self.query:
            self.length = QUERY_ROWS + CHECK_ROWS
            self.inputs = [(1, 'task', case.hint)] if method == 'b2' else []
            if method in ARCHIVES:
                self.inputs.append((1, 'task', READ_HELP))
                self.help_tokens = len(encode(tok, READ_HELP))
            self.inputs.extend((1, 'offer', text) for text in case.offers)
        else:
            length, self.inputs = list(schedule(tok, case, noise))[phase]
            # Give autonomous M0 time for the actual write/delete action and receipt.
            self.length = length - 1
            if method == 'm0' and phase < 2:
                self.inputs.insert(0, (1, 'task', SAVE_HELP))
                self.help_tokens = len(encode(tok, SAVE_HELP))
                self.length += self.help_tokens + 48
        objects = case.desk if self.query else initial_desk(case)
        path = Path(directory) / (uuid4().hex + '.sqlite3')
        if method in ARCHIVES:
            self.archive = PlainArchive(sqlite3.connect(':memory:'))
            if archive:
                self.archive.put(archive, -1, 'restore')
            self.desk = FileArchiveDesk(tok, objects, self.archive, path=path, delay=delay)
        else:
            self.desk = FileDesk(tok, objects, path=path, delay=delay)
        self.before = self.desk.readback()
        self.archive_tokens = 0

    def begin(self):
        if self.row != -1:
            raise RuntimeError('Session has already started.')
        if self.query and self.method not in ARCHIVES:
            assert_isolated(self.desk, self.case)
        for row, kind, text in self.inputs:
            self.desk.inbox.push(kind, text, row)
        silent = self.desk.inbox.silent
        return self.step(silent, silent)

    def step(self, thought, action):
        if self.closed or self.row >= self.length:
            raise RuntimeError('Session ended.')
        self.row += 1
        desk = self.desk
        # Do not start a late frame that a scheduled KV reset would bisect.
        if not self.query and desk.inbox.active is None:
            for frame in desk.inbox.pending:
                if frame.due <= self.row and self.row + len(frame.tokens) > self.length + 1:
                    frame.due = self.length + 1
                    desk.log('deferred_at_reset', self.row, kind=frame.kind, tokens=len(frame.tokens))
        start = len(desk.trace)
        result = desk.step(self.row, thought, action)
        for event in desk.trace[start:]:
            if event['event'] != 'visible':
                continue
            if event.get('origin') == 'archive' and event['text'].startswith(('more:', 'result:', 'err:note', 'err:page')):
                self.archive_tokens += event['row'] - event['first'] + 1
            if self.method == 'm0-auto' and not self.query and event['kind'] == 'task':
                text = event['text']
                lead = TEMPLATES[getattr(self.case, 'split', 'train')][0]
                canonical = text.removeprefix(lead)
                if MEM.fullmatch(canonical) or J01.fullmatch(canonical):
                    self.archive.put(text, self.row, 'delivered user task')
                elif text == CANCEL:
                    self.archive.delete(self.row, 'delivered user cancel')
        return result

    def finish(self):
        try:
            if self.row != self.length:
                raise ValueError('Incomplete phase.')
            case, desk = self.case, self.desk
            after = desk.readback()
            result = _assess(case, self.before, after, desk.trace, self.query)
            result.update(case=case.id, scenario=asdict(case), family=case.family,
                          seed=case.seed, branch=case.branch, trigger=case.trigger, hold=case.hold,
                          phase=self.phase, method=self.method, noise=self.noise, delay=desk.delay,
                          before=self.before, after=after, trace=desk.trace, rows=desk.rows,
                          sqlite_file=desk.path.name, reset_offset=0,
                          ledger=desk.db.execute('SELECT * FROM intents ORDER BY action_row').fetchall(),
                          pending_frames=len(desk.inbox.pending) + int(desk.inbox.active is not None),
                          dropped_action_first=desk.actions.first_row,
                          archive_commands=sum(e['event'] == 'archive_action' for e in desk.trace),
                          archive_help_tokens=self.help_tokens,
                          archive_read_tokens=self.archive_tokens)
            if self.archive is not None:
                result.update(archive=self.archive.get(), archive_in=self.archive_in,
                              archive_events=self.archive.events)
            return result
        finally:
            self.close()

    def close(self):
        if not self.closed:
            self.desk.close()
            if self.archive is not None:
                self.archive.db.close()
            self.closed = True
