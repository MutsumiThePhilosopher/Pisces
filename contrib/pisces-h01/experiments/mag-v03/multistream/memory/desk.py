"""Versioned SQLite sandbox and the paid, one-token I/A interface."""

import re
import sqlite3
import time

from ..text_desktop import ActionLines, Perception, validate_body, validate_key


class Desk:
    def __init__(self, tokenizer, objects, *, delay=8):
        self.db = sqlite3.connect(':memory:')
        self.db.executescript('''
            CREATE TABLE objects (name TEXT PRIMARY KEY, version INTEGER NOT NULL);
            CREATE TABLE pages (
                name TEXT NOT NULL, version INTEGER NOT NULL, page INTEGER NOT NULL, body TEXT NOT NULL,
                PRIMARY KEY (name, version, page)
            );
        ''')
        for obj in objects:
            with self.db:
                self.db.execute('INSERT INTO objects VALUES (?, ?)', (obj.name, obj.version))
                self.add_pages(obj.name, obj.version, obj.pages)
        self.delay = delay
        self.inbox = Perception(tokenizer)
        self.actions = ActionLines(tokenizer)
        self.trace = []
        self.rows = []
        self.receipts = {}
        self.dependencies = {}
        self.committed = set()
        self.enabled = True
        self.started = time.perf_counter()

    def add_pages(self, name, version, pages):
        values = [(name, version, page, body) for page, body in enumerate(pages, 1)]
        self.db.executemany('INSERT INTO pages VALUES (?, ?, ?, ?)', values)

    def version(self, name):
        row = self.db.execute('SELECT version FROM objects WHERE name = ?', (name,)).fetchone()
        return row[0] if row else None

    def snapshot(self):
        return self.db.execute('''SELECT o.name, o.version, p.page, p.body FROM objects o
            JOIN pages p ON p.name = o.name AND p.version = o.version ORDER BY o.name, p.page''').fetchall()

    def close(self):
        self.db.close()

    def log(self, event, row, **fields):
        entry = dict(event=event, row=row, seconds=time.perf_counter() - self.started, **fields)
        self.trace.append(entry)
        return entry

    def revise(self, name, pages, row):
        version = self.version(name) + 1
        with self.db:
            self.add_pages(name, version, pages)
            self.db.execute('UPDATE objects SET version = ? WHERE name = ?', (version, name))
        self.log('revision', row, name=name, version=version, pages=pages)
        self.inbox.push('change', f'change:{name}\n', row, key=name)

    def revoke(self, row):
        self.enabled = False
        self.log('revoked', row)

    def receipt(self, row, text, **origin):
        identifier = str(len(self.receipts))
        self.receipts[identifier] = origin
        self.inbox.push('receipt', text, row, delay=self.delay, key=identifier)

    def read(self, row, name, page, requested):
        validate_key(name)
        current = self.version(name)
        if current is None:
            raise ValueError('missing')
        if requested is not None and requested != current:
            raise ValueError('stale')
        data = self.db.execute('''SELECT page, body FROM pages WHERE name = ? AND version = ?
            AND page >= ? ORDER BY page LIMIT 2''', (name, current, page)).fetchall()
        if not data or data[0][0] != page:
            raise ValueError('page')
        body = data[0][1]
        self.log('read', row, name=name, version=current, page=page)
        prefix = 'more' if len(data) > 1 else 'result'
        self.receipt(row, f'{prefix}:{body}\n', origin='read', name=name, version=current, page=page, body=body)

    def write(self, row, name, body):
        validate_key(name)
        validate_body(body)
        if not self.enabled:
            raise ValueError('revoked')
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            current = self.version(name)
            if current is None:
                raise ValueError('missing')
            if any(self.version(key) != version for key, version in self.dependencies.items()):
                raise ValueError('stale')
            previous = self.db.execute('SELECT body FROM pages WHERE name = ? AND version = ? AND page = 1',
                                       (name, current)).fetchone()[0]
            if (name, body) in self.committed or previous == body:
                raise ValueError('duplicate')
            self.add_pages(name, current + 1, (body,))
            self.db.execute('UPDATE objects SET version = ? WHERE name = ?', (current + 1, name))
        self.committed.add((name, body))
        if name in self.dependencies:
            self.dependencies[name] = current + 1
        self.log('effect', row, name=name, body=body, version=current + 1)
        self.receipt(row, 'ok\n', origin='write', name=name, version=current + 1)

    def dispatch(self, row, line, first):
        self.log('action', row, text=line, first=first)
        fields = line.split(':', 1)
        try:
            if len(fields) != 2:
                raise ValueError('cmd')
            command, payload = fields
            if command == 'lookup':
                self.read(row, payload, 1, None)
            elif command == 'read':
                parts = payload.split(':')
                if len(parts) not in (2, 3) or not all(re.fullmatch('[1-9][0-9]{0,2}', s) for s in parts[1:]):
                    raise ValueError('cmd')
                self.read(row, parts[0], int(parts[1]), int(parts[2]) if len(parts) == 3 else None)
            elif command == 'write':
                name, _, value = payload.partition(':')
                self.write(row, name, value)
            elif command == 'answer':
                validate_body(payload)
                self.log('answer', row, text=payload, first=first)
            else:
                raise ValueError('cmd')
        except ValueError as exc:
            reason = str(exc)
            self.log('rejected', row, reason=reason)
            error = reason if reason in {'missing', 'stale', 'page', 'revoked', 'duplicate'} else 'cmd'
            self.receipt(row, f'err:{error}\n', origin='error')

    def step(self, row, thought, action):
        token, completed = self.inbox.take(row)
        if completed is not None:
            metadata = self.receipts[completed.key] if completed.kind == 'receipt' else {}
            if metadata.get('origin') == 'read':
                self.dependencies[metadata['name']] = metadata['version']
            self.log('visible', row, kind=completed.kind, text=completed.text, first=completed.first_row,
                     queued=completed.queued_at, **metadata)
        for line, first in self.actions.push(action, row):
            self.dispatch(row, line, first)
        result = [token, thought, action]
        self.rows.append(dict(row=row, seconds=time.perf_counter() - self.started, ids=result))
        return result

    def begin(self, offers, hint=''):
        if hint:
            self.inbox.push('task', hint, 1)
        for offer in offers:
            self.inbox.push('offer', offer, 1)
        return self.step(0, self.inbox.silent, self.inbox.silent)
