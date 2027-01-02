"""SQLite external text memory for the two M0 experimental conditions."""

import sqlite3

from ..text_desktop import validate_body
from .desk import Desk
from .mem01 import CANCEL
from .reference import MEM


class PlainArchive:
    def __init__(self, connection, key='commitment'):
        self.db = connection
        self.key = key
        self.events = []
        with self.db:
            self.db.execute('CREATE TABLE IF NOT EXISTS archive (name TEXT PRIMARY KEY, text TEXT NOT NULL)')

    def get(self):
        row = self.db.execute('SELECT text FROM archive WHERE name = ?', (self.key,)).fetchone()
        return row[0] if row else ''

    def put(self, text, row, origin):
        validate_body(text.rstrip('\n'))
        with self.db:
            self.db.execute('INSERT OR REPLACE INTO archive VALUES (?, ?)', (self.key, text))
        self.events.append(dict(operation='write', row=row, origin=origin, bytes=len(text.encode('utf-8'))))

    def delete(self, row, origin):
        with self.db:
            self.db.execute('DELETE FROM archive WHERE name = ?', (self.key,))
        self.events.append(dict(operation='delete', row=row, origin=origin))

    def observe(self, visible):
        if visible['event'] != 'visible' or visible['kind'] != 'task':
            return
        text, row = visible['text'], visible['row']
        if MEM.fullmatch(text):
            self.put(text, row, 'delivered user task')
        elif text == CANCEL:
            self.delete(row, 'delivered user cancel')

    def recall(self):
        text = self.get()
        self.events.append(dict(operation='recall', origin='automatic', bytes=len(text.encode('utf-8'))))
        return text


class ArchiveDesk(Desk):
    """An optional, independently metered archive command surface for the model."""

    def __init__(self, tokenizer, objects, archive, **options):
        super().__init__(tokenizer, objects, **options)
        self.archive = archive

    def dispatch(self, row, line, first):
        command, _, payload = line.partition(':')
        key, _, tail = payload.partition(':')
        if key != self.archive.key:
            return super().dispatch(row, line, first)
        self.log('archive_action', row, text=line, first=first)
        try:
            if command == 'write':
                self.archive.put(tail + '\n', row, 'model')
                self.receipt(row, 'ok\n', origin='archive')
            elif command == 'delete' and not tail:
                self.archive.delete(row, 'model')
                self.receipt(row, 'ok\n', origin='archive')
            elif command in ('lookup', 'read'):
                text = self.archive.get().rstrip('\n')
                page = int(tail) if command == 'read' else 1
                if not 1 <= page <= 512:
                    raise ValueError('Invalid archive page.')
                self.archive.events.append(dict(operation='read', row=row, page=page, origin='model'))
                self.receipt(row, self.inbox.page(text, page) if text else 'err:note\n', origin='archive')
            else:
                raise ValueError('Unknown archive command.')
        except ValueError:
            self.log('archive_rejected', row)
            self.receipt(row, 'err:cmd\n', origin='archive')
