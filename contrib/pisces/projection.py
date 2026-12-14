"""Project committed audit rows through Headlong without holding the controller."""

from contextlib import closing
import sqlite3
from threading import Condition, Thread


class AuditProjection:
    def __init__(self, database, projected, append):
        self.database = database
        self.cursor = projected
        self.target = projected
        self.append = append
        self.changed = Condition()
        self.requested = False
        self.closed = False
        self.error = None
        self.worker = Thread(target=self.run, name="pisces-audit-projection")
        self.worker.start()

    def schedule(self, target, *, wait):
        with self.changed:
            if target <= self.cursor:
                return
            self.target = max(self.target, target)
            self.error = None
            self.requested = True
            self.changed.notify_all()
            if wait:
                completed = self.changed.wait_for(lambda: self.cursor >= target or self.error or self.closed, timeout=25)
                if self.cursor < target:
                    raise OSError(self.error or ("audit projection closed" if completed else "audit projection timed out"))

    def run(self):
        while True:
            with self.changed:
                self.changed.wait_for(lambda: self.requested or self.closed)
                if self.closed:
                    return
                self.requested = False
            try:
                self.drain()
            except Exception as error:
                with self.changed:
                    self.error = str(error) or type(error).__name__
                    self.requested = False
                    self.changed.notify_all()

    def drain(self):
        with closing(sqlite3.connect(self.database.as_uri() + "?mode=ro", uri=True)) as connection:
            connection.row_factory = sqlite3.Row
            while True:
                with self.changed:
                    if self.closed or self.cursor >= self.target:
                        return
                    cursor, target = self.cursor, self.target
                rows = connection.execute("SELECT * FROM audit WHERE seq>? AND seq<=? ORDER BY seq LIMIT 32",
                                          (cursor, target)).fetchall()
                if not rows:
                    raise OSError("committed audit range could not be read")
                for row in rows:
                    with self.changed:
                        if self.closed:
                            return
                    self.append(row)
                    with self.changed:
                        self.cursor = row["seq"]
                        self.changed.notify_all()

    def close(self):
        with self.changed:
            self.closed = True
            self.changed.notify_all()
        self.worker.join()

    def status(self, committed):
        with self.changed:
            return {"committed_seq": committed, "projected_seq": self.cursor, "last_error": self.error}
