"""Rebuild a segment from its scenario and emitted T/A, including archive commands."""

import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory

from ..scenarios import world
from .data import restore_case
from .environment import FileDesk, Session, reconcile


def _canonical(value):
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    if isinstance(value, dict):
        return {k: _canonical(v) for k, v in value.items() if k not in ('seconds', 'sqlite_file')}
    return value


def check(tok, record):
    case = restore_case(record['scenario'])
    with TemporaryDirectory() as directory:
        session = Session(tok, case, record['method'], directory, record['phase'],
                          record.get('archive_in', ''), record['noise'], record['delay'])
        try:
            if len(record['rows']) != session.length + 1:
                raise ValueError('Trace length differs from the registered phase.')
            for index, row in enumerate(record['rows']):
                observed = session.begin() if index == 0 else session.step(*row['ids'][1:])
                if row['row'] != index or row['ids'] != observed:
                    raise ValueError(f'Perception or action differs at row {index}.')
            actual = session.finish()
        finally:
            session.close()
    saved = _canonical(record)
    for key, value in _canonical(actual).items():
        if key not in saved or saved[key] != value:
            raise ValueError(f'Replay differs in {key} for {case.id}.')
    return True


def _fault_world():
    return next(world('mem01', 5900001, 8, trigger=True))


def _crash(path, mode):
    """Terminate the child before SQLite commit or between commit and receipt."""
    from types import SimpleNamespace

    case = _fault_world()
    desk = FileDesk(SimpleNamespace(eos_token_id=0, all_special_ids=()), case.desk, path=path)

    def interrupt(*args, **kwargs):
        os._exit(70)

    if mode == 'pending':
        desk.add_pages = interrupt
    elif mode == 'committed':
        desk.receipt = interrupt
    else:
        raise ValueError('Unknown injection point.')
    desk.write(12, case.job.target, case.job.value)
    raise RuntimeError('Crash fault was not reached.')


def _stop_test(root, mode):
    path = root / (mode + '.sqlite3')
    stopped = subprocess.run([sys.executable, '-B', '-m', 'multistream.memory.v03.replay', mode, str(path)],
                             timeout=30, check=False)
    if stopped.returncode != 70:
        raise RuntimeError(f'Interrupted writer exited unexpectedly: {stopped.returncode}.')
    expected = [(12, 'abandoned', None)] if mode == 'pending' else [(12, 'reconciled', 2)]
    if reconcile(path) != expected or reconcile(path) != expected:
        raise ValueError('Unstable recovery of a stopped writer.')
    db = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
    try:
        pages = db.execute('SELECT version, body FROM pages WHERE name=? ORDER BY version',
                           (_fault_world().job.target,)).fetchall()
    finally:
        db.close()
    wanted = [(1, 'red')]
    if mode == 'committed':
        wanted.append((2, _fault_world().job.value))
    if pages != wanted:
        raise ValueError('An interrupted effect was applied more than once.')
    return dict(status=expected[0][1], versions=len(pages), recoveries=2)


def negative_tests(tok):
    case = _fault_world()
    with TemporaryDirectory() as directory:
        leaked = Session(tok, case, 'm1', directory)
        try:
            with leaked.desk.db:
                leaked.desk.db.execute('CREATE TABLE bypass(target TEXT)')
                leaked.desk.db.execute('INSERT INTO bypass VALUES (?)', (case.job.target,))
            try:
                leaked.begin()
            except ValueError as error:
                if 'isolation failed' not in str(error):
                    raise
            else:
                raise AssertionError('Target leaked through SQLite without detection.')
        finally:
            leaked.close()

        late = FileDesk(tok, case.desk, path=Path(directory) / 'late.sqlite3', delay=96)
        try:
            late.write(12, case.job.target, case.job.value)
            before = late.readback()
            if reconcile(late.path) != [(12, 'reconciled', 2)]:
                raise ValueError('Unacknowledged write not recovered.')
            for row in range(13, 128):
                late.step(row, tok.eos_token_id, tok.eos_token_id)
            events = [e for e in late.trace if e['event'] == 'visible' and e.get('origin') == 'write']
            if len(events) != 1 or events[0]['first'] != 108 or before != late.readback():
                raise ValueError('Late receipt changed an effect or arrived out of order.')
            if reconcile(late.path) != [(12, 'reconciled', 2)]:
                raise ValueError('Late receipt duplicated the recovered action.')
        finally:
            late.close()
        return dict(isolation_detected=True, late_receipt_row=events[0]['row'], late_effects=1,
                    forced_stop_before_commit=_stop_test(Path(directory), 'pending'),
                    forced_stop_after_commit=_stop_test(Path(directory), 'committed'))


if __name__ == '__main__':
    _crash(Path(sys.argv[2]), sys.argv[1])
