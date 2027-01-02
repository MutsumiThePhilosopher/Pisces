"""Build and verify a relocatable Linux experiment or a compact result archive."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import tarfile
import tempfile
from uuid import uuid4

from ..run import digest
from . import baseline
from .artifacts import load


INDEX = 'mag-bundle.json'
SCHEMA = 'pisces-mag-bundle/v3'
RUNTIME = (
    'multistream/pisces_3stream_p0.py', 'multistream/text_desktop.py',
    *(f'multistream/memory/{name}.py' for name in (
        '__init__', 'desk', 'frozen', 'mem01', 'n02', 'plain_archive', 'reference',
        'run', 'scenarios', 'scoring')),
)
MODULES = (
    '__init__', '__main__', 'artifacts', 'audit', 'baseline', 'benchmark', 'budget',
    'bundle', 'campaign', 'data', 'diagnostics', 'environment', 'evaluation', 'fitting', 'neural',
    'replay', 'runtime', 'sessions', 'statistics', 'train',
)
JSON_REPORTS = {
    'manifest', 'summary', 'config', 'results', 'audit', 'smoke', 'steps', 'benchmark',
    'plan', 'hardware', 'statistics', 'confirmation', 'progress', 'diagnosis', 'world',
    'report', 'meter', 'failures', 'replay', 'cost', 'binding', 'validation', 'negative',
    'restart', 'selection', 'allocation', 'comparison', 'index', 'verification',
}
WEIGHTS = {'early.pt', 'best.pt', 'last.pt', 'checkpoint.pt', 'projection.pt'}


def _encoded(data):
    return (json.dumps(data, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()


def _safe_path(name):
    path = PurePosixPath(name)
    if (not name or path.is_absolute() or path.as_posix() != name or '..' in path.parts
            or not re.fullmatch(r'[a-zA-Z0-9_.\-/]+', name)
            or any(part.endswith('.') for part in path.parts)):
        raise ValueError(f'Nonportable bundle path: {name!r}')
    return path


def _runtime_files(manifest_path):
    from .data import build_manifest, validate_manifest

    base, t0, record = baseline.assets(evidence=True)
    tok = baseline.tokenizer()
    manifest = load(manifest_path)
    validate_manifest(tok, manifest)
    if manifest != build_manifest(tok):
        raise ValueError('Only the reproducible, synthetic local dataset can be packaged.')
    files = {'assets/baseline.json': _encoded(record), 'manifest.json': _encoded(manifest)}
    for label, folder in (('base', base), ('t0', t0)):
        for name in record[label]:
            files[f'assets/{label}/{name}'] = folder / name
    sources = [*RUNTIME, *(f'multistream/memory/v03/{mod}.py' for mod in MODULES),
               'multistream/memory/v03/requirements-linux.lock', 'multistream/memory/v03/OPS.md',
               'multistream/memory/v03/README.md']
    for name in sources:
        path = baseline.ROOT / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'Missing or linked source file: {name}')
        cursor = baseline.ROOT
        for component in PurePosixPath(name).parts:
            if component not in {p.name for p in cursor.iterdir()}:
                raise ValueError(f'Case mismatch in {name}')
            cursor /= component
        if re.search(rb'(?<![A-Za-z0-9])[A-Za-z]:[\\/]', path.read_bytes()):
            raise ValueError(f'Absolute Windows path in {name}')
        files[name] = path
    return files


def result_files(source):
    source = Path(source).resolve(strict=True)
    if not source.is_dir() or not any((source / name).is_file() for name in (
            'manifest.json', 'config.json', 'plan.json', 'smoke.json', 'summary.json')):
        raise ValueError('Provide one MAG run directory with a manifest or run configuration.')
    files = {}
    for path in source.rglob('*'):
        if path.is_symlink() or not path.resolve().is_relative_to(source):
            raise ValueError('Result archives cannot contain links outside the run.')
        if not path.is_file() or path.name.startswith('.'):
            continue
        reports = path.suffix in ('.json', '.jsonl') and path.stem in JSON_REPORTS
        record = (path.parent.name in ('segments', 'groups', 'failures', 'steps')
                  and re.fullmatch(r'[a-f0-9]+\.json', path.name))
        db = path.parent.name == 'sqlite' and re.fullmatch(r'[a-f0-9]{32}\.sqlite3', path.name)
        if db and any(Path(str(path) + suffix).exists() for suffix in ('-wal', '-journal')):
            raise ValueError('Wait for SQLite to checkpoint and close before packaging this run.')
        if reports or record or db or path.name in WEIGHTS:
            files[path.relative_to(source).as_posix()] = path
    return files


def _add(tar, name, content):
    entry = tarfile.TarInfo(name)
    if isinstance(content, bytes):
        entry.size = len(content)
        tar.addfile(entry, io.BytesIO(content))
    else:
        entry.size = content.stat().st_size
        with content.open('rb') as stream:
            tar.addfile(entry, stream)
    return entry.size


def _pack(files, output, kind):
    output = Path(output)
    if output.suffix not in ('.tar', '.gz') or output.exists():
        raise ValueError('Use a new .tar or .tar.gz output path.')
    if not files or INDEX in files or len({p.casefold() for p in files}) != len(files):
        raise ValueError('Empty or ambiguous bundle manifest.')
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(f'.{output.name}.{uuid4().hex}.tmp')
    try:
        hashes = {}
        with tarfile.open(temp, 'w:gz' if output.suffix == '.gz' else 'w') as tar:
            for name, content in sorted(files.items()):
                _safe_path(name)
                hashes[name] = hashlib.sha256(content).hexdigest() if isinstance(content, bytes) else digest(content)
                _add(tar, name, content)
            index = dict(schema=SCHEMA, kind=kind, baseline_id=baseline.identity(),
                         python='3.12', files=hashes, version=baseline.fingerprint(hashes))
            _add(tar, INDEX, _encoded(index))
        summary = verify(temp)
        with temp.open('rb+') as f:
            os.fsync(f.fileno())
        os.replace(temp, output)
        return summary
    finally:
        temp.unlink(missing_ok=True)


def build(manifest, output):
    return _pack(_runtime_files(manifest), output, 'linux')


def results(source, output):
    return _pack(result_files(source), output, 'results')


def _check(index, hashes):
    if (index.get('schema') != SCHEMA or index.get('kind') not in ('linux', 'results')
            or index.get('baseline_id') != baseline.identity()
            or not hashes or hashes != index.get('files')
            or baseline.fingerprint(hashes) != index.get('version')):
        raise ValueError('File inventory or checksum mismatch.')
    return dict(kind=index['kind'], files=len(hashes), version=index['version'])


def _read_tar(path, destination=None):
    hashes, seen, index = {}, set(), None
    with tarfile.open(path, 'r:*') as tar:
        for entry in tar:
            name = entry.name
            _safe_path(name)
            if not entry.isfile() or entry.issparse() or name.casefold() in seen:
                raise ValueError(f'Link, directory, sparse or duplicate member: {name}')
            seen.add(name.casefold())
            with tar.extractfile(entry) as stream:
                if name == INDEX:
                    index = json.load(stream)
                elif destination:
                    target = destination / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    checksum = hashlib.sha256()
                    with target.open('xb') as out:
                        while chunk := stream.read(1024 * 1024):
                            checksum.update(chunk)
                            out.write(chunk)
                    hashes[name] = checksum.hexdigest()
                else:
                    hashes[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    summary = _check(index or {}, hashes)
    if destination:
        (destination / INDEX).write_bytes(_encoded(index))
    return dict(**summary, bytes=path.stat().st_size, sha256=digest(path))


def verify(path):
    path = Path(path)
    if path.is_file():
        return _read_tar(path)
    index = load(path / INDEX)
    hashes = {}
    for name in index['files']:
        target = path / _safe_path(name)
        if target.is_symlink() or not target.resolve().is_relative_to(path.resolve()):
            raise ValueError('Linked bundle member.')
        hashes[name] = digest(target)
    return _check(index, hashes)


def extract(path, output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as stage:
        dest = Path(stage) / 'verified'
        dest.mkdir()
        summary = _read_tar(Path(path), dest)
        dest.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    setup = commands.add_parser('build')
    setup.add_argument('--manifest', type=Path, required=True)
    export = commands.add_parser('results')
    export.add_argument('--source', type=Path, required=True)
    unpack = commands.add_parser('extract')
    unpack.add_argument('path', type=Path)
    commands.add_parser('verify').add_argument('path', type=Path)
    for command in (setup, export, unpack):
        command.add_argument('--output', type=Path, required=True)
    args = vars(parser.parse_args())
    action = {'build': build, 'results': results, 'verify': verify, 'extract': extract}[args.pop('command')]
    print(json.dumps(action(**args)))


if __name__ == '__main__':
    main()
