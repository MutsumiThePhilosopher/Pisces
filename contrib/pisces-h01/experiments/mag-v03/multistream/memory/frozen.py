"""Seal the T0 candidate and verify the original G1 evidence by digest."""

import argparse
import json
from pathlib import Path
import shutil

from .run import digest, json_write


ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT / '.pisces' / 'mag-v02'
EXPLORATION = ROOT / '.pisces' / 'mag-v02-exploration'
BASELINE = EXPLORATION / 't0-v3-frozen'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def seal(destination=BASELINE):
    original = ORIGINAL / 'g1-b2'
    result = read(original / 'summary.json')
    if (result['passed_g1'], result['positive_passed'], result['positive_cases']) != (False, 93, 100):
        raise ValueError('Original G1 result differs from the frozen FAIL record.')
    source = ORIGINAL / 't0-correction-03' / 'last'
    old_hashes = read(original / 'manifest.json')['files']
    base_file = next(Path(path) for path in old_hashes if Path(path).name == 'model.safetensors')
    snapshot = base_file.parent
    base = {file.name: digest(file) for file in snapshot.iterdir() if file.is_file()}
    for path, expected in old_hashes.items():
        file = Path(path)
        if file.parent == snapshot and base[file.name] != expected:
            raise ValueError(f'Base snapshot differs from G1: {file.name}')
    files = {path.relative_to(source).as_posix(): digest(path) for path in source.rglob('*') if path.is_file()}
    for name in ('config.json', 'channel.pt', 'adapter/adapter_config.json', 'adapter/adapter_model.safetensors'):
        if files[name] != old_hashes[str((source / name).relative_to(ROOT))]:
            raise ValueError(f'T0 candidate differs from G1: {name}')
    evidence = {file.relative_to(ORIGINAL).as_posix(): digest(file)
                for folder in ('g1-b2', 'g1-reference') for file in (ORIGINAL / folder).rglob('*') if file.is_file()}
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination)
    manifest = dict(schema=1, source=str(source), checkpoint=files, base_snapshot=str(snapshot),
                    base_files=base, formal_g1='FAIL', formal_g1_evidence=evidence)
    json_write(destination / 'freeze.json', manifest)
    for name in files:
        (destination / name).chmod(0o444)
    (destination / 'freeze.json').chmod(0o444)
    return verify(destination)


def verify(directory=BASELINE, *, base=True, evidence=True):
    manifest = read(directory / 'freeze.json')
    integrity_sets = [(directory, manifest['checkpoint'])]
    if base:
        integrity_sets.append((Path(manifest['base_snapshot']), manifest['base_files']))
    if evidence:
        integrity_sets.append((ORIGINAL, manifest['formal_g1_evidence']))
    for root, files in integrity_sets:
        for name, checksum in files.items():
            if digest(root / name) != checksum:
                raise ValueError(f'Digest changed: {root / name}')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--create', action='store_true')
    args = parser.parse_args()
    manifest = seal() if args.create else verify()
    print(f'G1 {manifest["formal_g1"]}. Verified {len(manifest["formal_g1_evidence"])} original evidence files.')
    print(f'T0: {BASELINE}')


if __name__ == '__main__':
    main()
