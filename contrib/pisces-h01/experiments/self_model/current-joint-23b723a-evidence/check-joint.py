"""Normalize signed integration receipts for comparison with the prior clean run."""
import json
from pathlib import Path
import sys

out, prior = map(Path, sys.argv[1:])

def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def record(relative, value):
    expected = json.loads((prior / relative).read_text())
    assert expected == value, relative
    (out / relative).write_text(json.dumps(value, sort_keys=True, indent=2) + '\n')

wire = rows(out / 'joint/self-wire.jsonl')
advisory = rows(out / 'joint/ni5-advisory.jsonl')
assert len(wire) == 4 and len(advisory) == 3
assert all(row['authority'] is None and row['desktop']['control'] == 'permit_scoped'
           and row['desktop']['available'] for row in wire)
stages = [stage for row in advisory for stage in row['stages']]
assert {row['h02'] for row in wire} == {stage['h02'] for stage in stages}
assert all(stage['readback'] and stage['action'] and stage['cwm_ref'] and stage['care_ref'] for stage in stages)
assert len({stage['readback'] for stage in stages}) == 4 and all(row['replay'] for row in advisory)
assert all(row['score'] is None or row['score']['authority'] is None for row in advisory)
record('joint/summary.json', dict(cases=[dict(authority=None, shadow=row['enabled'],
       directions=[s['direction'] for s in row['stages']], results=[s['outcomes'] for s in row['stages']],
       probability=row['score']['probability'] if row['score'] else None) for row in advisory],
       external_model_calls=0, host_presentations=len(wire)))

source = rows(out / 'sustained/source.jsonl')
desktop = sorted(rows(out / 'sustained/desktop.jsonl'), key=lambda row: row['revoke'])
assert len(source) == len(desktop) == 2
paths = {row['image_recall']: [x for x in row['trace'] if x['kind'] == 'effect'] for row in source}
reads = paths[True] + paths[False]
assert len({x['readback'] for x in reads}) == 4
assert all(x['readback'] and x['settlement'] and x['action'] for x in reads)
record('sustained/summary.json', dict(competing_input_pairs=sum(len(row['competing_inputs']) == 2 for row in desktop),
       desktop_readback=[row['target_readback'] for row in desktop], external_model_calls=0,
       recall_off=[x['actual'] for x in paths[False]], recall_on=[x['actual'] for x in paths[True]],
       restart_pass=all(x['passed'] and x['restart']['epoch'] == 2 and x['restart_screen'] for x in desktop),
       source_effects=len(reads)))
assert (out / 'panel/score.json').read_bytes() == (prior / 'panel/score.json').read_bytes()
print('Self-model, shadow and sustained stable results match the previous candidate.')
