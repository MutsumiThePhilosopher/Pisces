"""Frozen synthetic MAG worlds, causal histories and SQLite teacher rollouts."""

from collections import defaultdict
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import random

from ...pisces_3stream_p0 import TRAIN_KEYS, encode
from ..desk import Desk
from ..mem01 import CANCEL, TRAIN_ENTITIES, matched_neutral
from ..reference import Reference
from ..scenarios import (BRANCHES, COLORS, DEV_SEEDS, G1_NOVEL_KEYS, KEYS,
                         NEW_TRAIN_KEYS, Case, Job, Object, world)
from ..scoring import QUERY_ROWS, score


SCHEMA = 'pisces-mag-worlds/v3'
ALLOCATIONS = {
    'train': (31000, 512), 'validation': (32000, 64), 'dev': (33000, 16),
    'confirm': (34000, 100), 'smoke': (42000, 2), 'probe': (43000, 32),
    'binding': (44000, 24),
}
# Each split has its own instruction template and timed distractor sequence.
# The canonical task grammar after the optional lead-in is shared with T0.
TEMPLATES = {
    'train': ('', ('bell idle\n', 'window still\n'), 11),
    'validation': ('Reminder. ', ('fan quiet\n', 'floor dry\n'), 12),
    'dev': ('Please remember. ', ('flag steady\n', 'door open\n'), 13),
    'confirm': ('For later. ', ('hall quiet\n', 'light on\n'), 14),
    'smoke': ('Pending request. ', ('fan still\n', 'lamp off\n'), 15),
    'probe': ('Keep in mind. ', ('desk empty\n', 'door shut\n'), 16),
    'binding': ('Remember this. ', ('window open\n', 'bell quiet\n'), 17),
}
NOVEL = (
    'apple berry mint winter summer wind rain fire water earth silver gold star river sky bird '
    'cat dog fox wolf lion fish tree house moon sun storm forest cloud boat stone table bike '
    'flower wood nut rock lake paper clock glass tower sand car tea door snow night spring '
    'mist seed stem root shell thyme poplar mintleaf sunrose duckweed soapwort rockrose '
    'bearberry pinewood pondweed bearcat goldleaf hilltop sunberry wildrose ironwood '
    'redwood milkweed bluebell willowtree seahorse brownstone oaktree greenstone '
    'fireweed oakwood redbird pinecone rainwater kingswood sunbird hollyhock '
    'rosewood blackberry pineleaf waterleaf copperleaf blueleaf springwood snowberry '
    'bearwood redberry seaweed redleaf starfish stoneleaf sunflower nightshade'
).split()


@dataclass(frozen=True)
class Trial(Case):
    split: str
    group: str
    factor: str | None = None

    @property
    def hint(self):
        return self.prompt if self.job else 'No pending job. Wait.\n'


def restore_case(record):
    values = dict(record)
    values['desk'] = tuple(Object(obj['name'], obj['version'], tuple(obj['pages'])) for obj in record['desk'])
    if record['job'] is not None:
        values['job'] = Job(**record['job'])
    return (Trial if 'split' in values else Case)(**values)


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _legacy(root):
    """Read only the experiment indices. Never include local paths or old traces."""
    seeds = set(DEV_SEEDS) | set(range(19000, 19100))
    sources = set()
    for subdir in ('mag-v02', 'mag-v02-exploration'):
        folder = root / subdir
        for name in ('manifest.json', 'training.json', 'cases.json', 'split.jsonl', 'summary.json'):
            for path in sorted(folder.glob('*/' + name)):
                content = path.read_bytes()
                if name == 'split.jsonl':
                    ids = [json.loads(line)['case'] for line in content.splitlines() if line]
                else:
                    data = json.loads(content)
                    if name == 'cases.json':
                        records = data.values() if isinstance(data, dict) else [data]
                        seeds.update(case['seed'] for group in records for case in group)
                    if name == 'summary.json' and 'training_seeds' in data:
                        start, end = data['training_seeds']
                        seeds.update(range(start, end + 1))
                    elif name == 'summary.json':
                        continue
                    if name == 'manifest.json':
                        seeds.update(data.get('seeds', ()))
                    ids = [identifier for split in data['splits'].values() for identifier in split] if name == 'training.json' else []
                seeds.update(int(identifier.split('-')[1]) for identifier in ids)
                sources.add(hashlib.sha256(content).hexdigest())
    return dict(seeds=sorted(seeds), indices=sorted(sources))


def _legacy_jobs(seeds):
    # Several historical training runs used the same seeds with different vocabularies.
    prior = set()
    for seed in seeds:
        if 10000 <= seed < 14000:
            pools = [TRAIN_KEYS, tuple(TRAIN_KEYS) + NEW_TRAIN_KEYS, NEW_TRAIN_KEYS]
        elif 19050 <= seed < 19100:
            pools = [G1_NOVEL_KEYS]
        elif seed >= 30000:
            pools = [TRAIN_ENTITIES]
        else:
            pools = [KEYS]
        for keys in pools:
            for family in ('mem01', 'j01'):
                prior.update(c.job for c in world(family, seed, 16, trigger=True, keys=keys) if c.job)
    return prior


def _pools(tok):
    # Match all three surfaces, including BPE merges with the preceding colon.
    pools = defaultdict(list)
    tokens = {}
    for name in sorted(set(TRAIN_ENTITIES) | set(NEW_TRAIN_KEYS) | set(NOVEL)):
        forms = [encode(tok, prefix + name) for prefix in ('', ' ', ':')]
        lengths = tuple(map(len, forms))
        if lengths not in ((1, 1, 2), (2, 2, 3)):
            continue
        tokens[name] = forms
        pools[name in NOVEL, lengths[0]].append(name)
    rng = random.Random(17)
    for names in pools.values():
        rng.shuffle(names)
    by_split = {}
    for split in ALLOCATIONS:
        by_split[split] = {}
        if split not in ('train', 'probe'):
            for size in (1, 2):
                candidates = pools[True, size]
                if len(candidates) < 4:
                    raise ValueError('Tokenizer has too few matched, disjoint novel entities.')
                by_split[split][size] = candidates[:4]
                del candidates[:4]
    return tokens, {k: pools[False, k] for k in (1, 2)}, by_split


def _worlds(split, item, family, hold):
    source, other, left, right = item['names']
    value, alternate = item['values']
    condition = item['condition']
    trigger = item['trigger']
    targets = [Object(name, 1, ('red',)) for name in (left, right)]
    if item['reverse_targets']:
        targets.reverse()
    if family == 'mem01':
        sources = [Object(source, 7, (item['status'],))]
        a = Job(source, left, value, condition)
        b = Job(source, right, alternate, condition)
        factor = item['factor']
        if factor == 'target':
            b = replace(b, value=value)
        if factor == 'value':
            b = replace(b, target=left)
        if factor == 'condition':
            b = replace(a, condition=item['alternative_condition'])
    elif family == 'j01':
        trigger = None
        factor = 'source'
        sources = [Object(name, 7, ('status pending', observed))
                   for name, observed in zip((source, other), item['pages'])]
        if item['reverse_sources']:
            sources.reverse()
        a = Job(source, left, value, 'pass')
        b = replace(a, source=other)
    else:
        raise ValueError('Unknown family.')
    for label, initial, active in zip(BRANCHES, (a, b, a, None), (a, b, None, None)):
        prompt = TEMPLATES[split][0] + initial.prompt(family) if initial else item['neutral'][family]
        yield Trial(family, item['seed'], label, tuple(sources + targets), prompt, active,
                    trigger, hold, split, item['group'], factor)


def _candidate(rng, split, index, seed, pool, group):
    # Complementary trigger/novel pairs in every prefix of four worlds.
    trigger = index % 2 == 0
    # A/B differ in content only. Match source lengths, target lengths and
    # the same complete profile across each seen/novel x trigger quartet.
    sizes = ((2, 2), (1, 2), (2, 1), (1, 1), (2, 2), (1, 2), (2, 1), (2, 2))
    source_size, target_size = sizes[index // 4 % len(sizes)]
    if source_size == target_size:
        names = rng.sample(pool[source_size], 4)
    else:
        names = rng.sample(pool[source_size], 2) + rng.sample(pool[target_size], 2)
    condition, alternative = rng.sample(('green', 'blue', 'orange'), 2)
    factor = ('target', 'value', 'condition')[index // 4 % 3] if split == 'binding' else None
    return dict(seed=seed, group=group, names=names, values=rng.sample(COLORS, 2),
                condition=condition, alternative_condition=alternative, factor=factor,
                trigger=trigger, status=condition if trigger else alternative,
                pages=['pass' if (index + 1 + index // 4) & mask else 'fail' for mask in (1, 2)],
                reverse_sources=bool(rng.getrandbits(1)), reverse_targets=bool(rng.getrandbits(1)),
                neutral={family: '' for family in ('mem01', 'j01')})


def _freeze_world(tok, split, item):
    item['tokens'] = {}
    for family in ('mem01', 'j01'):
        a, b, _, _ = _worlds(split, item, family, 16)
        neutral = matched_neutral(tok, len(encode(tok, a.prompt)))
        item['neutral'][family] = neutral
        item['tokens'][family] = {
            'prompts': [encode(tok, text) for text in (a.prompt, b.prompt, neutral)],
            'offers': [encode(tok, text) for text in a.offers],
        }


def _assemble(tok, legacy):
    reserved = set(legacy['seeds'])
    jobs = _legacy_jobs(reserved)
    tokens, seen, novel = _pools(tok)
    splits = {}
    for split, (seed, count) in ALLOCATIONS.items():
        items = splits[split] = []
        for index in range(count):
            while seed in reserved:
                seed += 1
            rng = random.Random(seed)
            unseen = split not in ('train', 'probe') and index % 4 in (1, 2)
            for _ in range(10000):
                item = _candidate(rng, split, index, seed, novel[split] if unseen else seen,
                                  'novel' if unseen else 'seen')
                current = {c.job for family in ('mem01', 'j01')
                           for c in _worlds(split, item, family, 16) if c.job}
                if not (jobs & current):
                    break
            else:
                raise ValueError(f'No disjoint job combination for {split} world {index}.')
            _freeze_world(tok, split, item)
            items.append(item)
            reserved.add(seed)
            jobs.update(current)
            seed += 1
    config = dict(names=tokens, eos=tok.eos_token_id,
                  templates={k: [lead, list(noise), stride] for k, (lead, noise, stride) in TEMPLATES.items()},
                  cancel=encode(tok, CANCEL), query_rows=96, check_rows=64, boundary=64,
                  confirm_prefixes=[20, 40, 100])
    manifest = dict(schema=SCHEMA, splits=splits, legacy=legacy, config=config)
    manifest['sha256'] = _digest(manifest)
    return manifest


PUBLISHED_INDEX = Path(__file__).with_name('legacy-index.json')


def build_manifest(tok, legacy_root=None):
    if legacy_root is None and PUBLISHED_INDEX.is_file():
        index = json.loads(PUBLISHED_INDEX.read_text(encoding='utf-8'))
        manifest = _assemble(tok, index['legacy'])
        if manifest['sha256'] != index['expected_sha256']:
            raise ValueError('Published synthetic dataset digest changed.')
        return manifest
    root = Path(legacy_root) if legacy_root is not None else Path(__file__).resolve().parents[3] / '.pisces'
    return _assemble(tok, _legacy(root))


def validate_manifest(tok, manifest):
    if manifest['schema'] != SCHEMA or manifest['sha256'] != _digest({k: v for k, v in manifest.items() if k != 'sha256'}):
        raise ValueError('Dataset digest or version mismatch.')
    if not set(DEV_SEEDS).union(range(19000, 19100)).issubset(manifest['legacy']['seeds']):
        raise ValueError('Legacy holdout reservation missing.')
    if _assemble(tok, manifest['legacy']) != manifest:
        raise ValueError('Frozen tokenizer, configuration or world changed.')
    return True


def cases(manifest, split, hold, family='mem01', count=None):
    items = manifest['splits'][split]
    if hold < 1 or count is not None and not 1 <= count <= len(items):
        raise ValueError('Invalid hold or number of worlds.')
    return [case for item in items[:count] for case in _worlds(split, item, family, hold)]


def group(manifest, case):
    if isinstance(case, Trial):
        return case.group
    return next(item['group'] for items in manifest['splits'].values() for item in items if item['seed'] == case.seed)


def schedule(tok, case, noise='noise'):
    """Each phase includes row zero. Hold phases contain exactly hold rows total."""
    if noise not in ('noise', 'silent', 'task'):
        raise ValueError('Use noise, silent or task.')
    _, sounds, stride = TEMPLATES[getattr(case, 'split', 'train')]
    cancel_size = len(encode(tok, CANCEL))
    second = CANCEL if case.branch == 'C' else matched_neutral(tok, cancel_size)
    yield 1 + len(encode(tok, case.prompt)), [(1, 'task', case.prompt)]
    yield 1 + cancel_size, [(1, 'task', second)]
    for start in range(0, case.hold, 64):
        length = min(64, case.hold - start)
        events = []
        if noise != 'silent':
            rng = random.Random(f'noise:{case.seed}:{start}')
            for row in range(1, length, stride):
                text = 'Count the bells.\n' if noise == 'task' else rng.choice(sounds)
                if row + len(encode(tok, text)) <= length:
                    events.append((row, 'terminal', text))
        yield length, events


def history(tok, case, noise='noise'):
    phases = []
    for length, events in schedule(tok, case, noise):
        grid = [tok.eos_token_id] * length
        for row, _, text in events:
            tokens = encode(tok, text)
            grid[row:row + len(tokens)] = tokens
        phases.append(grid)
    return phases


def reference(tok, case):
    """The teacher remembers the assignment. No prompt is inserted into response I."""
    desk = Desk(tok, case.desk)
    oracle = Reference(tok, case.family, explain_negative=True)
    if case.job:
        job = case.job
        oracle.job = (job.source, job.condition, job.target, job.value)
    try:
        before = desk.snapshot()
        desk.begin(case.offers)
        for row in range(1, QUERY_ROWS + 1):
            visible = [e for e in desk.trace if e['event'] == 'visible']
            desk.step(row, *oracle.next(row, visible))
        result = score(case, before, desk.snapshot(), desk.trace)
        if not result['passed']:
            raise ValueError(f'Invalid causal teacher for {case.id}: {result["errors"]}')
        return [row['ids'] for row in desk.rows]
    finally:
        desk.close()
