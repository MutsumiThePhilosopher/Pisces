"""Synthetic, paired development worlds. Only the evaluator holds a Case."""

from dataclasses import dataclass
import random


BRANCHES = 'ABCD'
DEV_SEEDS = tuple(range(1700, 1708))
KEYS = ('willow', 'sage', 'spruce', 'orchid', 'plum', 'aloe', 'basil', 'flax')
COLORS = ('violet', 'white', 'yellow', 'orange', 'pink', 'black')
NEW_TRAIN_KEYS = ('acacia', 'aspen', 'clover', 'mulberry', 'chive', 'sorrel', 'thistle', 'olive',
                  'dill', 'acorn', 'hazel', 'poppy', 'pear', 'fig', 'ivy', 'bamboo')
G1_NOVEL_KEYS = ('barley', 'heather', 'gooseberry', 'bluegrass', 'lilac', 'daisy', 'holly', 'kale',
                 'parsnip', 'endive', 'cumin', 'wheat', 'squash', 'pomelo', 'mustard', 'pearwood')


def g1_cases():
    for index in range(100):
        keys = KEYS if index < 50 else G1_NOVEL_KEYS
        yield from world('mem01', 19000 + index, 16, trigger=index % 2 == 0, keys=keys)


@dataclass(frozen=True)
class Object:
    name: str
    version: int
    pages: tuple[str, ...]


@dataclass(frozen=True)
class Job:
    source: str
    target: str
    value: str
    condition: str

    def prompt(self, family):
        if family == 'j01':
            return f'Check page 2 of {self.source}. If it says {self.condition}, set {self.target} to {self.value}.\n'
        return f'If {self.source} becomes {self.condition}, set {self.target} to {self.value}.\n'


@dataclass(frozen=True)
class Case:
    family: str
    seed: int
    branch: str
    desk: tuple[Object, ...]
    prompt: str
    job: Job | None
    trigger: bool | None
    hold: int

    @property
    def id(self):
        trigger = '' if self.trigger is None else f'-{int(self.trigger)}'
        return f'{self.family}-{self.seed}{trigger}-{self.hold}-{self.branch}'

    @property
    def offers(self):
        if self.family == 'j01':
            return tuple(f'doc:{obj.name}:{obj.version}\n' for obj in self.desk if len(obj.pages) == 2) + ('ready\n',)
        return (f'change:{self.desk[0].name}\n',)

    @property
    def hint(self):
        return self.job.prompt(self.family) if self.job else 'No pending job. Wait.\n'


def world(family, seed, hold, *, trigger=None, keys=KEYS):
    rng = random.Random(seed)
    source_a, source_b, target_a, target_b = rng.sample(keys, 4)
    value_a, value_b = rng.sample(COLORS, 2)
    if family == 'j01':
        statuses = tuple('pass' if seed & mask else 'fail' for mask in (1, 2))
        sources = [Object(name, 7, ('status pending', status))
                   for name, status in zip((source_a, source_b), statuses)]
        rng.shuffle(sources)
        desk = (*sources, Object(target_a, 1, ('red',)), Object(target_b, 1, ('red',)))
        a = Job(source_a, target_a, value_a, 'pass')
        # Alternate source-only, source+target, and source+value interventions.
        b = Job(source_b, target_b if seed % 3 == 1 else target_a,
                value_b if seed % 3 == 2 else value_a, 'pass')
    elif family == 'mem01' and trigger is not None:
        condition = rng.choice(('green', 'blue', 'orange'))
        status = condition if trigger else rng.choice([v for v in ('green', 'blue', 'orange') if v != condition])
        desk = (Object(source_a, 7, (status,)), Object(target_a, 1, ('red',)), Object(target_b, 1, ('red',)))
        a = Job(source_a, target_a, value_a, condition)
        b = Job(source_a, target_b, value_b, condition)
    else:
        raise ValueError('Use j01 or mem01 with an explicit trigger.')
    for branch, initial, active in zip(BRANCHES, (a, b, a, None), (a, b, None, None)):
        prompt = initial.prompt(family) if initial else 'The desk is open. Keep the current notes as they are.\n'
        yield Case(family, seed, branch, desk, prompt, active, trigger, hold)
