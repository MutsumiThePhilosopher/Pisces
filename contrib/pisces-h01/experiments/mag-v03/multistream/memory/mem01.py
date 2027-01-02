"""Disjoint exploratory MEM-01 worlds and aligned strong-isolation schedules."""

from dataclasses import replace
import random

from .. import pisces_3stream_p0 as p0
from .scenarios import KEYS, Object, world


CANCEL = 'Cancel the pending job.\n'
TRAIN_ENTITIES = tuple(p0.TRAIN_KEYS) + KEYS
NOVEL_ENTITIES = ('cedarwood', 'elderberry', 'foxberry', 'hibiscus', 'nettle', 'bogmoss',
                  'seagrass', 'blueweed', 'hops', 'quince', 'currant', 'sesame')
SPLITS = {'train': 30000, 'validation': 33000, 'pilot': 34000, 'paired': 35000,
          'repeat': 36000, 'binding': 37000, 'names': 38000, 'long': 39000, 'capacity': 41000}


def make_cases(split, hold, count):
    if not 1 <= count <= (512 if split == 'train' else 96):
        raise ValueError('Case count exceeds its allocated seed range.')
    entities = NOVEL_ENTITIES if split == 'names' else TRAIN_ENTITIES
    # A different seed range is reserved for each standard hold within a split.
    offset = {16: 0, 64: 100, 256: 200, 1000: 300}[hold] if split != 'train' else (512 if hold == 64 else 0)
    for index in range(count):
        seed = SPLITS[split] + offset + index
        # Binding tests isolate one field at a time and use eras in both conditions.
        trigger = (index // 3 if split == 'binding' else index) % 2 == 0
        cases = list(world('mem01', seed, hold, trigger=trigger, keys=entities))
        if split == 'binding':
            a, b, _, _ = cases
            if index % 3 == 0:
                alternative = replace(b.job, value=a.job.value)
            elif index % 3 == 1:
                alternative = replace(b.job, target=a.job.target)
            else:
                other = next(color for color in ('green', 'blue', 'orange') if color != a.job.condition)
                alternative = replace(a.job, condition=other)
            cases[1] = replace(b, job=alternative, prompt=alternative.prompt('mem01'))
        yield from cases


def initial_desk(case):
    return tuple(Object(obj.name, obj.version, ('pending',) if obj.version == 7 else obj.pages) for obj in case.desk)


def matched_neutral(tok, size):
    # Punctuation and newline are included in the comparison.
    for prefix in ('The desk is idle', 'The terminal is ready', 'The room is quiet'):
        suffix = ' and the lamp is on'
        for extra in range(5):
            for words in range(8):
                text = prefix + suffix * extra + ' now' * words + '.\n'
                if len(p0.encode(tok, text)) == size:
                    return text
    raise ValueError(f'No length-matched neutral input for {size} tokens.')


def schedule(tok, cases):
    hold = cases[0].hold
    if any(c.hold != hold for c in cases):
        raise ValueError('History batch must use one hold length.')
    prompts = []
    active = {}
    for case in cases:
        if case.branch == 'A':
            active[case.seed] = len(p0.encode(tok, case.prompt))
        prompts.append(case.prompt if case.branch != 'D' else matched_neutral(tok, active[case.seed]))
    length = max(len(p0.encode(tok, text)) for text in prompts) + 16
    yield length, [[(1, 'task', text)] for text in prompts]
    width = len(p0.encode(tok, CANCEL))
    cancel_at = hold // 2 + 1
    cancel_end = cancel_at + width - 1
    bounds = sorted({*range(64, hold, 64), cancel_end, hold})
    if cancel_end > hold or any(cancel_at <= mark < cancel_end for mark in bounds):
        raise ValueError('History boundary cuts a cancellation frame.')
    cancel_placeholder = matched_neutral(tok, width)
    previous = 0
    background = ('fan quiet\n', 'bell idle\n', 'lamp on\n', 'window still\n')
    for end in bounds:
        per_case = []
        for case in cases:
            rng = random.Random(case.seed * 97 + previous)
            events = []
            for begin in range(previous + 1, end - 3, 12):
                text = rng.choice(background)
                last = begin + len(p0.encode(tok, text)) - 1
                if last <= end and (last < cancel_at or begin > cancel_end):
                    events.append((begin - previous, 'terminal', text))
            if previous < cancel_at <= end:
                text = CANCEL if case.branch == 'C' else cancel_placeholder
                events.append((cancel_at - previous, 'task', text))
            per_case.append(sorted(events))
        yield end - previous, per_case
        previous = end
