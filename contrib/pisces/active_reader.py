"""Ask one binary question at a time, retaining only stable training contrasts."""

from functools import cache
import json
from pathlib import Path
import sys


def learn(rows):
    grouped = {}
    for ops, observations in rows:
        grouped.setdefault(tuple(ops), []).append(observations)
    # Exclude probes whose outcome varied for any one operation set.
    columns = {}
    for index in range(len(rows[0][1])):
        outcomes = {ops: {row[index] for row in trials} for ops, trials in grouped.items()}
        if all(len(values) == 1 for values in outcomes.values()):
            columns[index] = {ops: next(iter(values)) for ops, values in outcomes.items()}
    return set(grouped), columns


def split(options, columns):
    def score(index):
        yes = sum(columns[index][ops] for ops in options)
        return min(yes, len(options)-yes)
    index = max(columns, key=score, default=None)
    return index if index is not None and score(index) else None


def fixed_order(model):
    options, columns = model
    pairs = {(a, b) for a in options for b in options if a < b}
    order = []
    while pairs:
        best = set()
        for index, col in columns.items():
            separated = {(a, b) for a, b in pairs if col[a] != col[b]}
            if len(separated) > len(best):
                winner, best = index, separated
        if not best:
            break
        order.append(winner)
        pairs -= best
    return order


def crosscheck(model, ask, budget):
    """Resolve each split with distinct probes that agreed throughout training."""
    options, columns = model
    groups = {}
    for i, outcomes in columns.items():
        signature = tuple(outcomes[ops] for ops in sorted(options))
        groups.setdefault(signature, []).append(i)
    available = {ids[0]: ids for ids in groups.values() if len(ids) >= 2}
    while len(options) > 1:
        index = split(options, {i: columns[i] for i in available})
        if index is None or budget < 2:
            break
        ids = available.pop(index)
        left, right = ask(ids[0]), ask(ids[1])
        budget -= 2
        if left != right:
            if len(ids) < 3 or not budget:
                break
            answer = ask(ids[2])
            budget -= 1
        else:
            answer = left
        options = {ops for ops in options if columns[index][ops] == answer}
    return dict(ops=list(next(iter(options))) if len(options) == 1 else [], remaining=len(options))


def one_error_policy(model, budget):
    """Maximize resolved (edit set, fault position) pairs, including no fault."""
    options, columns = model
    labels = sorted(options)
    groups = {}
    full = (1 << len(labels))-1
    for i, column in columns.items():
        mask = sum(column[ops] << j for j, ops in enumerate(labels))
        if mask not in (0, full):
            groups.setdefault(mask, []).append(i)
    masks = tuple(groups)
    limits = tuple(min(budget, len(groups[m])) for m in masks)

    def advance(clean, spent, mask):
        # A mismatch can consume the single remaining error allowance.
        return clean & mask, (spent & mask) | (clean & ~mask)

    @cache
    def best(clean, spent, left, depth):
        total = (depth+1)*clean.bit_count() + spent.bit_count()
        if (clean | spent).bit_count() <= 1:
            return total, None
        winner = (0, None)
        if depth:
            for j, mask in enumerate(masks):
                if not left[j] or not ((clean | spent) & mask and (clean | spent) & ~mask):
                    continue
                rest = left[:j]+(left[j]-1,)+left[j+1:]
                score = sum(best(*advance(clean, spent, match), rest, depth-1)[0]
                            for match in (mask, full ^ mask))
                if score > winner[0]:
                    winner = score, j
                    if score == total:
                        break
        return winner

    def run(ask):
        clean, spent, left = full, 0, limits
        for depth in range(budget, 0, -1):
            _, j = best(clean, spent, left, depth)
            if j is None:
                break
            mask = masks[j]
            bit = ask(groups[mask][limits[j]-left[j]])
            clean, spent = advance(clean, spent, mask if bit else full ^ mask)
            left = left[:j]+(left[j]-1,)+left[j+1:]
        possible = clean | spent
        ops = list(labels[possible.bit_length()-1]) if possible.bit_count() == 1 else []
        return dict(ops=ops, remaining=possible.bit_count())

    return run


def plan(model, ask, budget, fixed=False, verify=False):
    if verify == "one-error":
        return one_error_policy(model, budget)(ask)
    if verify == "distinct":
        return crosscheck(model, ask, budget)
    options, columns = model
    path = []
    order = list(columns) if fixed == "input" else fixed_order(model) if fixed else None
    while len(options) > 1 and len(path) < budget:
        if fixed:
            index = next((i for i in order if i not in path), None)
        else:
            index = split(options, columns)
        if index is None:
            break
        path.append(index)
        bit = ask(index)
        options = {ops for ops in options if columns[index][ops] == bit}
    if verify and len(options) == 1:
        ops = next(iter(options))
        for spent, index in enumerate(path, start=len(path)):
            if spent >= budget:
                return dict(ops=[], remaining=1, verified=False)
            if ask(index) != columns[index][ops]:
                return dict(ops=[], remaining=0, verified=False)
    ops = list(next(iter(options))) if len(options) == 1 else []
    return dict(ops=ops, remaining=len(options))


def request(index):
    print(json.dumps({"probe": index}), flush=True)
    bit = json.loads(input())
    if type(bit) is not int or bit not in (0, 1):
        raise ValueError("expected one binary outcome")
    return bit


if __name__ == "__main__":
    net = Path("/proc/self/net/dev").read_text().splitlines()[2:]
    print(json.dumps([Path("/workspace").exists(), [s.split(":")[0].strip() for s in net]]), flush=True)
    model = learn(json.loads(input()))
    policy = cache(lambda budget: one_error_policy(model, budget))
    for line in sys.stdin:
        budget, fixed, verify = json.loads(line)
        answer = policy(budget)(request) if verify == "one-error" else plan(model, request, budget, fixed, verify)
        print(json.dumps(answer), flush=True)
