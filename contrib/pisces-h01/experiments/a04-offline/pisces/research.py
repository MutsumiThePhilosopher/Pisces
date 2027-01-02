"""Evaluator-side checks for the reused Genesis public development cases."""

from collections import Counter
from dataclasses import replace
from hashlib import sha256

from .genesis.activity import activity_pilot
from .genesis.controls import public_history_rule, repeatable_random, visible_rule
from .genesis.gym import FAMILIES, WAIT, Candidate, certify_pair, make_pair, score
from .genesis.transfer import transfer_pilot
from .storage import encode


def leak_checks(pair):
    first, *others = pair.episodes
    view = first.decision
    changed_time = replace(first.history[0], dt_ms=first.history[0].dt_ms + 1)
    damaged = {
        "answer": replace(first, decision=replace(view, observation=replace(
            view.observation, value=min(first.acceptable)))),
        "menu_position": replace(first, decision=replace(view, candidates=view.candidates[1:] + view.candidates[:1])),
        "time": replace(first, history=(changed_time, *first.history[1:])),
        "illegal_menu": replace(first, decision=replace(view, candidates=(*view.candidates, Candidate("PRIVATE")))),
    }
    rejected = {}
    for name, changed in damaged.items():
        try:
            certify_pair(replace(pair, episodes=(changed, *others)))
        except ValueError:
            rejected[name] = True
        else:
            rejected[name] = False
    return rejected


def run_development_controls():
    seed = 328
    pairs = [make_pair(family, value) for family in FAMILIES for value in range(seed, seed + 20)]
    training = [pair for pair in pairs if pair.family != "F06" and pair.seed < seed + 10]
    held = [pair for pair in pairs if pair not in training]
    total = {}
    for pair in held:
        certify_pair(pair)
        policies = {
            "public_history": lambda arm: public_history_rule(arm.history, arm.decision),
            "current_frame": lambda arm: visible_rule(arm.decision),
            "fixed_wait": lambda arm: WAIT.id,
            "random": lambda arm: repeatable_random(arm.decision, pair.seed),
        }
        for name, policy in policies.items():
            hits = [score(arm, policy(arm)) for arm in pair.episodes]
            total.setdefault(name, Counter()).update(
                correct=sum(hits), decisions=len(hits), complete_groups=int(all(hits)), groups=1
            )
    splits = {"public_training": [pair.id for pair in training], "public_development": [pair.id for pair in held]}
    return {"scope": "public_synthetic_development", "seed": seed, "split_hash": sha256(encode(splits).encode()).hexdigest(),
            "split": splits, "F01_F06": total, "F07": activity_pilot(), "F08": transfer_pilot(),
            "leak_injections": leak_checks(held[0])}
