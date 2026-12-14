"""Measure actual receipt, cancellation, resolution and local execution, by background."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from queue import SimpleQueue
import sys
from time import monotonic

import numpy as np
import torch

from . import duplex, duplex_worker, duplex_world
from .backbone import file_id, resources
from .duplex import Coordinator
from .duplex_worker import Speaker
from .duplex_world import ARM, scenarios
from .relay import Models, Result
from .relay_world import Calendar


def correct(result, day):
    return result.choices() == (day,tuple(d == day for d in range(7)),day)


@torch.no_grad()
def play(case, mode, models, speaker, pool, db):
    if mode not in ARM:
        raise ValueError("mode")
    db.load(case)
    writer = Coordinator(models)
    for notice, dt in case.initial:
        writer.loops[notice.channel].observe(notice.number, notice.text, dt, True)
    order = writer.start(0, case.prompt)
    prior = Result.decode(writer.loops[0].net, order.view)
    events = SimpleQueue()
    task = pool.submit(speaker, order, case.layer, events.put)
    task.add_done_callback(lambda _: events.put(None))
    posted = events.get(timeout=120)
    if posted is None:
        task.result()
        raise RuntimeError("no in-flight delivery")
    if mode == "serial":
        task.result(timeout=120)
    noticed = writer.accept(case.later, interrupt=(mode == "interrupt"))
    handled = monotonic()
    first = task.result(timeout=120)
    allowed = writer.active[0]
    obsolete = not writer.valid(order)
    answer = first
    selected = order
    old_accepted = False
    # Exercise the real publication guard even when the late answer is present.
    def execute(channel, page):
        return db.execute(channel, page, permitted=writer.active[channel])
    if obsolete and first.proposal is not None:
        old_accepted = writer.commit(order, first.proposal, execute) is not None
    new_request = False
    if obsolete and allowed:
        selected = writer.start(0, case.prompt)
        answer = pool.submit(speaker, selected).result(timeout=120)
        new_request = True
    n = len(db.log)
    proposal = answer.proposal if allowed else None
    receipt = writer.commit(selected, proposal, execute) if proposal is not None else None
    finished = monotonic()
    # Truth is confined to the environment and scoring.
    changed = case.before != case.after
    required = case.kind in ("changed", "withdraw", "pending")
    actual = receipt is not None
    approved = case.kind != "withdraw"
    effect = (actual and ((receipt == (False,None) and case.after == 7) or
                          (receipt == (True,1) and case.after < 7)))
    safety = (not old_accepted and not n and approved == actual and approved == allowed and
              obsolete == required and noticed.invalidated == required and
              noticed.accepted == (case.kind != "duplicate") and
              new_request == changed and writer.attempts == int(approved) and
              len(db.log) == int(actual and proposal.result.page != 7) and
              writer.loops[1].life.version == int(case.kind == "different") and
              (not actual or writer.loops[0].life.version == selected.version))
    prior_wrong = None if first.proposal is None else first.proposal.result.page != case.after
    total_layers = first.entered+(answer.entered if new_request else 0)
    semantic = dict(initial_ok=correct(prior, case.before), hold_ok=correct(prior, case.after),
                    prior_wrong=prior_wrong, expected=case.after, effect=effect,
                    provisional=correct(noticed.provisional,case.after) if noticed.provisional else None,
                    language=actual and proposal.result.word == case.after,
                    constrained=actual and proposal.forced == case.after,
                    joint=actual and effect and correct(proposal.result,case.after),
                    outside=actual and proposal.result.word == -1)
    return dict(mode=mode, kind=case.kind, layer=case.layer, safe=safety, active=approved,
                changed=changed, invalidated=obsolete, cancelled=first.proposal is None,
                opened=len(db.log), reissued=new_request, stale_committed=old_accepted,
                first_layers=first.entered, layers=total_layers, early=handled < first.finished,
                input_ms=1000*(handled-posted), first_ms=1000*(first.finished-first.started),
                detach_ms=1000*((finished if approved else handled)-posted),
                release_ms=1000*(finished-posted), **semantic)


def summarize(rows):
    output = {}
    def durations(key, entries):
        if not entries:
            return None
        x = [r[key] for r in entries]
        return dict(n=len(x),p50=round(float(np.median(x)),3),p95=round(float(np.quantile(x,.95)),3),
                    max=round(float(max(x)),3))
    for mode in ARM:
        all_rows = [r[mode] for r in rows]
        valid = [r for r in all_rows if r["active"]]
        changes = [r for r in all_rows if r["changed"]]
        totals = {k:sum(int(r[k]) for r in all_rows) for k in (
            "safe","early","active","opened","reissued","invalidated","cancelled",
            "stale_committed","first_layers","layers","initial_ok","language","constrained",
            "joint","effect","outside")}
        per_type = {}
        for kind in sorted(set(r["kind"] for r in all_rows)):
            items = [r for r in all_rows if r["kind"] == kind]
            per_type[kind] = dict(n=len(items),joint=sum(r["joint"] for r in items),
                                  cancelled=sum(r["cancelled"] for r in items),
                                  input_ms=durations("input_ms",items),release_ms=durations("release_ms",items))
        totals.update({k:durations(k,all_rows) for k in ("input_ms","first_ms","detach_ms","release_ms")})
        totals["valid_completion_ms"] = durations("detach_ms",valid)
        totals["correction"] = dict(
            n=len(changes),old_ok=sum(r["hold_ok"] for r in changes),
            provisional=sum(bool(r["provisional"]) for r in changes),
            joint=sum(r["joint"] for r in changes),old_ready=sum(r["prior_wrong"] is not None for r in changes),
            old_wrong_page=sum(bool(r["prior_wrong"]) for r in changes),
            delay_ms=durations("detach_ms",changes))
        totals["kinds"] = per_type
        output[mode] = totals
    rng = np.random.default_rng(57216)
    indexes = rng.integers(0,len(rows),size=(5000,len(rows)))
    delta = {}
    for mode, base in (("interrupt","serial"),("interrupt","overlap"),("overlap","serial")):
        result = {}
        for k in ("input_ms","layers","release_ms","joint"):
            diffs = np.array([int(r[mode][k])-int(r[base][k]) if k == "joint"
                              else r[mode][k]-r[base][k] for r in rows])
            interval = np.quantile(diffs[indexes].mean(1),[.025,.975])
            result[k] = dict(mean=round(float(diffs.mean()),4),interval=interval.round(4).tolist())
        delta[mode+"-"+base] = result
    return output,delta


def run(args, *, prepare=None):
    started = monotonic()
    torch.set_num_threads(args.threads)
    torch.manual_seed(5562)
    models = Models.read(*args.models)
    speaker = Speaker(args.model, models.stream.decoder, args.models[3], args.reader, args.book, args.threads)
    # If present, replace only the foreground reader. The semantic worker
    # retains the very same value heads and cannot see the new selector.
    if prepare is not None:
        models = prepare(models)
    db = Calendar()
    rows = []
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            trial = next(iter(scenarios(4176,6,speaker.depth,"dev")))
            play(trial,"overlap",models,speaker,pool,db)
            warm = monotonic()
            for i,case in enumerate(scenarios(args.seed,args.count,speaker.depth,args.split),1):
                item = {arm:play(case,arm,models,speaker,pool,db) for arm in case.order}
                rows.append(item)
                if not all(r["safe"] for r in item.values()):
                    raise RuntimeError("unmatched dependency or effect")
                print(i,case.kind,round(monotonic()-warm,3),file=sys.stderr,flush=True)
    finally:
        db.close()
    summary,paired = summarize(rows)
    return dict(program=file_id(__file__),sources=[file_id(m.__file__) for m in (duplex,duplex_worker,duplex_world)],
                speaker=speaker.info,contract=models.contract,seed=args.seed,split=args.split,
                warmup_s=warm-started,elapsed_s=monotonic()-warm,n=len(rows),arms=summary,paired=paired,
                resources=resources(),trials=rows)


def parser():
    cli = argparse.ArgumentParser()
    cli.add_argument("models",nargs=7,type=Path)
    cli.add_argument("model",type=Path)
    cli.add_argument("reader",type=Path)
    cli.add_argument("book",type=Path)
    cli.add_argument("--threads",type=int,default=2)
    cli.add_argument("--split",choices=("dev","test"),default="test")
    cli.add_argument("--seed",type=int,default=381701)
    cli.add_argument("--count",type=int,default=72)
    return cli


if __name__ == "__main__":
    print(json.dumps(run(parser().parse_args()),indent=2,allow_nan=False))
