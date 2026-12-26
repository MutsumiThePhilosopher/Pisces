"""Chronological offline forecast replay with no provider calls or simulated outcomes."""
import argparse
import json
from pathlib import Path
from statistics import mean, median
from types import SimpleNamespace

from pisces_h01.continuity.self_model import forecast_output


P = json.loads(Path(__file__).with_name("live-usage-forecast-protocol.json").read_text())


def work(rows):
    if len(rows) != P["calls"] or [r["ordinal"] for r in rows] != list(range(1, len(rows)+1)):
        raise ValueError("incomplete or reordered frozen stream")
    bindings = ("role", "provider", "model", "mode", "effort", "receive")
    if any(any(row.get(k) != P[k] for k in bindings) or row.get("matched") is not True
           or type(row.get("completed")) is not bool or row.get("remote_end") is not True
           or row.get("harness_end") is not True
           or type(row.get("output")) is not int or not 0 <= row["output"] <= P["receive"] for row in rows):
        raise ValueError("receipt or comparable scope mismatch")
    profile = SimpleNamespace(**{k: P[k] for k in ("provider", "mode", "model")}, domains=("synthetic",))
    journal = SimpleNamespace(grant="replay", epoch=1, boot="replay", events={})
    gate = SimpleNamespace(j=journal, controls=SimpleNamespace(fence=lambda _role: (1, 1)),
                           cfg=SimpleNamespace(self_no_feedback=False))
    choices = {"receive": P["receive"], "effort": P["effort"]}
    half_ceiling = P["receive"]/2
    warmup = [row["output"] for row in rows[:P["warmup_calls"]] if row["completed"]]
    frozen = median(warmup) if warmup else half_ceiling
    values = []
    prior = []
    for row in rows:
        ordinal = row["ordinal"]
        forecast = forecast_output(gate, profile, choices, prior)
        if ordinal > P["warmup_calls"]:
            eligible = [past for past in prior if past.data["state"] == "completed"]
            expected = [past.ref for past in reversed(eligible[-P["history"]:])]
            basis = "closed_receipts" if eligible else "half_approved_bound"
            if forecast["basis"] != basis or forecast["refs"] != expected:
                raise ValueError("ineligible or future receipt in forecast")
            values.append(dict(ordinal=ordinal, actual=row["output"], completed=row["completed"],
                               rolling_history=forecast["point"], history_refs=forecast["refs"],
                               fixed_half_ceiling=half_ceiling, freeze_first_four=frozen,
                               last_observation=(eligible[-1].data["receipt"]["usage"]["out_tok"]
                                                 if eligible else half_ceiling)))
        journal.events[ordinal] = dict(kind="compute.terminal", grant=journal.grant, epoch=journal.epoch,
                                       boot=journal.boot, seq=ordinal)
        state = "completed" if row["completed"] else "excluded"
        data = dict(role=P["role"], fence=(1, 1), provider=P["provider"], mode=P["mode"],
                    state=state, accounting="known", presented=True, effort=P["effort"], receive=P["receive"],
                    receipt=dict(model=P["model"], state=state, remote_end=True,
                                 harness_end=True, retries=0, usage={"out_tok": row["output"]}))
        prior.append(SimpleNamespace(ref=ordinal, data=data, domains=("synthetic",)))
    return values


def scores(values):
    width, remainder = divmod(len(values), P["windows"])
    if not width or remainder:
        raise ValueError("windows must cover every evaluation")
    threshold = P["receive"] * P["high_usage_fraction"]
    names = ["rolling_history", *P["controls"]]
    summary = {}
    for name in names:
        errors = [abs(row[name]-row["actual"]) for row in values]
        summary[name] = dict(mae=round(mean(errors), 6),
                             window_mae=[round(mean(errors[i:i+width]), 6)
                                         for i in range(0, len(values), width)],
                             predicted_high=sum(row[name] >= threshold for row in values),
                             false_high=sum(row[name] >= threshold > row["actual"] for row in values),
                             missed_high=sum(row["actual"] >= threshold > row[name] for row in values))
    rolling = summary["rolling_history"]
    comparisons = {}
    for control in ["fixed_half_ceiling", "freeze_first_four"]:
        baseline = summary[control]
        gain = round(baseline["mae"] - rolling["mae"], 6)
        winning = sum(old > new for old, new in zip(baseline["window_mae"], rolling["window_mae"], strict=True))
        comparisons[control] = dict(mae_gain=gain, winning_windows=winning,
                                    passes=gain >= P["minimum_mae_gain"] and winning >= P["minimum_winning_windows"])
    return dict(status="PASS" if all(v["passes"] for v in comparisons.values()) else "FAIL",
                matched_requests=P["calls"], scored=len(values), history_window=P["history"],
                noncompleted_targets=sum(not row["completed"] for row in values),
                actual_high=sum(r["actual"] >= threshold for r in values), threshold=threshold,
                scores=summary, comparisons=comparisons, new_model_calls=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    values = work([json.loads(line) for line in args.receipts.read_text().splitlines()])
    if args.predictions:
        with args.predictions.open("x") as out:
            for row in values:
                out.write(json.dumps(row, sort_keys=True)+"\n")
    print(json.dumps(scores(values), indent=2, sort_keys=True))
