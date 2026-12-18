"""Cross-check unconditional, binary forecasts of digital publication changes.

Only the networkless operator reader uses this verifier. Its inputs are
previously checked offers and their matching observation events from a single
native root. No web request, credential, command or model text is needed.
"""
from __future__ import annotations

import math
from collections import Counter

from pisces_h01 import snapshots, web
from pisces_h01.codec import hashed, number, require


METRICS = ("report_registered", "report_verified", "report_contradicted",
           "report_unscored", "report_mean_brier_micro")


def eligible(payload):
    """The small, explicitly declared subset that the reviewer can re-score."""
    t = payload["target"]
    return (set(t) == {"matcher", "topic", "object"} and t["matcher"] == "event/v1"
            and t["topic"] == snapshots.TOPIC and t["object"] in web.SOURCES
            and payload.get("outcomes") in (["changed", "same"], ["same", "changed"])
            and not payload["conditions"])


def scores(events, root):
    """Recompute the evidence, score and surprise. Count the last decision once.

    No judgement at the end of the finite window is not a negative result.
    Cancelled, unobserved, invalid, pending, and inapplicable entries carry
    zero *weight*, never a fabricated score of zero.
    """
    registered, decisions, readings = {}, {}, {}
    observations = []
    accepted = {"h01.prediction.registered": "model",
                "h01.observation.recorded": "observer",
                "h01.prediction.resolved": "engine"}
    for index, row in enumerate(events):
        kind = row.get("kind")
        if row.get("type") != "h01" or kind not in accepted:
            continue
        p = row["payload"]
        if kind == "h01.prediction.registered":
            if not eligible(p):
                continue
        elif kind == "h01.observation.recorded":
            if p["matcher"] != "event/v1" or p["detail"].get("topic") != snapshots.TOPIC:
                continue
        elif p["prediction"] not in registered:
            continue
        require(row["producer"] == accepted[kind] and row["mode"] == "actual"
                and row["identity_id"] == row["branch_id"] == root, "report_source")
        sid = row["step_id"]
        if kind == "h01.prediction.registered":
            probs = p["probabilities"]
            require(sid not in registered and len(probs) == 2
                    and all(number(v, 0, 1) == v for v in probs)
                    and abs(math.fsum(probs)-1) < 1e-9
                    and row["observed_at"] < p["start"] < p["deadline"], "report_commitment")
            registered[sid] = (index, p, row["observed_at"])
        elif kind == "h01.observation.recorded":
            require(p["covered"] is True and p["detail"]["value"] in ("changed", "same")
                    and sid not in readings and row["occurred_at"] <= row["observed_at"],
                    "report_evidence")
            readings[sid] = row
            observations.append((row["occurred_at"], index, sid))
        else:
            pid = p["prediction"]
            seq, pred, when = registered[pid]
            require(p["previous"] == decisions.get(pid, (None,))[0] and pid in row["causal_refs"]
                    and p["commitment"] == hashed(pred) and p["basis"] == pred["basis"]
                    and not p["conditions"] and row["observed_at"] >= when, "report_link")
            if p["actual"] is None:
                require(p["status"] in ("cancelled", "inapplicable", "invalid", "expired_unobserved")
                        and p["brier"] is None and p["surprise"] is None, "report_missing")
            else:
                applicable = ((at, pos, ref) for at, pos, ref in observations
                              if seq < pos and pred["start"] <= at <= pred["deadline"]
                              and readings[ref]["payload"]["object"] == pred["target"]["object"]
                              and readings[ref]["observed_at"] <= pred["deadline"]+pred["grace"])
                chosen = min(applicable, default=None)
                require(chosen and p["evidence"] == [chosen[2]] and chosen[2] in row["causal_refs"]
                        and chosen[0] == p["sample_at"]
                        and readings[chosen[2]]["observed_at"] <= row["observed_at"], "report_window")
                actual = readings[chosen[2]]["payload"]["detail"]["value"]
                outcome = pred["outcomes"].index(actual)
                prob = pred["probabilities"]
                status = "verified" if prob[outcome] > prob[1-outcome] else "contradicted"
                require(p["actual"] == actual and p["reason"] == "observed" and p["status"] == status
                        and p["brier"] == round((prob[0]-int(outcome == 0))**2, 12)
                        and p["surprise"] == round(-math.log(max(pred["epsilon"], prob[outcome])), 12),
                        "report_score")
            decisions[pid] = sid, p
    values = [p for _, p in decisions.values() if p["actual"] is not None]
    counts = Counter(p["status"] for p in values)
    return dict(report_registered=len(registered), report_verified=counts["verified"],
                report_contradicted=counts["contradicted"], report_unscored=len(registered)-len(values),
                # Integer micro-units for the fixed-width aggregate. Only meaningful with a denominator.
                report_mean_brier_micro=round(1e6*math.fsum(p["brier"] for p in values)/len(values))
                if values else None)
