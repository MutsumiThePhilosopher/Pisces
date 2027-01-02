"""Bounded, receipt-driven attention for the local Headlong workbench."""

import json
from math import fsum


WINDOW = 48
SAMPLES = 4


def recent_errors(runtime, eligible):
    """Read committed effect receipts from before the current planning cursor."""
    if not eligible:
        return []
    prior = runtime.db.execute(
        """SELECT action,result FROM headlong_plan WHERE result IS NOT NULL AND action IN ('verify','continue','backup')
           ORDER BY rowid DESC LIMIT ?""", (WINDOW,)
    )
    samples = []
    seen = set()
    for row in prior:
        if row["action"] not in eligible:
            continue
        result = json.loads(row["result"])
        effect_id = result["receipt"]["action_id"]
        cursor = result.get("effect_cursor")
        if not effect_id or effect_id in seen or type(cursor) is not int or cursor > runtime.cursor:
            continue
        if result.get("scope", "synthetic") != "synthetic":
            continue
        seen.add(effect_id)
        prediction, actual = result["prediction"], result["actual"]
        resource_error = actual["load_after"] - prediction["load_after"]
        probabilities = prediction.get("shadow", {}).get("outcome_probabilities") or {}
        # The experimental check adapter's report can be wrong. Only regular
        # verified workbench outcomes enter the external residual signal.
        observed = result["receipt"].get("calendar_result") if not result.get("planning") else None
        external_error = 1 - probabilities[observed] if observed in probabilities else None
        samples.append({"effect_id": effect_id, "cursor": cursor, "action": row["action"],
                        "resource_error": resource_error, "external_error": external_error})
        if len(samples) >= SAMPLES:
            break
    return samples


def rank(public, scores, forecasts, errors):
    """Compete only among activities already allowed by the workbench."""
    positive_debt = [min(5, max(0, x["resource_error"])) for x in errors]
    internal_pressure = fsum(positive_debt) / len(positive_debt) if positive_debt else 0
    external = [x["external_error"] for x in errors if x["external_error"] is not None]
    surprise = fsum(external) / len(external) if external else None
    terms = {}
    for action, score in scores.items():
        allocation_cost = max(0.0, forecasts[action].load_after - public["load"])
        allocation_cost = min(5.0, allocation_cost)
        resource = 12 * internal_pressure + 8 * max(0, public["load"] - 2) if action == "rest" else (
            -allocation_cost * (1 + internal_pressure)
        )
        concern = 4 if public["overdue"] and action == "verify" else 0
        # Surprise alone cannot add a candidate or change any scope. It also
        # needs two distinct verified effect receipts before it affects rank.
        world_evidence = 10 * surprise if action == "verify" and len(external) >= 2 else 0
        memory = 2 if public["memo"] and action in ("review", "associate") else 0
        terms[action] = {"relevance": score, "concern": concern, "resource_and_cost": resource,
                         "external_residual": world_evidence, "remembered_context": memory}
    combined = {action: fsum(items.values()) for action, items in terms.items()}
    winner = max(combined, key=combined.get)
    contributors = {
        "concern": public["overdue"],
        "resource": {"load": public["load"], "historical_error": internal_pressure},
        "external": {"usable_receipts": len(external), "mean_residual": surprise},
        "memory": bool(public["memo"]),
    }
    broadcast = {"selected": winner, "scores": combined, "components": terms,
                 "contributors": contributors, "history": errors}
    return combined, broadcast
