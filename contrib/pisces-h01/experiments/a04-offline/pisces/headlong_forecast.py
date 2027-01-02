"""Receipt-calibrated shadow forecasts for the synthetic workbench."""

from math import fsum

from .storage import encode, transaction


MIN_SUPPORT = 2
HISTORY_LIMIT = 64


def condition(public, action):
    return encode([action, public["calendar_source"], public["overdue"], public["meeting"] is not None])


def remember(runtime, proposal, result):
    receipt = result["receipt"]
    effect_id = receipt["action_id"]
    # A branch sensor's report is an observation, not independently verified
    # latent truth. Do not feed it into the prior estimator as a verified label.
    if (effect_id is None or result["scope"] != "synthetic"
            or (result["action"] == "verify" and proposal.get("planning"))):
        return
    load_delta = result["actual"]["load_after"] - proposal["public"]["load"]
    outcome = receipt.get("calendar_result", receipt["observation"])
    runtime.db.execute("""INSERT OR IGNORE INTO headlong_observation
                          (effect_id,condition,outcome,load_delta,effect_cursor,first_load_delta)
                          VALUES (?,?,?,?,?,?)""",
                       (effect_id, condition(proposal["public"], result["action"]),
                        outcome, load_delta, result["effect_cursor"], receipt["load_delta"]))


def record_result(runtime, proposal, result):
    with transaction(runtime.db):
        remember(runtime, proposal, result)
        runtime.db.execute("UPDATE headlong_plan SET result=? WHERE plan_id=?",
                           (encode(result), result["plan_id"]))


def observations(runtime, public, action):
    return [dict(row) for row in runtime.db.execute(
        """SELECT effect_id,outcome,load_delta,first_load_delta FROM headlong_observation
           WHERE condition=? AND effect_cursor<=? ORDER BY effect_cursor DESC,rowid DESC LIMIT ?""",
        (condition(public, action), runtime.cursor, HISTORY_LIMIT),
    )][::-1]


def estimate(history, *, action):
    outcome_space = ("confirmed", "confirmation_pending") if action == "verify" else ()
    count = len(history)
    estimate = {"support": count, "evidence": [sample["effect_id"] for sample in history],
                "mean_load_delta": None, "mean_first_load_delta": None, "first_load_support": 0,
                "outcome_probabilities": None}
    first_loads = [sample["first_load_delta"] for sample in history if sample.get("first_load_delta") is not None]
    estimate["first_load_support"] = len(first_loads)
    if len(first_loads) >= MIN_SUPPORT:
        estimate["mean_first_load_delta"] = fsum(first_loads) / len(first_loads)
    if count < MIN_SUPPORT:
        return estimate
    estimate["mean_load_delta"] = fsum(sample["load_delta"] for sample in history) / count
    if outcome_space and all(sample["outcome"] in outcome_space for sample in history):
        denominator = count + len(outcome_space)
        estimate["outcome_probabilities"] = {
            outcome: (1 + sum(sample["outcome"] == outcome for sample in history)) / denominator
            for outcome in outcome_space
        }
    return estimate
