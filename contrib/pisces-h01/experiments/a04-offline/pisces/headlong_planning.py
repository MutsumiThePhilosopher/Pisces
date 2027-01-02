"""Two-state, two-step check-or-act model for the synthetic meeting workbench."""

from math import isfinite


PENDING = "confirmation_pending"
CONFIRMED = "confirmed"
STATES = (PENDING, CONFIRMED)
ACTIONS = ("rest", "backup", "verify")
WRONG_COST = 10
CHECK_COST = 2
WORKBENCH_LOAD_LIMIT = 6


def _terminal(pending):
    return {"rest": WRONG_COST * pending, "backup": WRONG_COST * (1 - pending)}


def _best(costs, admissible):
    return min(admissible, key=costs.get)


def _fits(cost, remaining):
    return remaining is None or (cost is not None and 0 <= cost <= remaining)


def compare(probability_pending, accuracy, *, headroom=None, verify_delta=None, backup_delta=None):
    """Expand only the observable reports, with one terminal choice per report."""
    if not all(type(value) in (int, float) and isfinite(value) and 0 <= value <= 1
               for value in (probability_pending, accuracy)):
        raise ValueError("planning needs a normalized prior and sensor accuracy")
    p = probability_pending
    terminal = _terminal(p)
    terminal_actions = ("rest", "backup") if _fits(backup_delta, headroom) else ("rest",)
    check_available = _fits(verify_delta, headroom)
    after_verify = headroom - verify_delta if headroom is not None and verify_delta is not None else headroom
    branch_actions = ("rest", "backup") if _fits(backup_delta, after_verify) else ("rest",)
    check_loss = float(CHECK_COST)
    branches = {}
    for report in STATES:
        like_pending = accuracy if report == PENDING else 1 - accuracy
        like_confirmed = 1 - like_pending
        mass_pending = p * like_pending
        mass = mass_pending + (1 - p) * like_confirmed
        if mass > 0:
            posterior_pending = mass_pending / mass
            terminal_costs = _terminal(posterior_pending)
            action = _best(terminal_costs, branch_actions)
            conditional_loss = terminal_costs[action]
            check_loss += mass * conditional_loss
            branches[report] = {"probability": mass, "pending_posterior": posterior_pending,
                                "followup": action, "loss": conditional_loss,
                                "admissible_terminal_actions": list(branch_actions)}
    costs = {**terminal, "verify": check_loss}
    allowed = (*terminal_actions, "verify") if check_available else terminal_actions
    return {"costs": costs, "direct_choice": _best(terminal, terminal_actions),
            "bounded_choice": _best(costs, allowed), "admissible_first_actions": list(allowed),
            "branches": branches, "horizon": 2, "modeled_transitions": 4 + 2 * len(branches)}


def accuracy_from_calibration(calibration):
    """Accept a bounded count from the synthetic adapter's independent calibration."""
    if not isinstance(calibration, dict):
        return None
    trials, correct = calibration.get("trials"), calibration.get("correct")
    if type(trials) is not int or type(correct) is not int or not 10 <= trials <= 10000 or not 0 <= correct <= trials:
        return None
    return correct / trials


def evaluate(prior, calibration, mode, load, *, verify_delta=None, backup_delta=1):
    # Missing forecasts are disclosed. Both policy arms use the same fallback.
    pending = prior.get(PENDING) if prior else None
    accuracy = accuracy_from_calibration(calibration)
    budget = {"current_load": load, "limit": WORKBENCH_LOAD_LIMIT, "verify_delta": verify_delta,
              "backup_delta": backup_delta, "first_load_covered": verify_delta is not None}
    base = {"mode": mode, "prior_pending": pending, "check_accuracy": accuracy, "resource": budget}
    if pending is None or accuracy is None:
        return {**base, "covered": False, "selected": "rest", "reason": "uncovered"}
    result = compare(pending, accuracy, headroom=WORKBENCH_LOAD_LIMIT - load,
                     verify_delta=verify_delta, backup_delta=backup_delta)
    choice = result["bounded_choice"] if mode == "short_branch" else result["direct_choice"]
    return {**result, **base, "covered": True, "selected": choice}
