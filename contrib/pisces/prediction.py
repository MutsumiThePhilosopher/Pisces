"""Bounded forecasts and action costs for the simulated workbench."""

PREDICTORS = ("table", "experience", "drift", "consolidated", "mixture", "lookahead")
POLICIES = ("baseline", "value")
HISTORY_LIMIT = 8
FOUND = "confirmation_found"
MISSING = "confirmation_missing"
CHECK_COST = 2.0
MISSED_FOUND_COST = 5.0
MIN_FEEDBACK = 3


def forecasts(predictor, actions, history):
    """Forecast each legal action before execution using earlier adjudicated effects."""
    if predictor not in PREDICTORS:
        raise ValueError("unknown forecast mode")
    outcomes = {"continue": "backup_prepared"}
    results = {action: {"source": "transition_table", "external": outcomes.get(action, "unchanged"),
                        "internal_units": int(action != "rest")} for action in actions}
    if "check" not in results:
        return results

    probability, receipt_ids = 0.0, []
    source = "transition_table"
    if predictor == "consolidated":
        results["check"] = consolidated(history)
        return results
    if predictor == "experience":
        source = "discounted_receipts_v1"
        # Symmetric Beta prior plus geometrically discounted, verified feedback.
        weighted_found, total = 0.5, 1.0
        for index, (candidate, outcome) in enumerate(history):
            weight = 0.60 ** index
            weighted_found += weight * (outcome == FOUND)
            total += weight
            receipt_ids.append(candidate)
        probability = weighted_found / total
    if predictor == "lookahead":
        results["check"] = lookahead(history)
        return results
    if predictor == "mixture":
        results["check"] = mixture(history)
        return results
    if predictor == "drift":
        results["check"] = drift(history)
        return results
    results["check"] = {"source": source, "external": FOUND if probability > 0.5 else MISSING,
                        "p_found": probability, "feedback": receipt_ids, "internal_units": 1}
    return results


def action_costs(options):
    """Compare fixture costs over the predictor's decision horizon."""
    forecast = options.get("check")
    if forecast is None or len(forecast["feedback"]) < MIN_FEEDBACK:
        return {}
    if forecast.get("source") == "mixture_lookahead_v1":
        return dict(forecast["expected_costs"])
    return {"check": CHECK_COST, "rest": MISSED_FOUND_COST * forecast["p_found"]}


def drift(history, switch=.12):
    """Filter a binary hidden regime across observed and skipped appointments."""
    return _filter(history, switch)[0]


def _filter(history, switch):
    evidence = 1.0
    high = .5
    refs = []
    skipped = 0
    for candidate, outcome in reversed(history):
        if outcome is not None:
            if outcome not in (FOUND, MISSING) or not candidate:
                raise ValueError("expected a settled check or an unobserved appointment")
            refs.append(candidate)
            likelihood = .9 if outcome == FOUND else .1
            marginal = high*likelihood + (1-high)*(1-likelihood)
            evidence *= marginal
            high = high*likelihood / marginal
            skipped = 0
        else:
            skipped += 1
        high = high*(1-switch) + (1-high)*switch
    probability = .1 + .8*high
    return dict(source="two_state_drift_v1", p_high=high, p_found=probability,
                external=FOUND if probability > .5 else MISSING, internal_units=1,
                feedback=refs[::-1], skipped=skipped), evidence


def mixture(history):
    """Average competing transition models using only settled observations."""
    # Equal priors. With at most 64 observations each likelihood is >= 0.1**64.
    rates = (.04, .12, .50, .94)
    models = [_filter(history[:64], rate) for rate in rates]
    mass = sum(score for _, score in models)
    high = sum(model["p_high"] * score for model, score in models) / mass
    probability = .1 + .8*high
    return dict(models[0][0], source="switch_mixture_v1", p_high=high, p_found=probability,
                external=FOUND if probability > .5 else MISSING,
                regimes=[dict(switch=rate, weight=score/mass, p_found=model["p_found"])
                         for rate, (model, score) in zip(rates, models)])


def consolidated(history, *, use_summary=True):
    """Compress earlier observations into a bounded prior over this source."""
    rows = [(key, value) for key, value in history[:64] if key and value in (FOUND, MISSING)]
    recent, earlier = rows[:HISTORY_LIMIT], rows[HISTORY_LIMIT:]
    result = forecasts("experience", ["check"], recent)["check"]
    result["source"] = "consolidated_receipts_v1"
    if not use_summary or not earlier:
        return result
    hits = sum(value == FOUND for _, value in earlier)
    n = len(earlier)
    # Cap the influence so that eight consecutive misses can reverse the decision.
    weight = min(1.5, n/8)
    mass = 1 + sum(.60**i for i in range(len(recent)))
    probability = (result["p_found"]*mass + weight*(hits+1)/(n+2))/(mass+weight)
    result.update(p_found=probability, external=FOUND if probability > .5 else MISSING,
                  summary=dict(found=hits, total=n, weight=weight))
    return result


def lookahead(history):
    """Plan over three equally weighted opportunities on the same simulated source."""
    def evaluate(past, depth):
        current = mixture(past)
        p = current["p_found"]
        costs = dict(check=CHECK_COST, rest=MISSED_FOUND_COST*p)
        branches = {}
        if depth > 1:
            # A skipped opportunity advances time without a negative observation.
            for name, observation in (("found", FOUND), ("missing", MISSING), ("skip", None)):
                hypothetical = ("hypothetical", observation) if observation else (None, None)
                child = evaluate([hypothetical, *past[:63]], depth-1)
                branches[name] = dict(next_p=child["p_found"], future_cost=min(child["expected_costs"].values()))
            costs["check"] += p*branches["found"]["future_cost"] + (1-p)*branches["missing"]["future_cost"]
            costs["rest"] += branches["skip"]["future_cost"]
        return dict(current, source="mixture_lookahead_v1", horizon=depth,
                    expected_costs=costs, branches=branches)

    return evaluate(history, 3)
