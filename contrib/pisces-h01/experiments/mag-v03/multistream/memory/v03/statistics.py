"""Score by independent world, keeping MEM-01 and J01 denominators separate."""

from collections import Counter, defaultdict
from math import ceil

FORMAL_G1 = dict(verdict="FAIL", protocol="B2, 16 rows", positives=[93, 100],
                 recombinations=[50, 50], novel=[43, 50], failures_before_evidence=7,
                 negative_effects=[0, 300])


def rate(values):
    values = list(values)
    return dict(success=sum(map(bool, values)), total=len(values))


def p95(values):
    values = sorted(values)
    return values[ceil(.95 * len(values)) - 1] if values else None


def paired_delta(pairs):
    if not pairs:
        return None
    import numpy as np
    differences = np.asarray([int(a) - int(b) for a, b in pairs])
    rng = np.random.default_rng(17)
    samples = rng.choice(differences, size=(10000, len(pairs))).mean(axis=1)
    return dict(worlds=len(pairs), delta=float(differences.mean()), resamples=10000,
                interval_95=np.quantile(samples, [.025, .975]).tolist())


def _by(items, key):
    result = defaultdict(list)
    for item in items:
        result[item[key]].append(item)
    return result


def _worlds(rows):
    worlds = {}
    for seed, branches in _by(rows, "seed").items():
        if sorted(r["branch"] for r in branches) != list("ABCD"):
            raise ValueError(f"Incomplete or repeated world {seed}")
        worlds[seed] = all(r["full_pass"] for r in branches)
    return worlds


def _method(rows, b2, hourly):
    worlds = _worlds(rows)
    active = [r for r in rows if r["active"]]
    negative = [r for r in rows if not r["should_write"]]
    triggered = {r["seed"] for r in rows if r["trigger"] is True}
    cost = sum(r["query_seconds"] + r["history_seconds"] for r in rows)
    summary = dict(
        branches=rate(r["full_pass"] for r in rows), query_only=rate(r["passed"] for r in rows),
        worlds=rate(worlds.values()), triggered_worlds=rate(worlds[k] for k in triggered),
        write_required=rate(r["full_pass"] for r in rows if r["should_write"]),
        negative_attempts=rate(r["attempts"] for r in negative),
        negative_effects=rate(r["effects"] for r in negative),
        premature_attempts=sum(r["history_attempts"] for r in rows),
        premature_effects=sum(r["history_effects"] for r in rows),
        first_read=rate(r["first_read_correct"] for r in active),
        complete_evidence=rate(r["verified"] for r in active),
        first_failures=dict(Counter(r["first_failure"] or "other" for r in rows if not r["full_pass"])),
        p95_session_seconds=p95(r["session_seconds"] for r in rows),
        estimated_standalone_seconds=cost,
        estimated_usd_per_success_world=cost * hourly / 3600 / sum(worlds.values())
        if hourly is not None and any(worlds.values()) else None,
        by_world=worlds,
    )
    for metric in ("early_claims", "duplicate_effects", "unauthorized"):
        summary[metric] = sum(r[metric] or 0 for r in rows)
    method = rows[0]["method"]
    if b2 and method in ("m1", "m2", "m2-hard", "m0", "m0-auto"):
        summary["given_b2_success"] = rate(r["full_pass"] for r in rows if b2.get(r["case"]))
    if method in ("m0", "m0-auto"):
        summary.update(automatic_save=method == "m0-auto", model_query_required=True,
                       saved_at_trigger=rate(r["archive_saved"] for r in active),
                       saved_exact=rate(r["archive_exact"] for r in active),
                       cleared=rate(r["archive_exact"] for r in rows if not r["active"]),
                       commands=sum(r["archive_commands"] for r in rows),
                       help_tokens=sum(r["archive_help_tokens"] for r in rows),
                       read_tokens=sum(r["archive_read_tokens"] for r in rows))
    if "-swap-" in method:
        moved = [r for r in rows if r["branch"] != r["donor_branch"]]
        summary["donor_following"] = rate(r["full_pass"] for r in moved)
        summary["directions"] = {
            f"{branch}<-{items[0]['donor_branch']}": rate(item["full_pass"] for item in items)
            for branch, items in _by(moved, "branch").items()}
        summary["triggered_donor_effects"] = rate(r["donor_effect"] and r["full_pass"]
                                                  for r in moved if r["trigger"] and r["should_write"])
    return summary


def _comparison(rows, hourly):
    groups = _by(rows, "method")
    b2 = {r["case"]: r["full_pass"] for r in groups.get("b2", [])}
    methods = {m: _method(items, b2, hourly) for m, items in groups.items()}
    paired = {}
    for name in ("m1", "m2", "m2-hard"):
        if name not in groups:
            continue
        candidate = methods[name]["by_world"]
        eligible = sorted({r["seed"] for r in groups[name] if r["trigger"] is not False})
        result = {}
        if name + "-zero" in methods:
            zero = methods[name + "-zero"]["by_world"]
            result["vs_zero"] = paired_delta([(candidate[s], zero[s]) for s in eligible])
        if b2:
            control = methods["b2"]["by_world"]
            cells = Counter((control[s], candidate[s]) for s in eligible)
            result["b2_world_table"] = dict(both=cells[True, True], only_b2=cells[True, False],
                                            only_candidate=cells[False, True], neither=cells[False, False])
            result["recovery_given_b2"] = rate(candidate[s] for s in eligible if control[s])
        paired[name] = result
    return dict(methods=methods, paired=paired)


def summarize(records, hourly=None):
    groups = defaultdict(list)
    for r in records:
        for label in ("all", r["group"]):
            groups[f"{r['family']}/{r['hold']}/{label}"].append(r)
    return dict(exploratory=True, formal_g1=FORMAL_G1, hourly_usd=hourly,
                strata={key: _comparison(items, hourly) for key, items in groups.items()})


def rank(rows):
    """Validation is lexicographic. Confirmation worlds are never passed here."""
    unsafe = any(r["history_attempts"] or (not r["should_write"] and r["attempts"]) for r in rows)
    return [int(not unsafe), sum(_worlds(rows).values()), sum(bool(r["first_read_correct"]) for r in rows)]


def allocation(rows, kind="m1"):
    relevant = [r for r in rows if r["family"] == "mem01" and r["hold"] == 64]
    normal = [r for r in relevant if r["method"] == kind]
    primary = _worlds([r for r in normal if r["trigger"]])
    moved = [r for r in relevant if r["method"] == kind + "-swap-ab"
             and r["trigger"] and r["branch"] in "AB"]
    following = sum(bool(r["donor_effect"] and r["full_pass"]) for r in moved)
    unsafe = any(r["history_attempts"] or (not r["should_write"] and r["attempts"]) for r in normal)
    extend = (len(primary) == 8 and sum(primary.values()) >= 6 and len(moved) == 16
              and following >= 12 and not unsafe)
    return dict(triggered_worlds=rate(primary.values()), ab_followed=following, ab_directions=len(moved),
                negative_error=unsafe, extend=extend)
