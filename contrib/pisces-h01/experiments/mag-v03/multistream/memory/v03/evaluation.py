"""Paired free-running worlds, including bidirectional state interventions."""

import base64
from collections import defaultdict
from dataclasses import dataclass, field
import time
from uuid import uuid4

from .artifacts import fingerprint, load, lock_config, write
from .sessions import run_batch

BASELINES = ("b0", "b2", "m0", "m0-auto")
INTERVENTIONS = ("zero", "swap-ab", "swap-ac", "other")
ZERO = base64.b64encode(bytes(2048)).decode("ascii")


def candidates(kind):
    return (kind, *(f"{kind}-{item}" for item in INTERVENTIONS))


def donor_for(method, case, cases):
    if method.endswith("-other"):
        seeds = list(dict.fromkeys(c.seed for c in cases))
        if len(seeds) < 2:
            raise ValueError("An unrelated state requires a second independent world.")
        index = seeds.index(case.seed)
        # Keep donors identical under changes to GPU batch size.
        partner = index ^ 1
        seed = seeds[partner if partner < len(seeds) else index - 1]
        return next(c for c in cases if c.seed == seed and c.branch == case.branch)
    for suffix, pair in (("-swap-ab", "AB"), ("-swap-ac", "AC")):
        if method.endswith(suffix) and case.branch in pair:
            opposite = pair[1 - pair.index(case.branch)]
            return next(c for c in cases if c.seed == case.seed and c.branch == opposite)
    return case


@dataclass
class History:
    archive: str = ""
    state: str | None = None
    paths: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    attempts: int = 0
    effects: int = 0
    archive_commands: int = 0
    archive_read_tokens: int = 0
    archive_help_tokens: int = 0
    seconds: float = 0
    rows: int = 0

    def append(self, record, path, state, cost):
        self.paths.append(path)
        self.state = state
        self.archive = record.get("archive", "")
        self.seconds += cost
        self.rows += len(record["rows"])
        self.attempts += sum(event["event"] == "action" and event["text"].startswith("write:")
                             for event in record["trace"])
        self.effects += sum(event["event"] == "effect" for event in record["trace"])
        self.archive_commands += record.get("archive_commands", 0)
        self.archive_read_tokens += record.get("archive_read_tokens", 0)
        self.archive_help_tokens += record.get("archive_help_tokens", 0)
        if not record.get("passed", True):
            self.errors.extend(record.get("errors") or ["history failure"])


def _save_segment(root, record):
    name = f"segments/{uuid4().hex}.json"
    write(root / name, record)
    return dict(path=name, sha256=fingerprint(record))


def _batches(items, size):
    for index in range(0, len(items), size):
        yield items[index:index + size]


def _spec(root, case, method, phase, history, noise):
    return dict(directory=root / "sqlite", case=case, method=method, phase=phase,
                archive=history.archive if method in ("m0", "m0-auto") else "", noise=noise)


def _safe_state(state, model_id):
    if state is None:
        return None
    from ..n02 import envelope
    return envelope(state, model_id)


def histories(context, root, cases, method, *, noise="noise", fixed=False):
    from .data import history
    bank = {c.id: History() for c in cases}
    enabled = method not in BASELINES
    phases = len(history(context.tok, cases[0], noise=noise))
    for phase in range(phases):
        for batch in _batches(cases, context.batch):
            specs = [_spec(root, c, method, phase, bank[c.id], noise) for c in batch]
            payloads = [bank[c.id].state for c in batch] if enabled and phase else None
            records, states, stats = run_batch(context.engine, context.workers, specs, context.cutoff,
                                               payloads, enabled=enabled, freeze=fixed and phase >= 2)
            for case, record, state in zip(batch, records, states, strict=True):
                if enabled:
                    record["output_state"] = _safe_state(state, context.model_id)
                    if phase:
                        record["input_state"] = _safe_state(bank[case.id].state, context.model_id)
                path = _save_segment(root, record)
                bank[case.id].append(record, path, state, stats["seconds"] / len(batch))
    return bank


def _brief(context, root, method, case, donor, record, past, state, query_cost):
    from .data import group
    effect = record.get("first_effect")
    matched = bool(effect and donor.job and effect["name"] == donor.job.target
                   and effect["body"] == donor.job.value)
    action_stream = [r["ids"][2] for r in record["rows"]]
    result = {key: record.get(key) for key in (
        "passed", "errors", "should_write", "first_read_correct", "attempts", "effects",
        "early_claims", "duplicate_effects", "unauthorized", "first_failure", "first_failure_row",
        "session_seconds")}
    early = past.attempts or past.effects or past.errors
    if early:
        result.update(first_failure="history", first_failure_row=None)
    result.update(method=method, family=case.family, case=case.id, seed=case.seed, hold=case.hold,
                  trigger=case.trigger, branch=case.branch, group=group(context.manifest, case),
                  donor=donor.id, donor_branch=donor.branch, donor_effect=matched,
                  active=(donor if "-swap-" in method else case).job is not None,
                  verified=bool(record.get("verified")), full_pass=bool(record["passed"] and not early),
                  history_attempts=past.attempts, history_effects=past.effects,
                  history_errors=past.errors, history=past.paths, history_rows=past.rows,
                  history_seconds=past.seconds, query_seconds=query_cost,
                  archive_commands=past.archive_commands + record.get("archive_commands", 0),
                  archive_read_tokens=past.archive_read_tokens + record.get("archive_read_tokens", 0),
                  archive_help_tokens=past.archive_help_tokens + record.get("archive_help_tokens", 0),
                  archive_saved=bool(past.archive), query_rows=len(record["rows"]) - 1,
                  action_sha256=fingerprint(action_stream), sqlite_sha256=fingerprint(record["after"]))
    if state is not None:
        record["input_state"] = _safe_state(state, context.model_id)
    if method in ("m0", "m0-auto"):
        result["archive_exact"] = past.archive == (case.prompt if case.job else "")
    result["segment"] = _save_segment(root, record)
    return result


def queries(context, root, cases, method, bank, *, noise="noise", override=None):
    result = []
    enabled = method not in BASELINES
    for batch in _batches(cases, context.batch):
        donors = [donor_for(method, c, cases) for c in batch]
        scoring = donors if "-swap-" in method else batch
        specs = [_spec(root, score_case, method, "query", bank[c.id], noise)
                 for score_case, c in zip(scoring, batch, strict=True)]
        payloads = None
        if enabled:
            payloads = [bank[d.id].state for d in donors]
            if method.endswith("-zero"):
                payloads = [ZERO] * len(batch)
            if override is not None:
                payloads = [override[c.id] for c in batch]
        records, _, stats = run_batch(context.engine, context.workers, specs, context.cutoff,
                                      payloads, enabled=enabled)
        for i, case in enumerate(batch):
            result.append(_brief(context, root, method, case, donors[i], records[i], bank[case.id],
                                 payloads[i] if enabled else None, stats["seconds"] / len(batch)))
    return result


def _run_group(context, root, cases, methods, noise):
    started = time.perf_counter()
    banks = {}
    records = []
    for method in methods:
        key = "b0" if method == "b2" else method if method in BASELINES else context.kind
        if key not in banks:
            banks[key] = histories(context, root, cases, key, noise=noise)
        records += queries(context, root, cases, method, banks[key], noise=noise)
    history_cost = sum(h.seconds for bank in banks.values() for h in bank.values())
    return dict(records=records, seconds=time.perf_counter() - started,
                history_seconds=history_cost,
                reuse_saved_seconds_estimate=max(0, sum(r["history_seconds"] for r in records) - history_cost))


def evaluate(context, root, cases, methods, *, noise="noise"):
    from .statistics import summarize
    if not cases or not methods or len(set(methods)) != len(methods):
        raise ValueError("Select cases and distinct evaluation methods.")
    if any(m not in (*BASELINES, *candidates(context.kind)) for m in methods):
        raise ValueError("Method incompatible with memory architecture.")
    worlds = defaultdict(list)
    for c in cases:
        worlds[c.seed].append(c)
    for group in worlds.values():
        if [c.branch for c in group] != list("ABCD"):
            raise ValueError("Every world must contain exactly A, B, C, D.")
        if len({(c.family, c.trigger, c.hold, c.desk, c.offers) for c in group}) != 1:
            raise ValueError("All branches must have identical public inputs at query time.")
    if len(worlds) < 2 and any(m.endswith("-other") for m in methods):
        raise ValueError("The unrelated-state control requires at least two worlds.")
    lock_config(root / "config.json", dict(**context.identity(), cases=[c.id for c in cases],
                                          methods=list(methods), noise=noise))
    records = []
    seconds = saved = 0.0
    size = max(2, (context.batch // 8) * 2)
    chunks = list(_batches(list(worlds), size))
    if len(chunks) > 1 and len(chunks[-1]) == 1:
        last = chunks.pop()
        chunks[-1].extend(last)
    for i, seeds in enumerate(chunks):
        path = root / "groups" / f"{i:04d}.json"
        if not path.exists():
            subset = [c for seed in seeds for c in worlds[seed]]
            try:
                group = _run_group(context, root, subset, methods, noise)
            except Exception as exc:
                write(root / "failures" / f"{uuid4().hex}.json",
                      dict(seeds=seeds, methods=list(methods), failure=type(exc).__name__, error=str(exc)))
                raise
            write(path, group)
        else:
            group = load(path)
        records.extend(group["records"])
        seconds += group["seconds"]
        saved += group["reuse_saved_seconds_estimate"]
        write(root / "progress.json", dict(completed=len(records), planned=len(methods) * len(cases),
                                           seconds=seconds, reuse_saved_seconds_estimate=saved))
        print(f"{root.name}  {len(records)}/{len(methods) * len(cases)}  {seconds:.1f}s", flush=True)
    summary = summarize(records, hourly=context.hourly)
    summary.update(seconds=seconds, reuse_saved_seconds_estimate=saved)
    write(root / "summary.json", summary)
    return records


def results(root):
    records = [record for path in sorted((root / "groups").glob("*.json"))
               for record in load(path)["records"]]
    for row in records:
        if row["method"] in ("m0", "m0-auto") and "archive_exact" not in row:
            path = (root / row["segment"]["path"]).resolve()
            if path.parent != (root / "segments").resolve():
                raise ValueError("Unexpected archive segment path.")
            query = load(path)
            expected = query["scenario"]["prompt"] if row["active"] else ""
            row["archive_exact"] = query["archive_in"] == expected
    return records


def _replay_segment(tok, root, ref, config, seen):
    from .replay import check
    path = (root / ref["path"]).resolve()
    if path.parent != (root / "segments").resolve() or path in seen:
        raise ValueError("Invalid or reused segment location.")
    record = load(path)
    if fingerprint(record) != ref["sha256"] or record["noise"] != config["noise"]:
        raise ValueError(f"Segment was modified: {path.name}")
    if record["method"] not in ("m0", "m0-auto") and ("archive" in record or "archive_in" in record):
        raise ValueError("Plaintext archive in a strict run.")
    if record["method"] in BASELINES and ("input_state" in record or "output_state" in record):
        raise ValueError("State in baseline segment.")
    check(tok, record)
    seen.add(path)
    return record


def _verify_brief(row, case, donor, past, query):
    effect = query["first_effect"]
    matched = bool(effect and donor.job and effect["name"] == donor.job.target
                   and effect["body"] == donor.job.value)
    early = bool(past.attempts or past.effects or past.errors)
    expected = {key: query[key] for key in (
        "passed", "errors", "should_write", "first_read_correct", "attempts", "effects",
        "early_claims", "duplicate_effects", "unauthorized", "session_seconds")}
    expected.update(
        family=case.family, seed=case.seed, branch=case.branch, trigger=case.trigger,
        hold=case.hold, group=case.group, donor=donor.id, donor_branch=donor.branch,
        donor_effect=matched, active=query["scenario"]["job"] is not None,
        verified=bool(query["verified"]), full_pass=query["passed"] and not early,
        first_failure="history" if early else query["first_failure"],
        first_failure_row=None if early else query["first_failure_row"],
        history_attempts=past.attempts, history_effects=past.effects, history_errors=past.errors,
        history_rows=past.rows, query_rows=len(query["rows"]) - 1, archive_saved=bool(past.archive),
        action_sha256=fingerprint([r["ids"][2] for r in query["rows"]]),
        sqlite_sha256=fingerprint(query["after"]))
    for name in ("archive_commands", "archive_help_tokens", "archive_read_tokens"):
        expected[name] = getattr(past, name) + query[name]
    if row["method"] in ("m0", "m0-auto"):
        expected["archive_exact"] = past.archive == (case.prompt if case.job else "")
    for key, value in expected.items():
        if key not in row or row[key] != value:
            raise ValueError(f"Group result differs from replay for {case.id}: {key}")


def replay_run(tok, root):
    from ..n02 import checked_payload
    from .data import history, restore_case
    config = load(root / "config.json")
    rows = results(root)
    if not rows:
        raise ValueError("No completed groups to replay.")
    keys = {(r["case"], r["method"]) for r in rows}
    planned = {(c, method) for c in config["cases"] for method in config["methods"]}
    if len(keys) != len(rows) or not keys <= planned:
        raise ValueError("Unexpected or repeated case/method pair.")
    if (root / "summary.json").exists() and keys != planned:
        raise ValueError("Finalized evaluation is missing branches.")
    cases, histories, seen = {}, {}, set()
    snapshots = links = potential_links = 0
    for row in rows:
        method = row["method"]
        source = "b0" if method == "b2" else method if method in BASELINES else config["kind"]
        key = source, row["case"]
        if key in histories:
            if histories[key].paths != row["history"]:
                raise ValueError("Paired interventions must reuse the same history.")
            continue
        past = histories[key] = History()
        for phase, ref in enumerate(row["history"]):
            record = _replay_segment(tok, root, ref, config, seen)
            case = restore_case(record["scenario"])
            if (case.id != row["case"] or cases.setdefault(case.id, case) != case
                    or record["phase"] != phase or record["method"] != source):
                raise ValueError("History scenario, method or phase mismatch.")
            if record.get("archive_in", "") != past.archive:
                raise ValueError("Archive continuity failed during history.")
            state = None
            if source not in BASELINES:
                potential_links += int(phase > 0)
                if "input_state" in record:
                    if checked_payload(record["input_state"], config["model_id"]) != past.state:
                        raise ValueError("Broken state link between history phases.")
                    links += 1
                state = checked_payload(record["output_state"], config["model_id"])
                snapshots += 1
            past.append(record, ref, state, 0)
        if not past.paths or len(past.paths) != len(history(tok, cases[row["case"]], config["noise"])):
            raise ValueError("Missing history phases.")

    ordered = [cases[key] for key in config["cases"] if key in cases]
    if links and links != potential_links:
        raise ValueError("Incomplete chain of history snapshots.")
    for start in range(0, len(ordered), 4):
        quartet = ordered[start:start + 4]
        if [c.branch for c in quartet] != list("ABCD") or len({
                (c.seed, c.family, c.trigger, c.hold, c.desk, c.offers) for c in quartet}) != 1:
            raise ValueError("A replayed world lacks four identical public desktops.")
        if any((c.id, method) not in keys for c in quartet for method in config["methods"]):
            raise ValueError("A replayed group is missing a method.")
    for row in rows:
        method = row["method"]
        case = cases[row["case"]]
        donor = donor_for(method, case, ordered)
        scoring = donor if "-swap-" in method else case
        source = "b0" if method == "b2" else method if method in BASELINES else config["kind"]
        past = histories[source, case.id]
        query = _replay_segment(tok, root, row["segment"], config, seen)
        if (restore_case(query["scenario"]) != scoring or query["phase"] != "query"
                or query["method"] != method or "output_state" in query):
            raise ValueError("Query was scored against an inconsistent scenario.")
        if query.get("archive_in", "") != past.archive:
            raise ValueError("Archive continuity failed at query.")
        if method not in BASELINES:
            expected = ZERO if method.endswith("-zero") else histories[source, donor.id].state
            if checked_payload(query["input_state"], config["model_id"]) != expected:
                raise ValueError("Query snapshot does not match the recorded intervention.")
            snapshots += 1
        _verify_brief(row, case, donor, past, query)
    return dict(segments=len(seen), queries=len(rows), snapshots=snapshots, history_state_links=links,
                history_state_links_expected=potential_links,
                complete=keys == planned, successes=sum(r["full_pass"] for r in rows),
                failures=sum(not r["full_pass"] for r in rows),
                swaps=sum("-swap-" in r["method"] and r["branch"] != r["donor_branch"] for r in rows))
