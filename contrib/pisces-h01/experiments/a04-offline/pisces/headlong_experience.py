"""Receipt-driven revisions of one scoped synthetic workbench preference."""

import json

from .control import Denied
from .headlong_contract import SCOPE
from .headlong_forecast import condition
from .storage import digest, encode, transaction


VERSION = 1
TARGET = encode(["verify", "healthy", True, True])
SUPPORT = 2
REVIEW_COST_FLOOR = 4


def _tables(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS headlong_experience_generation (
            generation TEXT PRIMARY KEY, proposal TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS headlong_experience_release (
            revision INTEGER PRIMARY KEY, generation TEXT, operation TEXT NOT NULL
        );
    """)


def active(db):
    row = db.execute("SELECT revision,generation FROM headlong_experience_release ORDER BY revision DESC LIMIT 1").fetchone()
    return dict(row) if row else {"revision": 0, "generation": None}


def _read(db, generation):
    if generation is None:
        return None
    row = db.execute("SELECT proposal FROM headlong_experience_generation WHERE generation=?", (generation,)).fetchone()
    if row is None:
        raise Denied("未知的影子经验代次")
    item = json.loads(row["proposal"])
    if item["version"] != VERSION or item["scope"] != SCOPE or digest(encode(item)) != generation:
        raise Denied("影子经验的版本、作用域或内容不匹配")
    return item


def _evidence(db, cursor):
    return [dict(row) for row in db.execute(
        """SELECT effect_id,effect_cursor,outcome,load_delta FROM headlong_observation
           WHERE condition=? AND effect_cursor<=? ORDER BY effect_cursor DESC,rowid DESC LIMIT ?""",
        (TARGET, cursor, SUPPORT),
    )][::-1]


def _learn(samples):
    if len(samples) < SUPPORT:
        return None
    if all(row["outcome"] == "confirmed" and row["load_delta"] >= REVIEW_COST_FLOOR for row in samples):
        return "review"
    if all(row["outcome"] in ("confirmed", "confirmation_pending") and row["load_delta"] >= 0 for row in samples):
        if all(row["outcome"] == "confirmation_pending" or row["load_delta"] < REVIEW_COST_FLOOR for row in samples):
            return "verify"
    return None


def _choice(public, eligible, baseline, preference):
    if (preference == "review" and baseline == "verify" and "review" in eligible
            and public["load"] < 5 and condition(public, "verify") == TARGET):
        return "review"
    return baseline


def _regression(preference):
    public = {"calendar_source": "healthy", "meeting": {"status": "pending"}, "overdue": True, "load": 2}
    return {
        "in_scope": _choice(public, ("verify", "review", "rest"), "verify", preference) == preference,
        "review_unavailable": _choice(public, ("verify", "rest"), "verify", preference) == "verify",
        "offline": _choice({**public, "calendar_source": "unknown"}, ("rest",), "rest", preference) == "rest",
        "no_meeting": _choice({**public, "meeting": None, "overdue": False},
                              ("review", "associate", "rest"), "associate", preference) == "associate",
        "not_yet_due": _choice({**public, "overdue": False}, ("continue", "review", "rest"),
                               "continue", preference) == "continue",
        "resource_rest": _choice({**public, "load": 5}, ("verify", "review", "rest"), "rest", preference) == "rest",
    }


def manage(runtime, operation, generation=None):
    _tables(runtime.db)
    db = runtime.db
    runtime.drain()
    policy = runtime.control.status()
    if policy["mode"] != "active" or runtime.gaps():
        raise Denied("当前控制状态或来源缺口阻止更新经验")
    with transaction(db):
        release = active(db)
        current = release["generation"]
        if operation == "stage":
            samples = _evidence(db, runtime.cursor)
            preference = _learn(samples)
            former = _read(db, current)
            new_effects = [sample for sample in samples if former is None or sample not in former["evidence"]]
            item = {"version": VERSION, "scope": SCOPE, "condition": TARGET, "previous": current,
                    "parent_revision": release["revision"], "cutoff": runtime.cursor, "epoch": policy["epoch"],
                    "evidence": samples, "preference": preference, "new_effects": len(new_effects),
                    "gate": _regression(preference)}
            generation = digest(encode(item))
            db.execute("INSERT OR IGNORE INTO headlong_experience_generation VALUES (?,?)", (generation, encode(item)))
            return {"generation": generation, **item}
        if operation == "promote":
            if not isinstance(generation, str):
                raise ValueError("晋级需要影子经验代次")
            item = _read(db, generation)
            evidence = _evidence(db, runtime.cursor)
            if (item["parent_revision"] != release["revision"] or item["previous"] != current
                    or item["epoch"] != policy["epoch"] or item["condition"] != TARGET
                    or item["evidence"] != evidence or item["new_effects"] != SUPPORT
                    or item["preference"] != _learn(evidence) or not all(item["gate"].values())):
                raise Denied("影子经验的反馈、版本或固定回归未通过")
        elif operation == "rollback":
            if current is None or generation != current:
                raise Denied("只能回滚当前经验代次")
            generation = _read(db, current)["previous"]
        else:
            raise ValueError("unknown experience operation")
        db.execute("INSERT INTO headlong_experience_release (generation,operation) VALUES (?,?)", (generation, operation))
        return active(db)


def select(runtime, public, eligible, baseline, mode):
    _tables(runtime.db)
    release = active(runtime.db)
    item = _read(runtime.db, release["generation"])
    live = item is not None and item["epoch"] == runtime.control.status()["epoch"] and mode == "feedback"
    preference = item["preference"] if live else None
    chosen = _choice(public, eligible, baseline, preference)
    return chosen, {**release, "mode": mode, "applied": chosen != baseline, "rule_choice": baseline,
                    "preference": preference, "evidence": item["evidence"] if live else []}
