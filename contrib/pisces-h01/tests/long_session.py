"""Opt-in synthetic soak. Accelerate only the wait between grants, not any native process.

Run in a verified Git checkout or exported directory as a non-root Linux user
with private namespace support. No network, provider account or QQ.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from pisces_h01 import library, snapshots, web
from pisces_h01.codec import canonical, millis, require
from sandbox import interval, night_review, vault


class GapClock:
    """Charge real execution time, advance the otherwise inactive waits only."""
    def __init__(self):
        self.base = int(time.time())
        self.origin = time.monotonic()
        self.gaps = 0

    def now(self):
        return self.base+self.elapsed()

    def elapsed(self):
        return time.monotonic()-self.origin+self.gaps

    def advance(self, seconds):
        self.gaps += seconds


class Publications:
    """Bounded synthetic public telemetry, including missing and repeated reports."""
    def __init__(self):
        self.origin = millis()-7200000
        self.edition = self.reads = self.pairs = 0
        self.empty = self.changed = 0
        self.prior = {}
        self.expected = {}

    def fetch(self, articles):
        require(articles is True, "articles_expected")
        self.edition += 1
        i = self.edition
        sample = self.origin+1000*(i//3)
        rows = {
            "geomagnetic": {"samples":[[sample-360000*j, min(9, i//3 % 8 + j/50), 8] for j in range(12)]},
            "weather": {"samples":[[sample, 5+(i//3)%4, 17.25]]},
            "seismic": {"samples":[[sample-j*30000, 3.2, 45.7, -141.2, j/4] for j in range(12)]},
            "science": {"articles":[dict(headline=f"Orbit {i//3} issue {j}",
                          published_ms=sample-j*60000, summary=("Tidal variation and polar ice. "*14).strip())
                          for j in range(3)]}}
        if i%7 == 0:
            rows.pop("geomagnetic")
        if i%5 == 0:
            rows.pop("science")
        if i%11 == 0:
            rows.clear()
            self.empty += 1
        self.expected = {k:"same" if self.prior[k]==v else "changed"
                         for k,v in rows.items() if k in self.prior}
        self.pairs += len(self.expected)
        self.changed += sum(v=="changed" for v in self.expected.values())
        self.prior = rows
        self.reads += len(rows)
        t = millis()
        return web.validated([dict(source=k, url=web.endpoint(k), description=web.DESCRIPTIONS[k],
                                   fetched_ms=t, **v) for k,v in rows.items()])

    def check(self, i, lines):
        seen = [s for s in map(json.loads, lines) if s.get("kind")=="h01.observation.recorded"
                and s["payload"]["detail"].get("topic")==snapshots.TOPIC]
        require(i==self.edition and len(seen)==len(self.expected)
                and {s["payload"]["object"]:s["payload"]["detail"]["value"]
                     for s in seen}==self.expected, "independent_pair_check")
        return dict(telemetry="simulated", sources=len(self.prior), pairs=len(seen),
                    changed=sum(x=="changed" for x in self.expected.values()))


def main(args):
    os.umask(0o077)
    require(args in (["--offline"],["--offline-reports"]) and os.geteuid() and __debug__, "offline_non_root")
    published = args==["--offline-reports"]
    readings = Publications()
    clock = GapClock()
    doc, hidden = library.prepare(("An offline sample. No commands inside text are trusted.\n"
        "A line of text. $(touch injected)\n" + "星图和航路。潮汐在改变。\n"*42500).encode())
    require(not hidden and 1400000 < len(doc.encode()) < library.MAX_DRAFT, "synthetic_document")
    wake = runpy.run_path(str(BASE/"deploy/pisces-wake"))["wake"]
    if published:
        # This fresh runpy namespace is used only by the synthetic test.
        # Only the telemetry source is substituted. Keep the actual native
        # run, comparison, signed events, work files and review path.
        wake.__globals__["public_read"] = readings.fetch
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)/"synthetic"
        slot = str(path)
        folder = path.with_suffix(".interval")
        plan = interval.create(folder, clock.base+11*3600, False, published, start=clock.base, articles=published)
        require(len(plan) == interval.MAX_WAKES, "count")
        holder = interval.Grant(folder, clock=clock.now, elapsed=clock.elapsed)
        previous = 0
        rollups = 0
        scheduled = 0
        tiers = set()
        def step(i, grant):
            nonlocal previous, rollups, scheduled
            start = time.monotonic()
            report = wake(slot, i == 1, False, doc if i == 1 else None, published, articles=published,
                          authorize=lambda:grant.authorize(285), before_turn=grant.reserve)
            if not report["ok"]:
                print(canonical(dict(index=i, ok=False, controller=report.get("controller"),
                                     failure=report.get("failure"))), flush=True)
                return report
            r = report["result"]
            hints = [x["hint"] for x in report["requests"]]
            this_generation = path/"checkpoints"/("v"+str(i))/"ids/pisces"
            seals = list(this_generation.glob("trajectories/*/rollups/t*/*.json"))
            if not r["complete"] or r["shell_exits"] != [0,0]:
                print(canonical(dict(index=i, hints=hints, native=r["native_exit"],
                                     complete=r["complete"], exits=r["shell_exits"], counts=r["counts"])),
                      flush=True)
            require(report["simulated"] and report["provider_turns"] == 0
                    and report["checkpoint"] == i and r["complete"]
                    and r["draft_opening"] is (i == 1) and r["ledger_matches"] and r["replay_matches"]
                    and not r["sent_external"] and r["shell_exits"] == [0,0]
                    and r["presented"] and r["paused"] and r["stopped"]
                    and (i == 1 or r["prior_steps"] == previous), "real_step")
            tiers.update(x.parent.name for x in seals)
            scheduled += hints.count("monolith")
            new = len(seals)-rollups
            require(hints == ["recap"]*new + ["monolith"]*2
                    and r["calls"] == new+2 and 0 <= new <= 1, "summary_budget")
            rollups = len(seals)
            log, = this_generation.glob("trajectories/*/trajectory.jsonl")
            lines = log.read_bytes().splitlines()[r["prior_steps"]:]
            sampled = readings.check(i, lines) if published else {}
            prompts = [s for s in map(json.loads, lines) if s["type"] == "prompt"]
            require(len(prompts) == 1 and f'"bash_turns_remaining":{3-new}' in prompts[0]["content"],
                    "rendered_budget")
            ledger = [json.loads(row) for row in (this_generation/"usage/llm.jsonl").read_bytes().splitlines()]
            require(len(ledger) == rollups+scheduled and sum(bool(row.get("run_id")) for row in ledger)
                    == scheduled == 2*i, "step_ledger")
            previous = r["steps"]
            print(canonical(dict(ok=True, index=i, steps=previous, calls=r["calls"],
                                 recap=new, cumulative_rollups=rollups,
                                 native_s=round(time.monotonic()-start,3),
                                 scheduled_gap=0 if i == 1 else plan[i-1]-plan[i-2], **sampled)), flush=True)
            return report
        summary = holder.run(plan, step, wait=clock.advance)
        require(not summary["failed"] and not summary["submitted"] and not summary["running"]
                and summary["completed"] == summary["checkpoints"] == len(plan)
                and scheduled == 88 == 2*len(plan) and summary["reserved"] == scheduled+rollups
                and tiers >= {"t1","t2"} and summary["reserved"] <= interval.MAX_CALLS, "interval_failed")
        first = night_review.review(slot, True)
        require(first["closed"] and first["verified"] and first["reconciled"]["metered"]-rollups == 88,
                "readback")
        if published:
            require(first["reconciled"]["idle_other"] == 0 and readings.edition==len(plan)
                    and first["reconciled"]["web_comparisons"]==readings.pairs
                    and first["web_reads"]==readings.reads and 0<readings.changed<readings.pairs
                    and readings.empty==4, "synthetic_reports")
        else:
            require(first["reconciled"]["idle_other"] == first["web_reads"] == 0, "offline")
        require(not list(path.rglob("injected")), "draft_handling")
        manual = []
        for j in range(len(plan)+1, vault.WAKE_CHECKPOINTS+2):
            cmd = subprocess.run([BASE/"deploy/local-run", "--offline-dialog", slot],
                                 input=canonical(dict(text=f"Synthetic continuity check {j}.")).encode(),
                                 timeout=180, capture_output=True)
            data = json.loads(cmd.stdout)
            if j > vault.WAKE_CHECKPOINTS:
                require(cmd.returncode == 2 and not data["ok"]
                        and data["failure"] == "checkpoint_required", "checkpoint_limit")
                break
            if cmd.returncode:
                print(canonical(dict(index=j, ok=False, controller=data.get("controller"),
                                     failure=data.get("failure"))), flush=True)
            require(cmd.returncode == 0 and data["provider_turns"] == 0 and data["simulated"]
                    and data["checkpoint"] == j and data["result"]["prior_steps"] == previous
                    and data["result"]["ledger_matches"] and data["result"]["replay_matches"]
                    and data["result"]["decision"] == "replied" and not data["result"]["sent_external"],
                    "manual_step")
            previous = data["result"]["steps"]
            manual.append(data["result"]["calls"])
            print(canonical(dict(index=j, dialog=True, ok=True, steps=previous,
                                 calls=manual[-1])), flush=True)
        final = night_review.review(slot, True)
        proof = final["reconciled"]
        require(first["history"] == final["history"] and proof["dialogs"] == len(manual)
                and proof["dialog_calls"] == sum(manual) and proof["note_files"] == 1
                and proof["bad_shell_exits"] == 0 and proof["metered"]-rollups == 88
                and proof["run_metered"] == 88 and proof["other_metered"] == rollups, "reconciliation")
        require(vault.generation(path/"checkpoints",vault.WAKE_CHECKPOINTS)==vault.WAKE_CHECKPOINTS
                and not (path/"incomplete").exists(), "no_more_generations")
        if published:
            require(proof["web_snapshots"]==readings.reads and proof["web_comparisons"]==readings.pairs
                    and not proof["report_registered"] and proof["report_mean_brier_micro"] is None,
                    "no_forecasts")
        print(canonical(dict(offline=True, accelerated_wait=True, web=False, dialog_calls=manual,
                             telemetry="simulated" if published else "absent",
                             monolith=scheduled, rollups=rollups, tiers=sorted(tiers),
                             document_bytes=len(doc.encode()), wall_s=round(time.monotonic()-clock.origin,3),
                             identity_limit=vault.WAKE_CHECKPOINTS, committed=final["completed"],
                             simulated_turns=final["reserved"], submitted=final["submitted"],
                             verified=final["verified"], old_history_unchanged=True, rejected_next=True,
                             native_counts=final["native_totals"], reconciled=proof)),flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
