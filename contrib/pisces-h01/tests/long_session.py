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
from pisces_h01 import library
from pisces_h01.codec import canonical, require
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


def main(args):
    os.umask(0o077)
    require(args == ["--offline"] and os.geteuid() and __debug__, "offline_non_root")
    clock = GapClock()
    doc, hidden = library.prepare(("An offline sample. No commands inside text are trusted.\n"
        "A line of text. $(touch injected)\n" + "星图和航路。潮汐在改变。\n"*42500).encode())
    require(not hidden and 1400000 < len(doc.encode()) < library.MAX_DRAFT, "synthetic_document")
    wake = runpy.run_path(str(BASE/"deploy/pisces-wake"))["wake"]
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)/"synthetic"
        slot = str(path)
        folder = path.with_suffix(".interval")
        plan = interval.create(folder, clock.base+11*3600, False, False, start=clock.base)
        require(len(plan) == interval.MAX_WAKES, "count")
        holder = interval.Grant(folder, clock=clock.now, elapsed=clock.elapsed)
        previous = 0
        def step(i, grant):
            nonlocal previous
            start = time.monotonic()
            report = wake(slot, i == 1, False, doc if i == 1 else None, False,
                          authorize=lambda:grant.authorize(285), before_turn=grant.reserve)
            if not report["ok"]:
                print(canonical(dict(index=i, ok=False, controller=report.get("controller"),
                                     failure=report.get("failure"))), flush=True)
                return report
            r = report["result"]
            require(report["simulated"] and report["provider_turns"] == 0
                    and report["checkpoint"] == i and r["complete"]
                    and r["draft_opening"] is (i == 1) and r["ledger_matches"] and r["replay_matches"]
                    and not r["sent_external"] and r["shell_exits"] == [0,0]
                    and r["presented"] and r["paused"] and r["stopped"]
                    and (i == 1 or r["prior_steps"] == previous), "real_step")
            previous = r["steps"]
            print(canonical(dict(ok=True, index=i, steps=previous, calls=r["calls"],
                                 native_s=round(time.monotonic()-start,3),
                                 scheduled_gap=0 if i == 1 else plan[i-1]-plan[i-2])), flush=True)
            return report
        summary = holder.run(plan, step, wait=clock.advance)
        require(not summary["failed"] and not summary["submitted"] and not summary["running"]
                and summary["completed"] == summary["checkpoints"] == len(plan)
                and summary["reserved"] == 2*len(plan), "interval_failed")
        first = night_review.review(slot, True)
        require(first["closed"] and first["verified"] and first["reconciled"]["metered"] == 88,
                "readback")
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
                and proof["bad_shell_exits"] == 0 and proof["metered"] == 88, "reconciliation")
        require(vault.generation(path/"checkpoints",vault.WAKE_CHECKPOINTS)==vault.WAKE_CHECKPOINTS
                and not (path/"incomplete").exists(), "no_more_generations")
        print(canonical(dict(offline=True, accelerated_wait=True, web=False, dialog_calls=manual,
                             document_bytes=len(doc.encode()), wall_s=round(time.monotonic()-clock.origin,3),
                             identity_limit=vault.WAKE_CHECKPOINTS, committed=final["completed"],
                             simulated_turns=final["reserved"], submitted=final["submitted"],
                             verified=final["verified"], old_history_unchanged=True, rejected_next=True,
                             native_counts=final["native_totals"], reconciled=proof)),flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
