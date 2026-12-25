"""Re-run a fixed local A–E integration group and retain its raw outcome."""

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import monotonic


@dataclass(frozen=True)
class Group:
    tests: tuple[str, ...]
    evidence: dict[str, str] = field(default_factory=dict)
    settings: dict[str, str] = field(default_factory=dict)
    care: bool = False
    desktop: bool = False


GROUPS = {
    "a-core": Group(("experiments.cd.native_ae_a.SourceRace", "experiments.cd.native_ae_a_sources.SourceAttribution"),
                    {"PISCES_AE_A_EVIDENCE": "a-race", "PISCES_AE_A_SOURCES_EVIDENCE": "a-scope"}),
    "a-board": Group(("experiments.cd.native_ae_board_note_lineage.BoardNoteLineage",),
                     {"PISCES_AE_A_BOARD_NOTE": "a-board"}, {"PISCES_AE_A_BOARD_NOTE_EXPECT_FIXED": "1"}),
    "a-recall": Group(("experiments.cd.native_ae_recalled_note_lineage.RecalledNoteLineage",),
                      {"PISCES_AE_A_RECALLED_NOTE": "a-recall"}, {"PISCES_AE_A_RECALLED_NOTE_EXPECT_FIXED": "1"}),
    "b": Group(("native_ae_b_inquiry.NativeInquiry", "native_ae_b_receipt_recovery.ReceiptRecovery",
                "native_ae_b_receipt_target.ReceiptTarget"),
               {"PISCES_AE_B_INQUIRY_EVIDENCE": "b-inquiry", "PISCES_AE_B_RECOVERY_EVIDENCE": "b-receipts",
                "PISCES_AE_B_RECEIPT_TARGET": "b-target"}, care=True),
    "c": Group(("experiments.cd.native_ae_c.GoalProgress", "experiments.cd.native_ae_c_inbox_revisions.InboxRevisionWake",
                "test_h02_prediction_bridge.PredictionBridge.test_current_native_covered_outcomes_not_unknown",
                "test_h02_prediction_bridge.PredictionBridge.test_late_coverage_revision_removes_previously_known_sample",
                "test_h02_prediction_bridge.PredictionSnapshot.test_sampling_uses_committed_snapshot_while_writer_is_reserved",
                "test_inbox_sample_replay.SampleReplay"),
               {"PISCES_AE_C_EVIDENCE": "c-counter", "PISCES_AE_C_REVISIONS_EVIDENCE": "c-revisions"}),
    "d": Group(("experiments.cd.native_ae_d_twohop.TwoHopDispatch",), {"PISCES_AE_D_TWOHOP_EVIDENCE": "d-twohop"}),
    "e-workflows": Group(("experiments.cd.native_ae_e_desktop_tasks.DesktopTasks",),
                         {"PISCES_AE_E_TASKS_EVIDENCE": "e-workflows"}, desktop=True),
    "e-drift": Group(("experiments.cd.native_ae_e_browser_target_drift.BrowserTargetDrift",),
                     {"PISCES_AE_E_BROWSER_DRIFT": "e-drift"}, desktop=True),
}


def run(args):
    probe_dir = Path(__file__).resolve().parent
    main_root = probe_dir.parents[1]
    group = GROUPS[args.group]
    cwd = args.care_root.resolve() if group.care else main_root
    out = args.output.resolve() / args.group
    out.mkdir(parents=True, exist_ok=False)
    pythonpath = [str(cwd), str(cwd / "tests")]
    env = dict(os.environ, SHELLM_ENV="local", TMPDIR="/tmp")
    if group.care:
        pythonpath.append(str(probe_dir))
    if group.desktop:
        pythonpath.append(str(args.desktop_deps.resolve()))
        env["PISCES_DESKTOP_CHROMIUM"] = str(args.chromium.resolve(strict=True))
    env["PYTHONPATH"] = os.pathsep.join(pythonpath)
    env.update(group.settings)
    env.update({key: str(out / (name + ".jsonl")) for key, name in group.evidence.items()})
    command = [sys.executable, "-B", "tests/reap.py", sys.executable, "-B", "-m", "unittest", "-v", *group.tests]
    with (out / "unittest.log").open("wb") as log:
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        started = monotonic()
        result = subprocess.run(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
        elapsed = monotonic() - started
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
    receipt = dict(group=args.group, checkout=str(cwd), tests=group.tests, evidence=list(group.evidence.values()),
                   exit_code=result.returncode, wall_seconds=round(elapsed, 3),
                   user_cpu_seconds=round(after.ru_utime - before.ru_utime, 3),
                   system_cpu_seconds=round(after.ru_stime - before.ru_stime, 3))
    (out / "run.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--care-root", type=Path, default=Path("/workspace/Pisces-CD-Care/contrib/pisces-h01"))
    parser.add_argument("--desktop-deps", type=Path, default=Path("/workspace/scratch/pisces-cd-desktop-deps"))
    parser.add_argument("--chromium", type=Path, default=Path("/usr/bin/chromium"))
    raise SystemExit(run(parser.parse_args()))


if __name__ == "__main__":
    main()
