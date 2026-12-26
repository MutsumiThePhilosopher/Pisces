"""The owner view only projects records from the explicitly selected run."""
import importlib.util
import json
from pathlib import Path
from unittest import TestCase, mock


path = Path(__file__).resolve().parents[1] / "monitor" / "autonomy_panel.py"
spec = importlib.util.spec_from_file_location("monitor_autonomy_test", path)
panel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(panel)
GRANT = "3c2418be-f643-467e-a3b7-eadd183f246f"
CONTRACT = {"grant": GRANT, "lease_until_ms": 25_000}


def signed(kind, details=None, at=5_000):
    return {"grant": GRANT, "kind": kind, "at_ms": at, "details": details or {}}


class AutonomyPanelTests(TestCase):
    def test_only_inputs_with_a_presentation_count(self):
        view = panel.summarize(CONTRACT, [
            signed("runtime.opened"),
            signed("inbox.ingested", {"entries": [
                {"input": "sample", "source_type": "desktop", "content": "raw viewport"},
                {"input": "private", "source_type": "paired", "content": "raw message"},
            ]}),
            signed("input.presented", {"inputs": ["sample", "unknown", "sample"],
                                       "units": [{"request": "call", "body": "prompt text"}]}),
            signed("compute.terminal", {"units": [{"request": "call", "reply": "reply text"}]}),
        ], 8_000)
        self.assertEqual(view["input"]["sources"], {"desktop": 1, "paired": 0, "other": 0, "unknown": 1})
        self.assertFalse(view["input"]["pending"])
        self.assertEqual(view["delivered"], 1)
        self.assertNotIn("raw", json.dumps(view))
        self.assertNotIn("prompt text", json.dumps(view))
        self.assertNotIn("reply text", json.dumps(view))

    def test_care_is_distinct_from_tool_effects_and_self_regulation(self):
        view = panel.summarize(CONTRACT, [
            signed("runtime.opened"),
            signed("focus.acquired"),
            signed("action.dispatching", {"actions": [{"action": "a"}]}),
            signed("action.terminal", {"actions": [{"action": "a", "state": "finished",
                                                     "capability": "staged_local"}]}),
            signed("workspace.selected", {"elected": {"c": {"kind": "common_care_concern", "target": "person"},
                                                      "s": {"kind": "common_self_regulation"}}}),
        ], 8_000)
        self.assertEqual(view["phase"], "activity")
        self.assertEqual(view["care_concern_selections"], 1)
        self.assertEqual(view["finished"], 1)
        self.assertNotIn("person", json.dumps(view))

    def test_mismatched_grant_fails_closed_and_partial_line_is_ignored(self):
        trace = signed("runtime.opened")
        with mock.patch.object(panel, "read_mounted", side_effect=[
            json.dumps(CONTRACT).encode(), json.dumps(trace).encode()+b"\n{unfinished",
        ]):
            self.assertEqual(panel.mounted_snapshot()["last_at"], 5_000)
        with mock.patch.object(panel, "read_mounted", side_effect=[
            json.dumps(CONTRACT).encode(), json.dumps(dict(trace, grant="wrong")).encode()+b"\n",
        ]):
            self.assertEqual(panel.mounted_snapshot(), {"phase": "unavailable"})
        with mock.patch.object(panel, "read_mounted", side_effect=FileNotFoundError):
            self.assertIsNone(panel.mounted_snapshot())
