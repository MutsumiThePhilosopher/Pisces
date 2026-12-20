"""Read and distinguish the two live-pair preconditions without egress."""
import unittest
from unittest.mock import patch

from experiments.image_dual_preflight import EXPECTED, boundary, report


class ImageDualPreflight(unittest.TestCase):
    def test_current_gateway_rejects_real_adapters_and_mirrors_before_state(self):
        self.assertEqual(boundary(), EXPECTED)

    def test_compatible_host_does_not_make_live_image_adapter_authorized(self):
        with patch("experiments.image_dual_preflight.isolation_preflight",
                    return_value=dict(namespaces=True, kernel_children=True, live_ready=True)):
            out = report()
        self.assertEqual(out["blockers"], ["image_live_pair_scope_not_implemented"])
        self.assertFalse(out["live_trial_ready"])
        self.assertEqual(out["model_calls"], 0)

    def test_blocked_host_reports_both_checks_without_imaginary_progress(self):
        with patch("experiments.image_dual_preflight.isolation_preflight",
                    return_value=dict(namespaces=False, kernel_children=False, live_ready=False)):
            out = report()
        self.assertEqual(out["blockers"], ["native_namespaces_unavailable",
            "native_descendant_tracking_unavailable", "image_live_pair_scope_not_implemented"])

    def test_changed_guard_fails_closed_even_on_a_compatible_host(self):
        with patch("experiments.image_dual_preflight.boundary", return_value={}), \
             patch("experiments.image_dual_preflight.isolation_preflight",
                   return_value=dict(namespaces=True, kernel_children=True, live_ready=True)):
            out = report()
        self.assertFalse(out["guard_matches_expected"])
        self.assertEqual(out["blockers"], ["unexpected_authority_result"])
        self.assertFalse(out["live_trial_ready"])
