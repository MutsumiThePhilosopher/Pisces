"""Test that retired provider evidence cannot carry authority across the publication fence."""
import asyncio

from . import provider_notice_lifecycle_trials as lifecycle
from .replay import ResearchFixture


class ProviderNoticePublicationFence(ResearchFixture):
    def test_authorized(self):
        self.run_case("authorized")

    def test_scoped_stop(self):
        self.run_case("scoped_stop")

    def test_operator_pause(self):
        self.run_case("operator_pause")

    def run_case(self, case):
        asyncio.run(asyncio.wait_for(
            lifecycle.ProviderNoticeLifecycle.trial(self, "scoped_retired_after_present", fence_case=case),
            timeout=65,
        ))
