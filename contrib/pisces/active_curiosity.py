"""Spend a bounded number of reads on individually advancing pixel sources."""

import math
import secrets

from visual_curiosity import VisualCuriosity


class ActiveCuriosity:
    def __init__(self, sources, budget, tile=12):
        if type(budget) is not int or budget < 0:
            raise ValueError("expected nonnegative read budget")
        self.models = {k: VisualCuriosity(tile) for k in sources}
        self.offers = {}
        self.pending = None
        self.remaining = budget

    def preview(self, source, frame):
        if self.pending is not None:
            raise ValueError("resolve outstanding read first")
        offer, _ = self.models[source].observe(frame, cost=0)
        self.offers[source] = offer

    def request(self, cost):
        if not math.isfinite(cost) or cost < 0:
            raise ValueError("invalid read cost")
        if self.pending is not None or not self.remaining:
            return None
        possible = [(key, offer) for key, offer in self.offers.items()
                    if offer and offer["value"] > cost]
        if not possible:
            return None
        source, offer = max(possible, key=lambda item: item[1]["value"])
        self.remaining -= 1
        self.pending = dict(source=source, token=secrets.token_hex(12), **offer)
        return dict(self.pending, bounds=offer["bounds"].copy())

    def receive(self, request, frame):
        if self.pending is None or request != self.pending:
            raise ValueError("stale or unrelated read")
        source = self.pending["source"]
        self.pending = None
        self.offers[source] = None
        model = self.models[source]
        if frame is None or frame.shape != model.shape:
            self.models[source] = VisualCuriosity(model.tile)
            return None
        offer, checked = model.observe(frame, cost=0)
        self.offers[source] = offer
        return checked
