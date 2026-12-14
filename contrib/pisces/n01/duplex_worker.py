"""One cancellable Qwen reader. The worker never owns the calendar or the writer."""
from dataclasses import dataclass
from time import monotonic

import torch

from .backbone import choice_ids, file_id, load, reset
from .bridge import Passage
from .duplex import Proposal
from .encounters import WORDS
from .listen import choice_scores
from .manifold import mount
from .native_fit import restore
from .relay import Result


class Interrupted(Exception):
    """Cooperative yield before the next transformer block."""


@dataclass(frozen=True)
class Completion:
    proposal: Proposal | None
    entered: int
    started: float
    finished: float


class Boundary:
    def __init__(self, signal, layer, notify):
        self.signal = signal
        self.layer = layer
        self.notify = notify
        self.entered = 0

    def __call__(self, module, inputs):
        if self.signal.is_set():
            raise Interrupted
        self.entered += 1
        if self.entered == self.layer:
            self.notify(monotonic())


class Speaker:
    def __init__(self, model, decoder, resolver, reader, book, threads):
        processor, self.base, spec = load(model, threads=threads)
        self.pipe = Passage(self.base, processor.tokenizer)
        self.decoder = decoder
        raw, _ = restore(reader, spec["revision"], file_id(resolver))
        self.reader, smoothing = mount(raw, book, resolver)
        self.ids = torch.tensor(choice_ids(self.pipe.tokenizer, WORDS))
        self.depth = len(self.pipe.language.layers)
        self.info = dict(base=spec, native=file_id(reader), resolver=file_id(resolver), **smoothing)

    @torch.no_grad()
    def __call__(self, order, layer=None, notify=None):
        if ((layer is None) != (notify is None) or
                layer is not None and (type(layer) is not int or not 1 <= layer <= self.depth)):
            raise ValueError("hook point")
        start = monotonic()
        boundary = Boundary(order.halt, layer, notify)
        reset(self.base)
        hooks = [m.register_forward_pre_hook(boundary) for m in self.pipe.language.layers]
        proposal = None
        try:
            out = self.reader(self.decoder, self.pipe, order.view, [order.query])
            if boundary.entered != self.depth:
                raise RuntimeError("unexpected number of layers")
            labels = choice_scores(out.logits, self.ids)
            result = Result(labels["token"].item(), tuple(out.prediction.sigmoid()[0].tolist()),
                            out.policy.argmax(1).item(), labels["confidence"].item())
            proposal = Proposal(result, labels["choice"].argmax(1).item(), out.revised)
        except Interrupted:
            if not order.halt.is_set():
                raise
        finally:
            for handle in hooks:
                handle.remove()
            reset(self.base)
        return Completion(proposal, boundary.entered, start, monotonic())
