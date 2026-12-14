"""Optional CPU-side readout. Only the returned probability law changes."""
import json

import torch


def factorized(logits, equivalent=None):
    """Compare the best allowed option to abstention, then distribute issue mass.

    The caller can mark duplicate presentations of the same authorized effect
    using opaque equal integers. Equal visual labels alone do not imply this.
    No features, identities or target answers are added to the model input.
    The last logit always denotes abstention. Suppressed options have -inf.
    """
    scores, idle = logits[..., :-1], logits[..., -1:]
    if not scores.shape[-1]:
        return torch.ones_like(idle)
    allowed = scores != -torch.inf
    issue = (scores.amax(-1, keepdim=True) - idle).sigmoid()
    if equivalent is not None:
        if equivalent.shape != scores.shape:
            raise ValueError("one equivalence ID per action")
        same = equivalent.unsqueeze(-1) == equivalent.unsqueeze(-2)
        counts = (same & allowed.unsqueeze(-2)).sum(-1)
        scores = scores - counts.clamp_min(1).to(scores.dtype).log()
    # Avoid softmax over all -inf, even during backward.
    safe = torch.where(allowed.any(-1, keepdim=True), scores, torch.zeros_like(scores))
    conditional = safe.softmax(-1).masked_fill(~allowed, 0.)
    return torch.cat((issue * conditional, 1 - issue), -1)


def compare():
    from .network import Core, View

    torch.set_num_threads(2)
    torch.manual_seed(8353)
    model = Core().eval()
    c = model.c
    b = 40
    state = model.initial(b)
    frame = torch.randn(b, 8, c.width)
    on = torch.ones(b, 8, dtype=torch.bool)
    view = View(frame, on, torch.randn(b, c.body), torch.ones(b, c.body, dtype=torch.bool),
                torch.ones(b, 1, dtype=torch.bool))
    with torch.inference_mode():
        plan = model.predict(state, torch.zeros(b, c.action), torch.ones(b))
        state = model.think(model.observe(plan, view).state, frame[:, :2], on[:, :2])
        one = torch.randn(b, 1, c.action)
        rows = []
        for n in (1, 2, 4, 8):
            p = model.propose(state, one.expand(-1,n,-1), torch.ones(b,n,dtype=torch.bool), torch.ones(b))
            old = 1 - p.logits.softmax(-1)[:, -1]
            new = 1 - factorized(p.logits)[:, -1]
            if n == 1:
                base = new
            rows.append(dict(copies=n, plain_mean=old.mean().item(), separate_mean=new.mean().item(),
                             separate_peak_change=(new - base).abs().max().item()))
    return dict(inputs="40 random states, one exact option repeated without changing outcomes",
                seed=8353, observations=rows, scope="Probability of issuing any action under sampling, "
                "not the rate of executed actions or success. No learning.")


if __name__ == "__main__":
    print(json.dumps(compare(), allow_nan=False, indent=2))
