"""Check isolation and numerical consistency on the actual loaded weights."""

import torch

from ... import pisces_3stream_p0 as p0


def precision(engine):
    cuda = engine.device.type == 'cuda'
    matmul_tf32 = cuda and torch.backends.cuda.matmul.allow_tf32
    cudnn_tf32 = cuda and torch.backends.cudnn.allow_tf32
    return dict(device=str(engine.device), dtype=str(engine.model.dtype),
                attention=engine.model.config._attn_implementation,
                deterministic=torch.are_deterministic_algorithms_enabled(),
                cudnn_deterministic=torch.backends.cudnn.deterministic,
                cudnn_benchmark=torch.backends.cudnn.benchmark,
                matmul_tf32=matmul_tf32, cudnn_tf32=cudnn_tf32,
                strict_fp32=engine.model.dtype == torch.float32 and not (matmul_tf32 or cudnn_tf32),
                layer=engine.layer_number, layers=len(engine.core.layers), memory=engine.kind,
                state_bytes=engine.state.element_size() * engine.state.shape[-1])


def _full_prefix(engine, grid):
    """Recompute each prefix with no KV and only states from shorter prefixes."""
    states = [engine.memory.init(len(grid))]
    outputs = []
    for end in range(1, grid.size(1) + 1):
        prior = torch.stack(states, dim=1)

        def inject(module, args, output):
            return engine.memory.read(output, prior)[0]

        hook = engine.layer.register_forward_hook(inject)
        try:
            inputs = p0.grid_inputs(engine.model, engine.channel, grid[:, :end])
            hidden = engine.core(**inputs, use_cache=False).last_hidden_state[:, -3:]
        finally:
            hook.remove()
        outputs.append(engine.head(hidden[:, 1:]))
        valid = torch.ones(len(grid), device=grid.device, dtype=torch.bool)
        states.append(engine.memory.update(states[-1], hidden, grid[:, end - 1], valid,
                                           engine.tok.eos_token_id))
    return torch.stack(outputs, dim=1)


def _cached(engine, grid, enabled=True):
    engine.reset(len(grid), enabled=enabled)
    return torch.stack([engine.logits(row) for row in grid.unbind(1)], dim=1)


def _difference(a, b):
    mismatch = a.argmax(-1) != b.argmax(-1)
    maximum = max(float((x.float() - y.float()).abs().max()) for x, y in zip(a.unbind(1), b.unbind(1)))
    return dict(max_logit_difference=maximum, greedy_mismatches=int(mismatch.sum()),
                greedy_thought_mismatches=int(mismatch[:, :, 0].sum()),
                greedy_action_mismatches=int(mismatch[:, :, 1].sum()))


@torch.inference_mode()
def audit(engine, prefixes=20):
    if prefixes < 2:
        raise ValueError('At least two prefixes are needed to check cross-sample isolation.')
    vocab = engine.model.config.vocab_size
    base = torch.randint(0, vocab, (prefixes, 6, 3), generator=torch.Generator().manual_seed(17))
    base = base.to(engine.device)
    future = base.clone()
    future[:, 4:] = (future[:, 4:] + 1) % vocab
    tolerance = 0.001 if engine.model.dtype == torch.float32 else 0.25
    original = p0.row_forward(engine.model, engine.channel, base, all_logits=True)
    variant = p0.row_forward(engine.model, engine.channel, future, all_logits=True)
    checks = dict(future_exact=torch.equal(original[:, :12], variant[:, :12]))
    del variant
    bypass = _cached(engine, base, enabled=False)
    previous = None
    for index in range(base.shape[1]):
        expected, previous = p0.cached_row_forward(engine.model, engine.channel, base[:, index],
                                                   index, previous, engine.cache_kw)
        if not torch.equal(expected, bypass[:, index]):
            break
    else:
        checks['bypass_exact'] = True
    checks.setdefault('bypass_exact', False)
    base_delta = _difference(bypass, original.reshape(prefixes, 6, 3, -1)[:, :, 1:])
    del bypass, previous
    incremental = _cached(engine, base)
    checks.update(same_path_replay_exact=torch.equal(incremental, _cached(engine, base)),
                  cached_future_exact=torch.equal(incremental[:, :4], _cached(engine, future)[:, :4]),
                  same_row_exact=True, cached_same_row_exact=True, next_row_affected=False)
    for source in range(3):
        peer = base.clone()
        peer[:, 3, source] = (peer[:, 3, source] + 1) % vocab
        other = [channel for channel in range(3) if channel != source]
        variant = p0.row_forward(engine.model, engine.channel, peer, all_logits=True)
        indices = [9 + channel for channel in other]
        checks['same_row_exact'] &= torch.equal(original[:, indices], variant[:, indices])
        del variant
        cached = _cached(engine, peer)
        other_outputs = [channel - 1 for channel in other if channel]
        checks['cached_same_row_exact'] &= torch.equal(incremental[:, 3, other_outputs],
                                                       cached[:, 3, other_outputs])
        checks['next_row_affected'] |= not torch.equal(incremental[:, 4], cached[:, 4])
        del cached
    del original
    independent = base.clone()
    independent[0] = (independent[0] + 1) % vocab
    checks['independent_batch_exact'] = torch.equal(incremental[1:], _cached(engine, independent)[1:])
    memory_delta = _difference(incremental, _full_prefix(engine, base))
    engine.reset(1)
    return dict(prefixes=prefixes, predictions=prefixes * 6 * 2, tolerance=tolerance,
                passed=all(checks.values()) and all(delta['max_logit_difference'] <= tolerance
                                                    and delta['greedy_mismatches'] == 0
                                                    for delta in (base_delta, memory_delta)),
                baseline=base_delta, **memory_delta, **checks, **precision(engine))
