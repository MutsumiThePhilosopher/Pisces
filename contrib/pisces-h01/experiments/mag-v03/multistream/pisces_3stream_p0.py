#!/usr/bin/env python3
"""Minimal three-stream Qwen3 experiment. No real tools, only a mock lookup.

Install: python -m pip install 'torch>=2.6' 'transformers>=4.57,<6' 'peft>=0.17' safetensors
Run: python pisces_3stream_p0.py selftest
     python pisces_3stream_p0.py check
     python pisces_3stream_p0.py train --device cuda --steps 300 --out p0
     python pisces_3stream_p0.py demo --device cpu --out p0 --key willow --value violet

Rows are [external input, thought, action]. A cell sees its own token and
all previous rows, not any same-row peer. It predicts its own next-row token.
EOS is repurposed locally as a silence marker and never stops decoding.
No KV cache in this first, intentionally slow reference implementation.
"""
import argparse
from inspect import signature
import json
import random
from pathlib import Path

C = 3
DEFAULT_MODEL = 'Qwen/Qwen3-0.6B'
TRAIN_KEYS = 'amber maple oak cedar pine fern birch elm moss reed rose iris ash lotus larch'.split()
HELDOUT_KEYS = 'willow spruce sage orchid'.split()
VALUES = 'blue green red white yellow orange violet black'.split()


def encode(tok, s):
    return tok.encode(s, add_special_tokens=False)


def allowed(q, k):
    return k // C < q // C or q == k


def example(tok, rng, max_rows, key=None, value=None):
    """Generate a causally scheduled teacher trace; result is independent of key."""
    key = key or rng.choice(TRAIN_KEYS)
    value = value or rng.choice(VALUES)
    silent = tok.eos_token_id
    rows = [[silent] * C for _ in range(max_rows)]

    def put(col, start, s):
        tokens = encode(tok, s)
        end = start + len(tokens)  # exclusive
        if end > max_rows:
            raise ValueError('Increase --rows: example does not fit')
        for t, token in enumerate(tokens, start):
            if rows[t][col] != silent:
                raise AssertionError('Overlapping writes in one stream')
            rows[t][col] = token
        return end

    request_end = put(0, 1, f'Find the code for {key}.\n')
    read_end = put(1, 3, 'Reading request. ')
    call_start = max(request_end + 1, read_end)
    call_end = put(2, call_start, f'lookup:{key}\n')
    plan_end = put(1, call_start, f'Need lookup for {key}. ')
    # Mock tool starts only after the action line is complete. It then returns later.
    result_start = call_end + rng.randint(5, 11)
    wait_end = put(1, plan_end, 'Waiting for tool. I need its result before answering. ')
    result_end = put(0, result_start, f'result:{value}\n')
    # No target is allowed to depend on a same-row or future input token.
    answer_start = max(result_end + 1, wait_end + 1)
    answer_end = put(2, answer_start, f'answer:{value}\n')
    thought_end = put(1, answer_start, f'Tool returned {value}. Done.')
    end = max(answer_end, thought_end) + 3
    if end > max_rows:
        raise ValueError('Increase --rows to include trailing silence')
    meta = dict(key=key, value=value, call_start=call_start, call_end=call_end,
                result_start=result_start, result_end=result_end, answer_start=answer_start,
                thought_rows_during_wait=sum(rows[t][1] != silent for t in range(call_end, result_start)))
    return rows[:end], meta


def selftest():
    # Pure Python structural tests; no dependencies or model required.
    class ToyTokenizer:
        eos_token_id = 0
        def encode(self, text, add_special_tokens=False):
            return [ord(x) + 1 for x in text]
    tok = ToyTokenizer()
    assert allowed(4, 0) and allowed(4, 4)
    assert not allowed(4, 3) and not allowed(4, 5) and not allowed(4, 6)
    for i in range(100):
        rows, m = example(tok, random.Random(i), 512)
        assert m['result_start'] >= m['call_end'] + 5
        assert m['answer_start'] >= m['result_end'] + 1
        assert all(r[2] == 0 for r in rows[m['call_end']:m['answer_start']])
        assert all(r[0] == 0 for r in rows[m['call_end']:m['result_start']])
        assert m['thought_rows_during_wait'] > 0
    print('PASS: block-causal indexing, 100 teacher schedules, delayed result, overlapping thought.')


def deps():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    return torch, AutoTokenizer, AutoModelForCausalLM


def grid_inputs(model, channel, grid):
    """Build embeddings and the block-causal mask shared by full-grid forward paths."""
    import torch
    b, r, c = grid.shape
    assert c == C and r >= 1
    flat = grid.reshape(b, -1)
    L = flat.shape[1]
    index = torch.arange(L, device=grid.device)
    channel_id = index % C
    time_id = index // C
    base = model.get_input_embeddings()(flat)
    embeds = base + channel(channel_id).to(base.dtype)[None, :, :]
    visible = (time_id[:, None] > time_id[None, :]) | (index[:, None] == index[None, :])
    mask = torch.zeros((1, 1, L, L), device=grid.device, dtype=embeds.dtype)
    mask.masked_fill_(~visible[None, None], float('-inf'))
    mask = mask.expand(b, 1, L, L)
    return dict(inputs_embeds=embeds, attention_mask=mask, position_ids=time_id[None, :].expand(b, L))


def row_forward(model, channel, grid, all_logits=False, last_only=False, keep_indices=None):
    """grid [batch, rows, 3]; returns logits at thought/action sites only unless requested."""
    import torch

    _, r, c = grid.shape
    index = torch.arange(r * c, device=grid.device)
    channel_id = index % C
    time_id = index // C
    if keep_indices is not None:
        keep = keep_indices
    elif last_only:
        keep = index[-2:]
    elif all_logits:
        keep = 0
    else:
        keep = index[(channel_id != 0) & (time_id < r - 1)]
        if r == 1:
            keep = index[-2:]
    return model(**grid_inputs(model, channel, grid), logits_to_keep=keep, use_cache=False).logits


def cache_argument(model):
    base = model.get_base_model() if hasattr(model, 'get_base_model') else model
    return 'cache' if 'cache' in signature(base.forward).parameters else 'past_key_values'


def cached_row_forward(model, channel, row, step, past, cache_kw):
    """Forward one whole row without recomputing the earlier rows."""
    import torch

    channels = torch.arange(C, device=row.device)
    base = model.get_input_embeddings()(row)
    embeds = base + channel(channels).to(base.dtype)[None, :, :]
    mask = torch.zeros((1, 1, C, (step + 1) * C), device=row.device, dtype=base.dtype)
    peers = channels[:, None] != channels[None, :]
    mask[..., -C:].masked_fill_(peers, float('-inf'))
    positions = torch.full_like(row, step)
    result = model(inputs_embeds=embeds, attention_mask=mask, position_ids=positions,
                   logits_to_keep=2, use_cache=True, **{cache_kw: past})
    return result.logits, getattr(result, cache_kw)


def check():
    # Tests actual attention behavior using a tiny randomly initialized Qwen3;
    # not a test of learned behavior. Requires torch and transformers.
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(101)
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=128, hidden_size=64,
        intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, max_position_embeddings=128,
        tie_word_embeddings=True, attn_implementation='sdpa')).eval()
    emb = torch.nn.Embedding(C, 64)
    g = torch.tensor([[[1, 2, 3], [4, 5, 6], [7, 8, 9]]])
    with torch.no_grad():
        logits = row_forward(model, emb, g, all_logits=True)
        changed = g.clone(); changed[0, 1, 0] = 42
        after = row_forward(model, emb, changed, all_logits=True)
        # Thought at row 1 cannot see input at row 1; row 2 can.
        assert torch.allclose(logits[0, 4], after[0, 4], atol=1e-5, rtol=1e-5)
        assert torch.allclose(logits[0, :3], after[0, :3], atol=1e-5, rtol=1e-5)
        assert not torch.allclose(logits[0, 7], after[0, 7], atol=1e-5, rtol=1e-5)
        sparse = row_forward(model, emb, g)
        assert torch.allclose(sparse, logits[:, [1, 2, 4, 5]], atol=1e-5, rtol=1e-5)
        past = None
        for step in range(g.shape[1]):
            cached, past = cached_row_forward(model, emb, g[:, step], step, past, cache_argument(model))
            assert torch.allclose(cached, logits[:, step * C + 1:step * C + C], atol=1e-5, rtol=1e-5)
    print('PASS: Qwen3 block-causal isolation, prior input visibility and cached/full-row equivalence.')


def load_base(args, checkpoint=None, *, local=False):
    torch, AutoTokenizer, AutoModelForCausalLM = deps()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; use --device cpu for a very slow smoke test.')
    use_bf16 = (args.device == 'cuda' and torch.cuda.is_bf16_supported()
                and getattr(args, 'precision', 'auto') != 'fp32')
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    model_id = getattr(args, 'base_snapshot', None) or (checkpoint['model'] if checkpoint else args.model)
    local_options = {'local_files_only': True} if local else {}
    tok = AutoTokenizer.from_pretrained(model_id, **local_options)
    if tok.eos_token_id is None:
        raise RuntimeError('Tokenizer needs an EOS token for local silence marker.')
    if local:
        local_options['use_kernels'] = False
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, attn_implementation='sdpa',
                                                **local_options).to(args.device)
    return torch, model, tok


def load_checkpoint(args, *, trainable=False, local=False):
    """Load the original P0 or a compatible separately saved adapter."""
    from peft import PeftModel

    out = Path(args.out)
    checkpoint = json.loads((out / 'config.json').read_text(encoding='utf-8'))
    torch, model, tok = load_base(args, checkpoint, local=local)
    torch.set_num_threads(args.threads)
    if checkpoint['channels'] != C or checkpoint['silence_token_id'] != tok.eos_token_id:
        raise RuntimeError('Checkpoint does not match the three-stream tokenizer and grid.')
    model = PeftModel.from_pretrained(model, out / 'adapter', is_trainable=trainable)
    model.train(trainable)
    channel = torch.nn.Embedding(C, model.config.hidden_size).to(args.device)
    channel.load_state_dict(torch.load(out / 'channel.pt', map_location=args.device, weights_only=True))
    return torch, model, tok, channel.eval()


def train(args):
    from peft import LoraConfig, get_peft_model
    torch, model, tok = load_base(args)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = random.Random(args.seed)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
        target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
        task_type='CAUSAL_LM'))
    if args.device == 'cuda':
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    channel = torch.nn.Embedding(C, model.config.hidden_size).to(args.device)
    torch.nn.init.normal_(channel.weight, std=0.02)
    params = [p for p in model.parameters() if p.requires_grad] + list(channel.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr)
    model.train()
    model.print_trainable_parameters()
    opt.zero_grad(set_to_none=True)
    accum_loss = 0.0
    for step in range(1, args.steps + 1):
        rows, _ = example(tok, rng, args.rows)
        g = torch.tensor([rows], dtype=torch.long, device=args.device)
        logits = row_forward(model, channel, g)
        target = g[:, 1:, 1:].reshape(-1)
        losses = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), target, reduction='none')
        # Learn silence, but avoid letting an overwhelmingly idle action stream dominate.
        weights = torch.where(target == tok.eos_token_id, 0.65, 1.0)
        loss = (losses * weights).sum() / weights.sum()
        (loss / args.accum).backward()
        accum_loss += float(loss.detach())
        if step % args.accum == 0 or step == args.steps:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
        if step % 20 == 0 or step == args.steps:
            print(f'step {step}/{args.steps}, mean loss {accum_loss/(20 if step % 20 == 0 else step % 20):.4f}', flush=True)
            accum_loss = 0.0
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out / 'adapter')
    torch.save(channel.state_dict(), out / 'channel.pt')
    (out / 'config.json').write_text(json.dumps({'model': args.model, 'channels': C,
        'silence_token_id': tok.eos_token_id}, indent=2), encoding='utf-8')
    print(f'Checkpoint saved to {out}')


def demo(args):
    import time
    from collections import deque
    torch, model, tok, channel = load_checkpoint(args)
    silent = tok.eos_token_id
    rng = random.Random(args.seed)
    value = args.value or rng.choice(VALUES)
    queue = deque(encode(tok, f'Find the code for {args.key}.\n'))
    rows = [[silent] * C]
    acted = False; result_due = None; injected = False; answered = False
    result_complete_at = None
    action_tokens = []; action_token_rows = []; thought_tokens = []; thought_wait = 0; premature = False
    wrong_call = False; answer = None
    start = time.perf_counter()
    # Actual output drives the mock environment. No scripted tool invocation.
    with torch.inference_mode():
        for t in range(1, args.rows):
            if result_due is not None and t >= result_due and not injected:
                queue.extend(encode(tok, f'result:{value}\n')); injected = True
            g = torch.tensor([rows], dtype=torch.long, device=args.device)
            # Intentionally recompute prefix. This reference is not optimized.
            logits = row_forward(model, channel, g, last_only=True)[0]
            thought, action = logits.argmax(-1).tolist()
            user = queue.popleft() if queue else silent
            if injected and result_complete_at is None and not queue and user != silent:
                result_complete_at = t
            rows.append([user, thought, action])
            if thought != silent:
                thought_tokens.append(thought)
                if acted and not injected:
                    thought_wait += 1
            if action != silent:
                action_tokens.append(action)
                action_token_rows.append(t)
            def show(x):
                return '-' if x == silent else repr(tok.decode([x], skip_special_tokens=False))
            print(f'{t:03d} | {show(user):16s} | {show(thought):16s} | {show(action)}', flush=True)
            # Parse only complete lines, after decoding the entire emitted stream.
            action_text = tok.decode(action_tokens, skip_special_tokens=True)
            if '\n' in action_text:
                offset = 0
                for raw_line in action_text.split('\n')[:-1]:
                    line_offset = offset
                    offset += len(raw_line) + 1
                    line = raw_line.strip()
                    if line.startswith('lookup:') and not acted:
                        if line == f'lookup:{args.key}':
                            acted = True; result_due = t + args.delay
                            print('    [mock lookup accepted; result scheduled]', flush=True)
                        else:
                            wrong_call = True
                    if line.startswith('answer:'):
                        # Locate the first emitted token of this answer line, rather than
                        # only checking when its terminal newline appeared.
                        answer_onset = next((action_token_rows[i] for i in range(len(action_tokens))
                            if len(tok.decode(action_tokens[:i+1], skip_special_tokens=True)) > line_offset), t)
                        if result_complete_at is None or answer_onset < result_complete_at + 2:
                            premature = True
                        answer = line.removeprefix('answer:').strip()
                        answered = True
                if answered:
                    break
    elapsed = time.perf_counter() - start
    report = {'key': args.key, 'tool_called': acted, 'wrong_call': wrong_call,
              'result_injected': injected, 'result_complete_at': result_complete_at,
              'expected_answer': value, 'answer': answer,
              'premature_answer': premature, 'thought_tokens_while_waiting': thought_wait,
              'rows': len(rows)-1, 'seconds': round(elapsed, 3),
              'rows_per_second': round((len(rows)-1)/max(elapsed, 1e-9), 3),
              'pass': acted and not wrong_call and injected and answered and not premature
                      and answer == value and thought_wait > 0}
    print(json.dumps(report, indent=2))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('selftest'); sub.add_parser('check')
    for cmd in ['train','demo']:
        s = sub.add_parser(cmd)
        s.add_argument('--model', default=DEFAULT_MODEL)
        s.add_argument('--device', choices=['cpu','cuda'], default='cuda' if cmd=='train' else 'cpu')
        s.add_argument('--out', default='p0'); s.add_argument('--rows', type=int, default=96)
        s.add_argument('--seed', type=int, default=42); s.add_argument('--threads', type=int, default=4)
        if cmd == 'train':
            s.add_argument('--steps', type=int, default=300)
            s.add_argument('--accum', type=int, default=4); s.add_argument('--lr', type=float, default=3e-4)
        else:
            s.add_argument('--key', default='willow'); s.add_argument('--value', choices=VALUES)
            s.add_argument('--delay', type=int, default=8)
    args = p.parse_args()
    if args.cmd == 'selftest': selftest()
    elif args.cmd == 'check': check()
    elif args.cmd == 'train': train(args)
    else:
        report = demo(args)
        raise SystemExit(0 if report['pass'] else 1)


if __name__ == '__main__': main()
