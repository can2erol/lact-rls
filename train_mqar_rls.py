import argparse
import json
import math
import time
import torch

from lact_llm.lact_model import LaCTSWIGLUConfig, LaCTForCausalLM


def make_mqar_batch(
    batch_size: int,
    seq_len: int,
    num_kv_pairs: int,
    vocab_size: int,
    device: torch.device,
    generator: torch.Generator = None,
):
    """
    Layout: [k_1, v_1, ..., k_K, v_K] + [distractor noise] + [k_pi(1), v_pi(1), ..., k_pi(K), v_pi(K)]
    """
    assert 4 * num_kv_pairs < seq_len, "seq_len too short"
    k_lo, k_hi = 1, max(2, vocab_size // 3)
    v_lo, v_hi = vocab_size // 3, max((vocab_size // 3) + 1, (2 * vocab_size) // 3)
    n_lo, n_hi = max((2 * vocab_size) // 3, v_lo + 1), vocab_size

    x = torch.randint(n_lo, n_hi, (batch_size, seq_len), device=device, generator=generator)
    labels = torch.full((batch_size, seq_len), -100, dtype=torch.long, device=device)

    for b in range(batch_size):
        keys = torch.randperm(k_hi - k_lo, device=device, generator=generator)[:num_kv_pairs] + k_lo
        vals = torch.randint(v_lo, v_hi, (num_kv_pairs,), device=device, generator=generator)

        x[b, 0 : 2 * num_kv_pairs : 2] = keys
        x[b, 1 : 2 * num_kv_pairs : 2] = vals

        perm = torch.randperm(num_kv_pairs, device=device, generator=generator)
        q_start = seq_len - 2 * num_kv_pairs
        x[b, q_start::2] = keys[perm]
        x[b, q_start + 1 :: 2] = vals[perm]
        labels[b, q_start + 1 :: 2] = vals[perm]

    return x, labels


@torch.no_grad()
@torch.compiler.set_stance("force_eager")
def eval_mqar(model, lengths, num_kv_pairs, vocab_size, n_batches=16, batch_size=8):
    model.eval()
    device = next(model.parameters()).device
    results = {}
    for seq_len in lengths:
        gen = torch.Generator(device=device).manual_seed(10000 + seq_len)
        correct, total = 0, 0
        for _ in range(n_batches):
            x, labels = make_mqar_batch(batch_size, seq_len, num_kv_pairs, vocab_size, device, generator=gen)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=x).logits
            preds = logits[:, :-1, :].argmax(dim=-1)
            tgt = labels[:, 1:]
            mask = tgt != -100
            correct += (preds[mask] == tgt[mask]).sum().item()
            total += mask.sum().item()
        results[str(seq_len)] = round(100.0 * correct / max(1, total), 2)
    model.train()
    return results


def train_one(mode, args):
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    cfg = LaCTSWIGLUConfig(
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_layers,
        num_attn_heads=args.num_attn_heads,
        num_lact_heads=args.num_lact_heads,
        inter_multi=1,
        window_size=args.window_size,
        lact_chunk_size=args.chunk_size,
        use_muon=True,
        use_momentum=True,
        ttt_nope=True,
        ttt_loss_type=mode,
        rls_cg_iters=args.cg_iters,
        rls_init_lambda=args.init_lambda,
        fp32_states=True,
        initializer_range=0.02,
    )
    model = LaCTForCausalLM(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))

    def lr_lambda(step):
        if step < args.warmup:
            return max(0.01, (step + 1) / args.warmup)
        prog = (step - args.warmup) / max(1, args.steps - args.warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    gen = torch.Generator(device=device).manual_seed(args.seed)

    t0 = time.time()
    t_steady = None
    timer_warmup = min(20, max(1, args.steps // 10))

    print(f"\n================ MQAR {mode} ({args.steps} steps, T={args.seq_len}, K={args.num_kv_pairs}, C={args.chunk_size}) ================")
    for step in range(1, args.steps + 1):
        x, labels = make_mqar_batch(args.batch_size, args.seq_len, args.num_kv_pairs, args.vocab_size, device, generator=gen)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=x, labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == timer_warmup:
            torch.cuda.synchronize()
            t_steady = time.time()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            elapsed = (time.time() - t0) / 60.0
            print(f"[{mode}] step {step:4d}/{args.steps} | lr {sched.get_last_lr()[0]:.1e} | loss {loss.item():.3f} | {elapsed:.1f}m")

    torch.cuda.synchronize()
    steady_sec = time.time() - t_steady
    steady_steps = args.steps - timer_warmup
    tok_per_sec = round((steady_steps * args.batch_size * args.seq_len) / steady_sec, 1)

    accs = eval_mqar(model, args.eval_lengths, args.num_kv_pairs, args.vocab_size)
    elapsed = round((time.time() - t0) / 60.0, 2)
    print(f"  -> {mode} MQAR Acc (%): {accs} | {tok_per_sec} tok/s | total: {elapsed}m")
    return {"acc": accs, "tok_per_sec": tok_per_sec, "elapsed_min": elapsed}


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--modes",
        nargs="+",
        default=[
            "dot_product",
            "dot_product_leaky",
            "bayesian_leaky_rls_diag",
            "rls_frozen_basis_diag",
            "rls_frozen_basis_full",
            "rls_residual_w0w2_diag",
            "rls_residual_w0w2_full",
        ],
    )
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--warmup", type=int, default=150)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seq_len", type=int, default=256)
    p.add_argument("--num_kv_pairs", type=int, default=6)
    p.add_argument("--eval_lengths", nargs="+", type=int, default=[256, 512, 1024, 2048, 4096])
    p.add_argument("--vocab_size", type=int, default=32)
    p.add_argument("--chunk_size", type=int, default=64)
    p.add_argument("--window_size", type=int, default=16)
    p.add_argument("--hidden_size", type=int, default=256)
    p.add_argument("--num_layers", type=int, default=4)
    p.add_argument("--num_attn_heads", type=int, default=4)
    p.add_argument("--num_lact_heads", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--cg_iters", type=int, default=5)
    p.add_argument("--init_lambda", type=float, default=0.001)
    p.add_argument("--log_every", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_json", type=str, default="mqar_basis_shootout_seed42.json")
    args = p.parse_args()

    summary = {}
    for mode in args.modes:
        summary[mode] = train_one(mode, args)

    print("\n=== MQAR BASIS SHOOTOUT ===")
    print(json.dumps(summary, indent=2))
    with open(args.out_json, "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
