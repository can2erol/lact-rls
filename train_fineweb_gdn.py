import argparse
import json
import math
import os
import time
import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from fla.models.gated_deltanet import GatedDeltaNetConfig, GatedDeltaNetForCausalLM

torch.set_float32_matmul_precision("high")


def build_val_tokens(tokenizer, val_tokens_target=2_000_000):
    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    )
    eos = tokenizer.eos_token_id
    buf = []
    docs_used = 0
    for row in ds:
        ids = tokenizer.encode(row["text"], add_special_tokens=False)
        buf.extend(ids)
        buf.append(eos)
        docs_used += 1
        if len(buf) >= val_tokens_target:
            break
    print(f"[data] Cached {len(buf):,} val tokens from {docs_used} docs.")
    return torch.tensor(buf[:val_tokens_target], dtype=torch.long), docs_used


def train_batch_stream(tokenizer, skip_docs, batch_size, seq_len):
    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    ).skip(skip_docs)
    eos = tokenizer.eos_token_id
    tokens_per_batch = batch_size * seq_len
    buf = []
    for row in ds:
        buf.extend(tokenizer.encode(row["text"], add_special_tokens=False))
        buf.append(eos)
        while len(buf) >= tokens_per_batch:
            chunk = buf[:tokens_per_batch]
            buf = buf[tokens_per_batch:]
            yield torch.tensor(chunk, dtype=torch.long).view(batch_size, seq_len)


@torch.no_grad()
def eval_ppls(model, val_ids, lengths=(2048, 4096, 8192, 16384), n_batches=8):
    model.eval()
    results = {}
    for seq_len in lengths:
        losses = []
        max_start = len(val_ids) - seq_len - 1
        step = max(1, max_start // n_batches)
        for i in range(n_batches):
            s = min(i * step, max_start)
            x = val_ids[s : s + seq_len].unsqueeze(0).cuda()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=x, labels=x)
            losses.append(out.loss.float().item())
        results[str(seq_len)] = round(math.exp(sum(losses) / len(losses)), 2)
    model.train()
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", type=str, default="gated_deltanet_swa")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--seq_len", type=int, default=2048)
    p.add_argument("--window_size", type=int, default=256)
    p.add_argument("--hidden_size", type=int, default=768)
    p.add_argument("--intermediate_size", type=int, default=1280)
    p.add_argument("--num_layers", type=int, default=12)
    p.add_argument("--num_heads", type=int, default=6)
    p.add_argument("--head_dim", type=int, default=128)
    p.add_argument("--num_attn_heads", type=int, default=12)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--eval_lengths", nargs="+", type=int, default=[2048, 4096, 8192, 16384])
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_ckpt_dir", type=str, default="ckpts_fineweb_125m")
    p.add_argument("--out_json", type=str, default="fineweb_166m_rls_seed42.json")
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.model_max_length = int(1e9)
    val_ids, skip_docs = build_val_tokens(tokenizer)

    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()

    cfg = GatedDeltaNetConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_layers,
        num_heads=args.num_heads,
        head_dim=args.head_dim,
        expand_v=2.0,
        use_gate=True,
        use_short_conv=True,
        conv_size=4,
        intermediate_size=args.intermediate_size,
        attn={
            "layers": [3, 7, 11],
            "num_heads": args.num_attn_heads,
            "window_size": args.window_size,
        },
        max_position_embeddings=args.seq_len,
        tie_word_embeddings=False,
        initializer_range=0.02,
        use_cache=False,
    )
    model = GatedDeltaNetForCausalLM(cfg).cuda()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95)
    )

    def lr_lambda(step):
        if step < args.warmup:
            return max(0.01, (step + 1) / args.warmup)
        prog = (step - args.warmup) / max(1, args.steps - args.warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    stream = train_batch_stream(tokenizer, skip_docs, args.batch_size, args.seq_len)

    t0 = time.time()
    t_steady = None
    eval_sec = 0.0
    timer_warmup = min(15, max(1, args.steps // 10))
    toks_per_step = args.batch_size * args.grad_accum * args.seq_len
    val_curve = {}

    print(
        f"\n================ {args.name} ({n_params:.2f}M | {args.steps} steps | "
        f"T={args.seq_len} W={args.window_size} | {toks_per_step:,} tok/step) ================"
    )

    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for _ in range(args.grad_accum):
            batch = next(stream).cuda(non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=batch, labels=batch).loss / args.grad_accum
            loss.backward()
            loss_accum += loss.item()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == timer_warmup:
            torch.cuda.synchronize()
            t_steady = time.time()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            elapsed = (time.time() - t0) / 60.0
            print(
                f"[{args.name}] step {step:4d}/{args.steps} | lr {sched.get_last_lr()[0]:.1e} | "
                f"loss {loss_accum:.3f} | {elapsed:.1f}m"
            )

        if args.eval_every > 0 and step % args.eval_every == 0 and step < args.steps:
            torch.cuda.synchronize()
            t_ev = time.time()
            mid_ppl = eval_ppls(model, val_ids, lengths=(args.seq_len,), n_batches=8)
            torch.cuda.synchronize()
            if t_steady is not None:
                eval_sec += time.time() - t_ev
            val_curve[str(step)] = mid_ppl[str(args.seq_len)]
            print(f"  [val @ step {step}] T={args.seq_len} PPL: {mid_ppl[str(args.seq_len)]}")

    torch.cuda.synchronize()
    steady_sec = max(1e-6, time.time() - t_steady - eval_sec)
    steady_steps = max(1, args.steps - timer_warmup)
    tok_per_sec = round((steady_steps * toks_per_step) / steady_sec, 1)
    steady_min = round((steady_sec / steady_steps) * args.steps / 60.0, 2)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

    ppls = eval_ppls(model, val_ids, lengths=tuple(args.eval_lengths), n_batches=8)
    val_curve[str(args.steps)] = ppls[str(args.seq_len)]
    elapsed = round((time.time() - t0) / 60.0, 2)

    print(
        f"  -> {args.name} PPLs: {ppls} | steady: {steady_min}m ({tok_per_sec} tok/s) | "
        f"VRAM: {peak_vram_gb} GB | total: {elapsed}m"
    )

    if args.save_ckpt_dir:
        os.makedirs(args.save_ckpt_dir, exist_ok=True)
        torch.save(
            model.state_dict(),
            os.path.join(args.save_ckpt_dir, f"{args.name}_seed{args.seed}.pt"),
        )

    summary = {}
    if os.path.exists(args.out_json):
        with open(args.out_json) as f:
            summary = json.load(f)

    summary[args.name] = {
        "params_m": round(n_params, 2),
        "ppls": ppls,
        "val_curve": val_curve,
        "elapsed_min": elapsed,
        "steady_min": steady_min,
        "tok_per_sec": tok_per_sec,
        "peak_vram_gb": peak_vram_gb,
        "intermediate_size": args.intermediate_size,
    }
    with open(args.out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Updated {args.out_json}")


if __name__ == "__main__":
    main()