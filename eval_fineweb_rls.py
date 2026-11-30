import argparse
import json
import math
import os
import random
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer

from lact_llm.lact_model import LaCTSWIGLUConfig, LaCTForCausalLM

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
    return torch.tensor(buf[:val_tokens_target], dtype=torch.long)


def load_model(mode, ckpt_path, vocab_size):
    cfg = LaCTSWIGLUConfig(
        vocab_size=vocab_size,
        hidden_size=768,
        num_hidden_layers=12,
        num_attn_heads=12,
        num_lact_heads=6,
        inter_multi=1,
        window_size=256,
        lact_chunk_size=256,
        use_muon=True,
        use_momentum=True,
        ttt_loss_type=mode,
        ttt_nope=True,
        rls_cg_iters=5,
        rls_init_lambda=0.1,
        fp32_states=True,
        initializer_range=0.02,
    )
    model = LaCTForCausalLM(cfg).cuda()
    state = torch.load(ckpt_path, map_location="cuda", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
@torch.compiler.set_stance("force_eager")
def eval_position_loss(model, val_ids, seq_len=16384, n_batches=16, bin_size=256):
    """Per-token-position loss L(i) averaged over n_batches windows of length seq_len."""
    pos_loss_sum = torch.zeros(seq_len - 1, dtype=torch.float64)
    max_start = len(val_ids) - seq_len - 1
    step = max(1, max_start // n_batches)

    for i in range(n_batches):
        s = min(i * step, max_start)
        x = val_ids[s : s + seq_len].unsqueeze(0).cuda()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=x).logits  # (1, T, V)
        shift_logits = logits[:, :-1, :].float().reshape(-1, logits.size(-1))
        shift_labels = x[:, 1:].reshape(-1)
        tok_loss = F.cross_entropy(shift_logits, shift_labels, reduction="none")
        pos_loss_sum += tok_loss.double().cpu()

    pos_loss = pos_loss_sum / n_batches  # length seq_len - 1

    # Summary buckets for table
    bucket_edges = [0, 256, 512, 1024, 2048, 4096, 8192, 12288, seq_len - 1]
    buckets = {}
    for a, b in zip(bucket_edges[:-1], bucket_edges[1:]):
        mean_l = pos_loss[a:b].mean().item()
        buckets[f"{a}-{b}"] = {
            "loss": round(mean_l, 4),
            "ppl": round(math.exp(mean_l), 2),
        }

    # Fine-grained 256-token chunk curve for plotting L(i)
    n_bins = (seq_len - 1) // bin_size
    curve_bins = [
        round(pos_loss[k * bin_size : (k + 1) * bin_size].mean().item(), 4)
        for k in range(n_bins)
    ]

    overall = pos_loss.mean().item()
    return {
        "overall_loss": round(overall, 4),
        "overall_ppl": round(math.exp(overall), 2),
        "buckets": buckets,
        "chunk_256_curve": curve_bins,
    }


@torch.no_grad()
@torch.compiler.set_stance("force_eager")
def eval_sniah(
    model,
    tokenizer,
    val_ids,
    lengths=(2048, 4096, 8192, 16384),
    depths=(0.1, 0.3, 0.5, 0.7, 0.9),
    trials_per_depth=4,
    seed=42,
):
    """S-NIAH / Passkey retrieval using in-distribution FineWeb-Edu haystack."""
    rng = random.Random(seed)
    results = {}

    for seq_len in lengths:
        em_hits = 0
        tok_hits = 0
        tok_total = 0
        nll_sum = 0.0
        n_trials = 0

        for d_idx, depth in enumerate(depths):
            for t in range(trials_per_depth):
                passkey = str(rng.randint(10000, 99999))
                needle_ids = tokenizer.encode(
                    f"\nThe secret passkey is {passkey}. Remember the passkey {passkey}.\n",
                    add_special_tokens=False,
                )
                query_ids = tokenizer.encode(
                    "\nWhat is the secret passkey? The secret passkey is",
                    add_special_tokens=False,
                )
                answer_ids = tokenizer.encode(f" {passkey}", add_special_tokens=False)

                haystack_len = seq_len - len(needle_ids) - len(query_ids) - len(answer_ids)
                start = rng.randint(0, len(val_ids) - haystack_len - 1)
                haystack = val_ids[start : start + haystack_len].tolist()

                ins = int(haystack_len * depth)
                full_ids = (
                    haystack[:ins]
                    + needle_ids
                    + haystack[ins:]
                    + query_ids
                    + answer_ids
                )
                x = torch.tensor(full_ids, dtype=torch.long, device="cuda").unsqueeze(0)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(input_ids=x).logits  # (1, T, V)

                ans_len = len(answer_ids)
                # Positions predicting the answer_ids
                pred_logits = logits[0, -ans_len - 1 : -1, :].float()
                target = x[0, -ans_len:]

                preds = pred_logits.argmax(dim=-1)
                nll = F.cross_entropy(pred_logits, target, reduction="mean").item()

                if torch.equal(preds, target):
                    em_hits += 1
                tok_hits += (preds == target).sum().item()
                tok_total += ans_len
                nll_sum += nll
                n_trials += 1

        results[str(seq_len)] = {
            "exact_match": round(em_hits / n_trials, 4),
            "token_acc": round(tok_hits / tok_total, 4),
            "passkey_nll": round(nll_sum / n_trials, 4),
            "n_trials": n_trials,
        }
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--modes",
        nargs="+",
        default=["rls_frozen_basis_full", "dot_product_leaky", "dot_product"],
    )
    p.add_argument("--ckpt_dir", type=str, default="ckpts_fineweb_125m")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n_pos_batches", type=int, default=16)
    p.add_argument("--trials_per_depth", type=int, default=4)
    p.add_argument("--out_json", type=str, default="fineweb_166m_eval_seed42.json")
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.model_max_length = int(1e9)
    val_ids = build_val_tokens(tokenizer)

    out = {}
    for mode in args.modes:
        ckpt_path = os.path.join(args.ckpt_dir, f"{mode}_seed{args.seed}.pt")
        print(f"\n================ Evaluating {mode} ({ckpt_path}) ================")
        model = load_model(mode, ckpt_path, tokenizer.vocab_size)

        pos_res = eval_position_loss(model, val_ids, seq_len=16384, n_batches=args.n_pos_batches)
        print(f"  [L(i) @ 16K] overall PPL: {pos_res['overall_ppl']} | buckets:")
        for k, v in pos_res["buckets"].items():
            print(f"    pos {k:>11s}: loss={v['loss']:.4f} (PPL {v['ppl']})")

        sniah_res = eval_sniah(
            model,
            tokenizer,
            val_ids,
            trials_per_depth=args.trials_per_depth,
            seed=args.seed,
        )
        print(f"  [S-NIAH Passkey]:")
        for L, v in sniah_res.items():
            print(
                f"    T={L:>5s}: EM={v['exact_match']*100:5.1f}% | "
                f"tok_acc={v['token_acc']*100:5.1f}% | NLL={v['passkey_nll']:.3f}"
            )

        out[mode] = {"position_loss_16k": pos_res, "sniah_passkey": sniah_res}
        del model
        torch.cuda.empty_cache()

        with open(args.out_json, "w") as f:
            json.dump(out, f, indent=2)

    print(f"\nSaved full eval results to {args.out_json}")


if __name__ == "__main__":
    main()
