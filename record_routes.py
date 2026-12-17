#!/usr/bin/env python
"""Record per-token MoE expert routing on GSM8K for one model.

Step 1 of the coarse- vs fine-grained offloading study:
  1. The model generates its own answers to the first N GSM8K test questions (greedy).
  2. Prompt + generated answer are replayed in one forward pass, and the router output
     of every MoE layer is captured. Generation is causal, so this reproduces the routing
     that happened during generation, apart from tiny numerical differences.
  3. Top-k expert indices (and gate weights) for every token are saved, together with the
     metadata the cache simulator needs (expert size, layer count, top-k).

Usage (run the two models in parallel on different GPUs):
  python record_routes.py --model allenai/OLMoE-1B-7B-0125-Instruct --device cuda:0
  python record_routes.py --model microsoft/Phi-mini-MoE-instruct  --device cuda:1 --trust-remote-code

Output: <out>/<model name>.pt  containing {"meta": {...}, "records": [...]}
Each record:
  doc_id, prompt_len, gen_len, correct, output (text)
  idx: int16 tensor [moe_layers, prompt_len + gen_len, top_k]   expert indices, strongest first
  w:   fp16  tensor [moe_layers, prompt_len + gen_len, top_k]   gate weights of those experts, renormalized
Positions [:prompt_len] are the prompt (prefill); [prompt_len:] are generated tokens (decode).
"""
import argparse
import os
import re
import time

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT = ("Solve the following math problem step by step. "
          "At the end, write the final answer on its own line as '#### <number>'.\n\n{q}")


ROUTER_NAMES = (".gate", ".router")   # OLMoE/Qwen/Mixtral: mlp.gate; Phi-MoE: mlp.router


def find_routers(model, n_experts):
    """Router = a module named '*.gate' or '*.router' with a [n_experts, hidden] weight.

    Covers a plain nn.Linear (older transformers) and the custom router modules of newer
    versions (e.g. OlmoeTopKRouter, PhimoeTopKRouter). 'gate_proj' layers don't match because of the name.
    """
    out = []
    for n, m in model.named_modules():
        w = getattr(m, "weight", None)
        if n.endswith(ROUTER_NAMES) and torch.is_tensor(w) and w.dim() == 2 and w.shape[0] == n_experts:
            out.append((n, m))
    return out


def routes_from(outs, n_experts, top_k):
    """Turn a router's output into (indices [T, k], weights [T, k]), strongest expert first.

    Newer routers return a tuple such as (logits, weights, indices). If integer expert indices
    are present they are used directly, so the model's own routing rule is respected exactly.
    Otherwise the top-k of the per-expert scores is taken.
    """
    tensors = [o for o in outs if torch.is_tensor(o)]
    idx = next((o for o in tensors if not o.is_floating_point() and o.shape[-1] == top_k), None)
    scores = next((o for o in tensors if o.is_floating_point() and o.shape[-1] == n_experts), None)
    w = next((o for o in tensors if o.is_floating_point() and o.shape[-1] == top_k), None)

    def probs(s):
        s = s.float().reshape(-1, n_experts)
        sums = s.sum(-1)
        return s if torch.allclose(sums, torch.ones_like(sums), atol=1e-3) else s.softmax(-1)

    if idx is not None:
        idx = idx.reshape(-1, top_k).long()
        if w is not None:
            w = w.float().reshape(-1, top_k)
        elif scores is not None:
            w = probs(scores).gather(-1, idx)
        else:
            w = torch.ones_like(idx, dtype=torch.float)
        w, order = w.sort(-1, descending=True)
        idx = idx.gather(-1, order)
    elif scores is not None:
        w, idx = probs(scores).topk(top_k, dim=-1)
    else:
        raise RuntimeError(f"Unrecognized router output: {[tuple(t.shape) for t in tensors]}")
    return idx, w / w.sum(-1, keepdim=True).clamp(min=1e-9)


def params_per_expert(model, n_experts):
    """Average parameter count of one routed expert, from all modules named '*.experts'."""
    blocks = [m for n, m in model.named_modules() if n.endswith(".experts")]
    if not blocks:
        return None, 0
    total = sum(p.numel() for m in blocks for p in m.parameters())
    return total / (len(blocks) * n_experts), len(blocks)


def extract_answer(text):
    m = re.search(r"####\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    if m:
        return m.group(1).replace(",", "")
    nums = re.findall(r"-?[\d,]*\.?\d+", text)
    return nums[-1].replace(",", "") if nums else None


def to_float(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n", type=int, default=300, help="number of GSM8K test questions (first N)")
    ap.add_argument("--batch", type=int, default=16, help="generation batch size")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--out", default="/localdisk/iscilipo/traces")
    ap.add_argument("--trust-remote-code", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    # ---- load -----------------------------------------------------------------------------
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map=args.device,
        trust_remote_code=args.trust_remote_code).eval()

    cfg = model.config
    n_experts = getattr(cfg, "num_experts", None) or getattr(cfg, "num_local_experts", None)
    top_k = cfg.num_experts_per_tok
    gates = find_routers(model, n_experts)
    assert gates, "No router modules found. Run print(model) and look for the gate Linear layers."
    per_expert, n_expert_blocks = params_per_expert(model, n_experts)
    assert per_expert, "No '*.experts' modules found; cannot compute expert size."
    assert n_expert_blocks == len(gates), f"{n_expert_blocks} expert blocks but {len(gates)} routers"
    print(f"{args.model}: {len(gates)} MoE layers, {n_experts} experts/layer, top-{top_k}, "
          f"{per_expert / 1e6:.2f}M params/expert ({per_expert * 2 / 1e6:.1f} MB bf16), "
          f"routers like '{gates[0][0]}'", flush=True)

    # ---- router hooks -----------------------------------------------------------------------
    captured = [None] * len(gates)

    def make_hook(i):
        def hook(module, inp, out):
            outs = out if isinstance(out, (tuple, list)) else (out,)
            captured[i] = tuple(o.detach() if torch.is_tensor(o) else o for o in outs)
        return hook

    hooks = [m.register_forward_hook(make_hook(i)) for i, (_, m) in enumerate(gates)]

    # ---- data -------------------------------------------------------------------------------
    ds = load_dataset("openai/gsm8k", "main", split="test").select(range(args.n))
    prompts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(q=x["question"])}],
                                       add_generation_prompt=True, tokenize=False) for x in ds]

    eos = model.generation_config.eos_token_id
    stop_ids = set(eos if isinstance(eos, list) else [eos]) | {tok.pad_token_id}
    stop_ids.discard(None)

    # ---- 1. generate answers ------------------------------------------------------------------
    gen_ids = []
    for b in range(0, len(prompts), args.batch):
        enc = tok(prompts[b:b + args.batch], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(args.device)
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        for row in out[:, enc["input_ids"].shape[1]:].tolist():
            cut = next((j for j, t in enumerate(row) if t in stop_ids), len(row))
            gen_ids.append(row[:cut])
        print(f"generated {len(gen_ids)}/{len(prompts)}  ({time.time() - t0:.0f}s)", flush=True)

    # ---- 2. replay prompt + answer, capture routing -----------------------------------------
    records = []
    for i, x in enumerate(ds):
        p_ids = tok(prompts[i], add_special_tokens=False)["input_ids"]
        full = torch.tensor([p_ids + gen_ids[i]], device=args.device)
        with torch.inference_mode():
            model(full)
        idx_l, w_l = [], []
        for c in captured:
            idx, w = routes_from(c, n_experts, top_k)
            assert idx.shape[0] == full.shape[1], "router output length != sequence length"
            idx_l.append(idx.to(torch.int16).cpu())
            w_l.append(w.half().cpu())
        text = tok.decode(gen_ids[i], skip_special_tokens=True)
        gold = x["answer"].split("####")[-1].strip().replace(",", "")
        pred = to_float(extract_answer(text))
        records.append(dict(
            doc_id=i, prompt_len=len(p_ids), gen_len=len(gen_ids[i]),
            correct=pred is not None and pred == to_float(gold),
            output=text, idx=torch.stack(idx_l), w=torch.stack(w_l)))
        if (i + 1) % 50 == 0:
            print(f"recorded {i + 1}/{len(ds)}  ({time.time() - t0:.0f}s)", flush=True)

    for h in hooks:
        h.remove()

    # ---- save ---------------------------------------------------------------------------------
    meta = dict(
        model=args.model, n_moe_layers=len(gates), n_experts=n_experts, top_k=top_k,
        params_per_expert=per_expert, bytes_per_expert_bf16=per_expert * 2,
        total_expert_bytes_bf16=per_expert * 2 * n_experts * len(gates),
        router_modules=[n for n, _ in gates], prompt_template=PROMPT,
        max_new_tokens=args.max_new_tokens, n_questions=len(records),
        note=("idx = selected experts, strongest first: the router's own indices when it returns them, "
              "otherwise top-k of its scores. w = gate weights of those experts, renormalized to sum to 1."))
    path = os.path.join(args.out, args.model.replace("/", "__") + ".pt")
    torch.save({"meta": meta, "records": records}, path)

    acc = sum(r["correct"] for r in records) / len(records)
    gl = [r["gen_len"] for r in records]
    print(f"\nsaved {path}")
    print(f"accuracy {acc:.1%} | mean answer {sum(gl) / len(gl):.0f} tokens | "
          f"hit max_new_tokens: {sum(g >= args.max_new_tokens for g in gl)} | "
          f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
