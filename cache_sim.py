#!/usr/bin/env python
"""Step 2: simulate a GPU expert cache on recorded MoE routing traces.

Replays the per-token expert selections saved by record_routes.py through an expert cache
of a given size and counts how many experts would have to be loaded (I/O), for several
memory budgets and cache policies. CPU only.

Model of the system (same idea as expert offloading in MoE-APEX):
  * Non-expert weights stay on the GPU. Only routed experts are cached / offloaded.
  * Batch size 1. Generated tokens are processed one at a time, layer by layer; at each
    (token, layer) the top-k selected experts must be on the GPU. A needed expert that isn't
    cached is a miss = one transfer of one expert (bytes_per_expert).
  * Prompt processing (prefill), optional: per layer, the set of experts used by any prompt
    token must be loaded once. Reported separately from generation (decode).
  * The cache persists across questions, like a server answering one request after another.

Cache pools:
  layer   every layer gets an equal share of the budget (floor(frac * experts_per_layer) slots)
  global  one shared pool of round(frac * total_experts) slots across all layers

Policies:
  lru            evict the least recently used expert
  lfu            evict the least frequently used expert so far (ties: least recent)
  belady         offline oracle: evict the expert needed furthest in the future, and don't cache
                 an expert that is needed later than everything already cached. Optimal for
                 one request at a time; a near-optimal bound here. Shows the best achievable I/O.
  static         fixed set of the most-used experts, measured on held-out calibration questions
  static_oracle  same, but frequencies measured on the evaluated questions themselves (best case)

Usage:
  python cache_sim.py --traces /localdisk/iscilipo/traces/*.pt --out cache_results.csv

The first --cal-frac of questions (by doc_id) are used only to choose the static cache; every
policy is evaluated on the remaining questions, so all policies see the same tokens.
"""
import argparse
import csv
import heapq
import multiprocessing as mp
import os
import time
from collections import OrderedDict

import numpy as np

INF = 1 << 62
DEFAULT_BUDGETS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.75]
POLICIES = ["lru", "lfu", "belady", "static", "static_oracle"]

# Filled in the parent before the worker pool forks; workers read them copy-on-write.
DATA = {}   # (model, pool) -> dict(streams=[(steps, pref, nxt)], n_dec=int, n_q=int)
INFO = {}   # model -> dict(meta=..., freq_cal=[L,E], freq_eval=[L,E])


# ---------------------------------------------------------------------------------------------
# Trace loading and access streams
# ---------------------------------------------------------------------------------------------
def load_trace(path):
    import torch
    t = torch.load(path, weights_only=False)
    recs = [dict(doc_id=int(r["doc_id"]), prompt_len=int(r["prompt_len"]),
                 idx=r["idx"].numpy().astype(np.int64)) for r in t["records"]]
    recs.sort(key=lambda r: r["doc_id"])
    return t["meta"], recs


def decode_freq(recs, L, E):
    """How often each (layer, expert) was selected on generated tokens."""
    f = np.zeros((L, E), dtype=np.int64)
    for r in recs:
        dec = r["idx"][:, r["prompt_len"]:, :]
        for l in range(L):
            f[l] += np.bincount(dec[l].ravel(), minlength=E)
    return f


def build_streams(recs, L, E, pool, prefill):
    """Turn traces into access streams.

    Each stream is a list of steps; a step is the tuple of expert keys needed at the same time.
    pool='layer': one stream per layer, keys = expert index.
    pool='global': one stream, keys = layer * E + expert, in (token, layer) order.
    """
    n_streams = L if pool == "layer" else 1
    steps = [[] for _ in range(n_streams)]
    pref = [[] for _ in range(n_streams)]
    n_dec = 0
    offs = (np.arange(L) * E)[:, None, None]
    for r in recs:
        idx, p = r["idx"], r["prompt_len"]
        if prefill and p > 0:
            for l in range(L):
                s, off = (l, 0) if pool == "layer" else (0, l * E)
                steps[s].append(tuple(int(e) + off for e in np.unique(idx[l, :p])))
                pref[s].append(1)
        dec = idx[:, p:, :]
        n_dec += dec.shape[1]
        if pool == "layer":
            for l in range(L):
                rows = dec[l].tolist()
                steps[l].extend(map(tuple, rows))
                pref[l].extend([0] * len(rows))
        else:
            rows = (dec + offs).transpose(1, 0, 2).reshape(-1, dec.shape[2]).tolist()
            steps[0].extend(map(tuple, rows))
            pref[0].extend([0] * len(rows))
    return steps, pref, n_dec


def next_use(steps):
    """For every step and key, the index of the next step that needs that key (INF if none)."""
    last = {}
    out = [None] * len(steps)
    for i in range(len(steps) - 1, -1, -1):
        ks = steps[i]
        out[i] = tuple(last.get(k, INF) for k in ks)
        for k in ks:
            last[k] = i
    return out


# ---------------------------------------------------------------------------------------------
# Cache simulation
# ---------------------------------------------------------------------------------------------
def _pop_victim(heap, cache, cur, is_valid):
    """Pop the best eviction candidate that is cached, not stale, and not needed this step."""
    held, victim = [], None
    while heap:
        e = heapq.heappop(heap)
        k = e[-1]
        if k not in cache or not is_valid(k, e):
            continue                      # stale heap entry
        if k in cur:
            held.append(e)                # needed right now: can't evict
            continue
        victim = k
        break
    for e in held:
        heapq.heappush(heap, e)
    return victim


def simulate(steps, pref, cap, policy, static_set=None, nxt=None):
    """Returns (accesses, loads), each as [decode, prefill]."""
    acc, loads = [0, 0], [0, 0]

    if policy in ("static", "static_oracle"):
        for ks, pf in zip(steps, pref):
            acc[pf] += len(ks)
            loads[pf] += sum(1 for k in ks if k not in static_set)
        return acc, loads

    if policy == "lru":
        cache = OrderedDict()
        for ks, pf in zip(steps, pref):
            misses = []
            for k in ks:
                if k in cache:
                    cache.move_to_end(k)
                else:
                    misses.append(k)
            acc[pf] += len(ks)
            loads[pf] += len(misses)
            if cap <= 0 or not misses:
                continue
            cur = set(ks)
            for k in misses:
                if len(cache) >= cap:
                    victim = next((v for v in cache if v not in cur), None)   # oldest first
                    if victim is None:
                        continue                  # cache full of experts needed right now
                    del cache[victim]
                cache[k] = True
        return acc, loads

    if policy == "lfu":
        cache, count, last, heap = set(), {}, {}, []
        valid = lambda k, e: e[0] == count[k] and e[1] == last[k]
        for i, (ks, pf) in enumerate(zip(steps, pref)):
            misses = []
            for k in ks:
                count[k] = count.get(k, 0) + 1
                last[k] = i
                if k in cache:
                    heapq.heappush(heap, (count[k], i, k))
                else:
                    misses.append(k)
            acc[pf] += len(ks)
            loads[pf] += len(misses)
            if cap > 0 and misses:
                cur = set(ks)
                for k in misses:
                    if len(cache) >= cap:
                        victim = _pop_victim(heap, cache, cur, valid)
                        if victim is None:
                            continue
                        cache.discard(victim)
                    cache.add(k)
                    heapq.heappush(heap, (count[k], i, k))
            if len(heap) > 8 * max(cap, 64):          # drop stale entries
                heap = [(count[k], last[k], k) for k in cache]
                heapq.heapify(heap)
        return acc, loads

    if policy == "belady":
        cache, nu, heap = set(), {}, []
        valid = lambda k, e: -e[0] == nu[k]
        for i, (ks, pf) in enumerate(zip(steps, pref)):
            misses = []
            for k, n in zip(ks, nxt[i]):
                nu[k] = n
                if k in cache:
                    heapq.heappush(heap, (-n, k))
                else:
                    misses.append(k)
            acc[pf] += len(ks)
            loads[pf] += len(misses)
            if cap > 0 and misses:
                cur = set(ks)
                for k in misses:
                    nk = nu[k]
                    if nk == INF:
                        continue                      # never needed again: don't cache
                    if len(cache) >= cap:
                        victim = _pop_victim(heap, cache, cur, valid)
                        if victim is None:
                            continue
                        if nu[victim] <= nk:          # everything cached is needed sooner: bypass
                            heapq.heappush(heap, (-nu[victim], victim))
                            continue
                        cache.discard(victim)
                    cache.add(k)
                    heapq.heappush(heap, (-nk, k))
            if len(heap) > 8 * max(cap, 64):
                heap = [(-nu[k], k) for k in cache]
                heapq.heapify(heap)
        return acc, loads

    raise ValueError(f"unknown policy {policy}")


def static_set(freq, cap, pool, layer=None):
    """Most-used experts: top `cap` of one layer (pool='layer') or of all layers (pool='global')."""
    if cap <= 0:
        return set()
    if pool == "layer":
        return set(np.argsort(-freq[layer], kind="stable")[:cap].tolist())
    return set(np.argsort(-freq.ravel(), kind="stable")[:cap].tolist())


def run_job(job):
    model, pool, policy, frac = job
    info, data = INFO[model], DATA[(model, pool)]
    m = info["meta"]
    L, E, bpe = m["n_moe_layers"], m["n_experts"], m["bytes_per_expert_bf16"]
    freq = info["freq_eval"] if policy == "static_oracle" else info["freq_cal"]

    if pool == "layer":
        cap = int(np.floor(frac * E + 1e-9))
        slots, actual = cap * L, cap / E
    else:
        cap = int(round(frac * L * E))
        slots, actual = cap, cap / (L * E)

    acc, loads = [0, 0], [0, 0]
    t0 = time.time()
    for s, (steps, pref, nxt) in enumerate(data["streams"]):
        st = static_set(freq, cap, pool, layer=s) if policy.startswith("static") else None
        a, ld = simulate(steps, pref, cap, policy, static_set=st, nxt=nxt)
        acc = [acc[0] + a[0], acc[1] + a[1]]
        loads = [loads[0] + ld[0], loads[1] + ld[1]]

    n_dec, n_q = data["n_dec"], data["n_q"]
    return dict(
        model=m["model"], n_moe_layers=L, n_experts=E, top_k=m["top_k"],
        bytes_per_expert=bpe, pool=pool, policy=policy,
        budget_frac=frac, capacity_slots=slots, actual_frac=actual, budget_GB=slots * bpe / 1e9,
        eval_questions=n_q, decode_tokens=n_dec,
        decode_accesses=acc[0], decode_loads=loads[0],
        decode_miss_rate=loads[0] / acc[0] if acc[0] else float("nan"),
        decode_loads_per_token=loads[0] / n_dec if n_dec else float("nan"),
        decode_MB_per_token=loads[0] * bpe / 1e6 / n_dec if n_dec else float("nan"),
        prefill_accesses=acc[1], prefill_loads=loads[1],
        prefill_MB_per_question=loads[1] * bpe / 1e6 / n_q if n_q else float("nan"),
        sim_seconds=round(time.time() - t0, 2))


# ---------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces", nargs="+", required=True, help="trace .pt files from record_routes.py")
    ap.add_argument("--out", default="cache_results.csv")
    ap.add_argument("--budgets", type=float, nargs="+", default=DEFAULT_BUDGETS,
                    help="cache size as a fraction of expert memory")
    ap.add_argument("--policies", nargs="+", default=POLICIES, choices=POLICIES)
    ap.add_argument("--pools", nargs="+", default=["layer", "global"], choices=["layer", "global"])
    ap.add_argument("--cal-frac", type=float, default=0.3,
                    help="share of questions used only to choose the static cache")
    ap.add_argument("--no-prefill", action="store_true", help="skip prompt processing entirely")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    t0 = time.time()

    for path in args.traces:
        meta, recs = load_trace(path)
        L, E = meta["n_moe_layers"], meta["n_experts"]
        n_cal = int(round(args.cal_frac * len(recs)))
        cal, ev = recs[:n_cal], recs[n_cal:]
        name = meta["model"]
        INFO[name] = dict(meta=meta, freq_cal=decode_freq(cal if cal else ev, L, E),
                          freq_eval=decode_freq(ev, L, E))
        for pool in args.pools:
            steps, pref, n_dec = build_streams(ev, L, E, pool, prefill=not args.no_prefill)
            nxt = [next_use(s) for s in steps] if "belady" in args.policies else [None] * len(steps)
            DATA[(name, pool)] = dict(streams=list(zip(steps, pref, nxt)), n_dec=n_dec, n_q=len(ev))
        print(f"{name}: {L} layers x {E} experts, top-{meta['top_k']}, "
              f"{meta['bytes_per_expert_bf16'] / 1e6:.1f} MB/expert | calibration {len(cal)} q, "
              f"evaluation {len(ev)} q, {DATA[(name, args.pools[0])]['n_dec']} generated tokens "
              f"({time.time() - t0:.0f}s)", flush=True)

    jobs = [(m, p, pol, b) for m in INFO for p in args.pools for pol in args.policies for b in args.budgets]
    print(f"running {len(jobs)} simulations on {args.workers} workers ...", flush=True)
    rows = []
    with mp.get_context("fork").Pool(args.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(run_job, jobs), 1):
            rows.append(row)
            if i % 10 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} done ({time.time() - t0:.0f}s)", flush=True)

    rows.sort(key=lambda r: (r["model"], r["pool"], r["policy"], r["budget_frac"]))
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"saved {args.out} ({len(rows)} rows, {time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
