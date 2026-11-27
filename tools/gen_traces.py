#!/usr/bin/env python3
"""Generate decode-serving request traces for the simulator.

Output CSV columns: seq_len,ch_idx,output_len
  seq_len    initial decode context (tokens already in the KV cache)
  ch_idx     PIM channel holding this request's KV cache
  output_len tokens to generate (decode steps until the request finishes)

Rows are in arrival (FCFS) order. Every request is issued at cycle 0, which
matches the "saturated backlog" setup in the project plan.

Synthetic families (from the project plan):
  uniform    context ~ U[256, 8192]
  lognormal  many short contexts with a small long tail
  bimodal    75% U[256, 1024], 25% U[2048, 8192]
  trimodal   40% U[128, 768], 40% U[1024, 3072], 20% U[4096, 8192]
Output lengths ~ U[4, 32]. Contexts are capped so context + output <= 8192.

Azure LLM inference trace 2023 (code / conversation): pass the CSV with
--azure-csv. Rows with GeneratedTokens <= 64 and ContextTokens +
GeneratedTokens <= 8192 are kept, in their original order.

Channel assignment:
  clb  greedy: each request goes to the channel with the least estimated
       attention load so far (in arrival order, so FCFS order is kept)
  rr   round-robin

Examples:
  python3 tools/gen_traces.py --family bimodal --n 256 --seed 0 -o request-traces/serving/bimodal-q0.csv
  python3 tools/gen_traces.py --azure-csv AzureLLMInferenceTrace_code.csv --n 256 -o request-traces/serving/azure-code-q0.csv
  python3 tools/gen_traces.py --all --out-dir request-traces/serving
"""
import argparse
import csv
import math
import os
import random

MAX_TOTAL = 8192
OUT_MIN, OUT_MAX = 4, 32

# Must match configs/memory_configs/neupims.json and the model config.
DRAM_CHANNELS = 32
DRAM_PAGE_SIZE = 1024 // 2   # elements per row (page bytes / fp16 precision)
BANKS_PER_CH = 32
GWRITE_LAT, GEMV_LAT = 100, 184
E, N_TP, N_HEAD = 4096, 4, 32
NH = N_HEAD // N_TP
DK = E // N_HEAD
EFF_E = NH * DK


def mha_latency(seq_len):
    """Same estimate as Scheduler::estimate_mha_latency."""
    lat = 0
    chunks = math.ceil(EFF_E / DRAM_PAGE_SIZE)
    tiles = math.ceil(seq_len / BANKS_PER_CH)
    lat += chunks * GWRITE_LAT + chunks * tiles * GEMV_LAT
    chunks = math.ceil(seq_len / DRAM_PAGE_SIZE) * NH
    tiles = math.ceil(DK / BANKS_PER_CH)
    lat += chunks * GWRITE_LAT + chunks * tiles * GEMV_LAT
    return lat


def sample_context(family, rng):
    if family == "uniform":
        return rng.randint(256, 8192)
    if family == "lognormal":
        # median ~700 tokens, ~5% above 4096
        return int(min(max(rng.lognormvariate(math.log(700), 1.0), 128), 8192))
    if family == "bimodal":
        return rng.randint(256, 1024) if rng.random() < 0.75 else rng.randint(2048, 8192)
    if family == "trimodal":
        r = rng.random()
        if r < 0.4:
            return rng.randint(128, 768)
        if r < 0.8:
            return rng.randint(1024, 3072)
        return rng.randint(4096, 8192)
    raise ValueError(family)


def synthetic(family, n, rng):
    reqs = []
    for _ in range(n):
        out = rng.randint(OUT_MIN, OUT_MAX)
        ctx = min(sample_context(family, rng), MAX_TOTAL - out)
        reqs.append((ctx, out))
    return reqs


def azure(path, n, start):
    reqs = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            ctx, out = int(row["ContextTokens"]), int(row["GeneratedTokens"])
            if 1 <= out <= 64 and ctx >= 1 and ctx + out <= MAX_TOTAL:
                reqs.append((ctx, out))
    return reqs[start:start + n]


def assign_channels(reqs, mode):
    rows = []
    load = [0] * DRAM_CHANNELS
    for i, (ctx, out) in enumerate(reqs):
        if mode == "rr":
            ch = i % DRAM_CHANNELS
        else:
            ch = min(range(DRAM_CHANNELS), key=lambda c: load[c])
            load[ch] += mha_latency(ctx + out // 2)
        rows.append((ctx, ch, out))
    return rows


def write(rows, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seq_len", "ch_idx", "output_len"])
        w.writerows(rows)
    ctx = [r[0] for r in rows]
    print(f"{path}: {len(rows)} requests, context {min(ctx)}..{max(ctx)}, "
          f"mean {sum(ctx) / len(ctx):.0f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", choices=["uniform", "lognormal", "bimodal", "trimodal"])
    ap.add_argument("--azure-csv")
    ap.add_argument("--azure-start", type=int, default=0, help="first kept Azure row to use")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--channels", choices=["clb", "rr"], default="clb")
    ap.add_argument("-o", "--output")
    ap.add_argument("--all", action="store_true",
                    help="write the 4 synthetic families x 2 queues of --n requests to --out-dir")
    ap.add_argument("--out-dir", default="request-traces/serving")
    a = ap.parse_args()

    if a.all:
        for fam in ["uniform", "lognormal", "bimodal", "trimodal"]:
            for q in range(2):
                rng = random.Random(f"{fam}-{q}-{a.seed}")
                write(assign_channels(synthetic(fam, a.n, rng), a.channels),
                      os.path.join(a.out_dir, f"{fam}-q{q}.csv"))
        return
    if not a.output:
        ap.error("-o is required unless --all is given")
    if a.azure_csv:
        reqs = azure(a.azure_csv, a.n, a.azure_start)
    elif a.family:
        reqs = synthetic(a.family, a.n, random.Random(f"{a.family}-{a.seed}"))
    else:
        ap.error("give --family, --azure-csv or --all")
    write(assign_channels(reqs, a.channels), a.output)


if __name__ == "__main__":
    main()
