#!/usr/bin/env python3
"""Summarize a decode-serving run from <log_dir>/steps.csv and requests.csv.

Usage:
  python3 tools/analyze_serving.py experiment_logs/<run>            # one run
  python3 tools/analyze_serving.py experiment_logs/run_a experiment_logs/run_b   # side by side

All times are simulated core cycles. With model_n_layer = 1 in the model
config, a step's cycles are for one transformer layer.

Metrics
  makespan       cycle at which the last request finished
  throughput     generated tokens per million cycles
  ttft           arrival -> end of the request's first decode step
  tpot           mean cycles between later tokens: (completed - first) / (out - 1)
  max_gap        longest wait between two consecutive tokens of one request
                 (the starvation measure for bounded waiting)
"""
import csv
import os
import sys


def pct(xs, p):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def load(d):
    with open(os.path.join(d, "steps.csv")) as f:
        steps = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    with open(os.path.join(d, "requests.csv")) as f:
        reqs = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    return steps, reqs


def summarize(d):
    steps, reqs = load(d)
    if not reqs:
        return {"run": os.path.basename(os.path.normpath(d)), "requests": 0}
    makespan = max(r["completed_cycle"] for r in reqs)
    tokens = sum(r["output_len"] for r in reqs)
    ttft = [r["first_token_cycle"] - r["arrival_cycle"] for r in reqs]
    tpot = [(r["completed_cycle"] - r["first_token_cycle"]) / (r["output_len"] - 1)
            for r in reqs if r["output_len"] > 1]
    gap = [r["max_token_gap"] for r in reqs]
    return {
        "run": os.path.basename(os.path.normpath(d)),
        "requests": len(reqs),
        "steps": len(steps),
        "mean_batch": sum(s["batch_size"] for s in steps) / max(len(steps), 1),
        "mean_step_cycles": sum(s["cycles"] for s in steps) / max(len(steps), 1),
        "makespan": makespan,
        "tokens_per_Mcycle": tokens / makespan * 1e6,
        "ttft_p50": pct(ttft, 50),
        "ttft_p99": pct(ttft, 99),
        "tpot_mean": sum(tpot) / len(tpot) if tpot else float("nan"),
        "max_gap_p99": pct(gap, 99),
        "max_gap_max": max(gap),
    }


def fmt(v):
    if isinstance(v, str):
        return v
    if isinstance(v, float) and v != v:
        return "-"
    if isinstance(v, float) and abs(v) < 1000 and v != int(v):
        return f"{v:.2f}"
    return f"{int(round(v)):,}"


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    rows = [summarize(d) for d in sys.argv[1:]]
    keys = list(rows[0].keys())
    w = max(len(k) for k in keys)
    for k in keys:
        print(k.ljust(w), *[fmt(r.get(k, "-")).rjust(16) for r in rows])


if __name__ == "__main__":
    main()
