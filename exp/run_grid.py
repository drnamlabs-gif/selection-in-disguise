# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# Two-stage grid runner for the semantic-crossover placebo ablation.
# Stage 1: sc, sac, ssc on all problems x seeds -> grid_stage1.jsonl
#          then compute per-problem placebo_q = median SSC per-trial acceptance.
# Stage 2: placebo (calibrated q), synt -> grid_stage2.jsonl
# Usage: python run_grid.py stage1 | stage2 | all  [--seeds 100] [--workers 12]

import argparse
import json
import os
import sys
from argparse import Namespace
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")

import gp_ablation  # noqa: E402

PROBLEMS = list(gp_ablation.PROBLEMS)
BUDGET = 15_000_000
PREFIX = "grid"  # overridden to ds_grid for the PMLB set


def one(cfg):
    problem, arm, seed, q = cfg
    args = Namespace(problem=problem, arm=arm, seed=seed, budget=BUDGET,
                     pop=500, placebo_q=q, synt_lo=0, synt_hi=6)
    try:
        return gp_ablation.run(args)
    except Exception as e:  # record, never kill the grid
        return dict(problem=problem, arm=arm, seed=seed, error=str(e))


def launch(cfgs, outfile, workers):
    done = set()
    if os.path.exists(outfile):
        with open(outfile) as f:
            for line in f:
                r = json.loads(line)
                done.add((r["problem"], r["arm"], r["seed"]))
    todo = [c for c in cfgs if (c[0], c[1], c[2]) not in done]
    print(f"{outfile}: {len(done)} done, {len(todo)} to run", flush=True)
    with Pool(workers) as pool, open(outfile, "a") as f:
        for rec in pool.imap_unordered(one, todo, chunksize=4):
            f.write(json.dumps(rec) + "\n")
            f.flush()


def stage1(seeds, workers):
    global PROBLEMS
    cfgs = [(p, arm, s, 0.0)
            for p in PROBLEMS for arm in ("sc", "sac", "ssc")
            for s in range(1, seeds + 1)]
    launch(cfgs, PREFIX + "_stage1.jsonl", workers)


def q_table():
    import statistics
    acc = {}
    with open(PREFIX + "_stage1.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r.get("arm") == "ssc" and "accept_rate" in r:
                acc.setdefault(r["problem"], []).append(r["accept_rate"])
    return {p: round(statistics.median(v), 4) for p, v in acc.items()}


def stage2(seeds, workers):
    q = q_table()
    print("placebo_q per problem:", q, flush=True)
    cfgs = [(p, arm, s, q[p])
            for p in PROBLEMS for arm in ("placebo", "synt")
            for s in range(1, seeds + 1)]
    launch(cfgs, PREFIX + "_stage2.jsonl", workers)


def stage3(seeds, workers):
    """ssc with semantic checks NOT billed: the founding papers' most
    charitable accounting reading. If this replicates their pattern, the
    reported advantage depends on not billing the checks."""
    cfgs = [(p, "ssc_free", s, 0.0)
            for p in PROBLEMS for s in range(1, seeds + 1)]
    launch(cfgs, PREFIX + "_stage3.jsonl", workers)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["stage1", "stage2", "stage3", "all"])
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--set", default="nguyen", choices=["nguyen", "pmlb"])
    a = ap.parse_args()
    if a.set == "pmlb":
        PROBLEMS = gp_ablation.DATASETS
        PREFIX = "ds_grid"
    if a.stage in ("stage1", "all"):
        stage1(a.seeds, a.workers)
    if a.stage in ("stage2", "all"):
        stage2(a.seeds, a.workers)
    if a.stage in ("stage3", "all"):
        stage3(a.seeds, a.workers)
    print("GRID DONE", flush=True)
