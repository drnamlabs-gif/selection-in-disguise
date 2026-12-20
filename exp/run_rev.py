# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# Revision grids (GPEM R1), one SLURM array task = every NTASK-th config.
#   RA: Nguyen F1-F10 x {sc, rdo, rdo_placebo} x 100 seeds, trajectories on
#   RB: PMLB 5 datasets x {sc, rdo, rdo_placebo} x 100 seeds, trajectories on
#   RC: Nguyen F1-F10 x noise {0.01, 0.05, 0.10} x {sc, ssc, ssc_free, placebo,
#       rdo, rdo_placebo} x 100 seeds (noise on training targets only)
# placebo q per problem = median SSC per-trial acceptance from the noiseless
# stage-1 grid (same calibration as the original placebo arm).
# Usage: python run_rev.py <task> <ntask>
import json, os, sys
from argparse import Namespace
os.environ.setdefault("OMP_NUM_THREADS", "1")
import gp_ablation
import run_grid

NG = list(gp_ablation.PROBLEMS); DS = gp_ablation.DATASETS
SEEDS = range(1, 101)


def configs():
    q = run_grid.q_table()
    out = []
    for p in NG:
        for a in ("sc", "rdo", "rdo_placebo"):
            out += [("RA", p, a, s, 0.0, 0.0) for s in SEEDS]
    for p in DS:
        for a in ("sc", "rdo", "rdo_placebo"):
            out += [("RB", p, a, s, 0.0, 0.0) for s in SEEDS]
    for nz in (0.01, 0.05, 0.10):
        for p in NG:
            for a in ("sc", "ssc", "ssc_free", "placebo", "rdo", "rdo_placebo"):
                out += [("RC", p, a, s, nz, q[p] if a == "placebo" else 0.0) for s in SEEDS]
    # added later in the revision: target-shuffled RDO and frequency-weighted placebo
    for p in NG:
        for a in ("rdo_shuf", "rdo_freq"):
            out += [("RD", p, a, s, 0.0, 0.0) for s in SEEDS]
    for p in DS:
        for a in ("rdo_shuf", "rdo_freq"):
            out += [("RE", p, a, s, 0.0, 0.0) for s in SEEDS]
    # RC rdo rerun with trajectories, to read H5d at kappa > 0
    for nz in (0.01, 0.05, 0.10):
        for p in NG:
            out += [("RF", p, "rdo", s, nz, 0.0) for s in SEEDS]
    return out


def configs_r2():
    return [c for c in configs() if c[0] in ("RD", "RE", "RF")]


if __name__ == "__main__":
    task, ntask = int(sys.argv[1]), int(sys.argv[2])
    cf = configs_r2() if os.environ.get("R2") else configs()
    if task < 0:
        print(len(cf)); sys.exit()
    os.makedirs("rev2" if os.environ.get("R2") else "rev", exist_ok=True)
    fn = f"rev2/task_{task:04d}.jsonl" if os.environ.get("R2") else f"rev/task_{task:04d}.jsonl"
    done = set()
    if os.path.exists(fn):
        for l in open(fn):
            r = json.loads(l); done.add((r["grid"], r["problem"], r["arm"], r["seed"], r["noise"]))
    with open(fn, "a") as f:
        for g, p, a, s, nz, q in cf[task::ntask]:
            if (g, p, a, s, nz) in done:
                continue
            args = Namespace(problem=p, arm=a, seed=s, budget=15_000_000, pop=500, placebo_q=q,
                             synt_lo=0, synt_hi=6, noise=nz, traj=int(g in ("RA", "RB", "RD", "RE", "RF")))
            try:
                r = gp_ablation.run(args)
            except Exception as e:
                r = dict(problem=p, arm=a, seed=s, noise=nz, error=str(e))
            r["grid"] = g
            f.write(json.dumps(r) + "\n"); f.flush()
