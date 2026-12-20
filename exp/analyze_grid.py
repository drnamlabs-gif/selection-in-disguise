# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# Analysis for the semantic-crossover placebo ablation.
# Pre-registered contrasts (EXP_DESIGN.md):
#   C1: ssc vs placebo on success rate and test R2  (the semantics effect proper)
#   C2: ssc vs sc on test R2                         (does training gain transfer?)
# Everything else descriptive.

import json
import sys

import numpy as np
from scipy import stats as st

ARMS = ["sc", "sac", "ssc", "ssc_free", "placebo", "synt"]


def load(prefix="grid"):
    rows = []
    for st in ("stage1", "stage2", "stage3"):
        try:
            with open(f"{prefix}_{st}.jsonl") as f:
                rows += [json.loads(l) for l in f]
        except FileNotFoundError:
            pass
    rows = [r for r in rows if "error" not in r]
    for r in rows:  # winsorize R2: one exploding model must not dominate means
        if "test_r2" in r and r["test_r2"] is not None:
            r["test_r2"] = max(r["test_r2"], -1.0)

    def key(p):
        return (0, int(p[1:])) if p[0] == "F" and p[1:].isdigit() else (1, 0)
    probs = sorted({r["problem"] for r in rows}, key=key)
    return rows, probs


def arr(rows, p, arm, key):
    v = [r[key] for r in rows if r["problem"] == p and r["arm"] == arm
         and r.get(key) is not None and np.isfinite(r.get(key, np.nan))]
    return np.array(v, float)


def boot_ci(x, stat=np.mean, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    if len(x) == 0:
        return (np.nan, np.nan)
    s = np.array([stat(rng.choice(x, len(x))) for _ in range(n)])
    return tuple(np.round(np.percentile(s, [2.5, 97.5]), 4))


def contrast(a, b, label):
    if len(a) < 2 or len(b) < 2:
        print(f"    {label}: insufficient data")
        return
    t, pt = st.ttest_ind(a, b, equal_var=False)
    u, pu = st.mannwhitneyu(a, b, alternative="two-sided")
    sp = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    d = (a.mean() - b.mean()) / sp if sp > 0 else 0.0
    diff = a.mean() - b.mean()
    rng = np.random.default_rng(1)
    bs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean()
          for _ in range(10000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"    {label}: diff={diff:+.4f} [{lo:+.4f},{hi:+.4f}] "
          f"Welch p={pt:.2g} MW p={pu:.2g} d={d:+.2f}")


def main():
    prefix = sys.argv[1] if len(sys.argv) > 1 else "grid"
    rows, probs = load(prefix)
    print(f"[{prefix}] n runs = {len(rows)}")

    print("\n=== per-problem summary (success rate | median test R2 | "
          "mean size | mean wall s | check frac) ===")
    for p in probs:
        print(p)
        for arm in ARMS:
            succ = arr(rows, p, arm, "success")
            r2 = arr(rows, p, arm, "test_r2")
            size = arr(rows, p, arm, "best_size")
            wall = arr(rows, p, arm, "wall")
            chk = arr(rows, p, arm, "check_frac")
            if len(succ) == 0:
                continue
            print(f"  {arm:8s} n={len(succ):3d} succ={succ.mean():.2f} "
                  f"R2med={np.median(r2):.4f} size={size.mean():5.1f} "
                  f"wall={wall.mean():5.2f} chk={chk.mean():.2f}")

    print("\n=== pre-registered contrasts ===")
    for p in probs:
        print(p)
        contrast(arr(rows, p, "ssc", "success"), arr(rows, p, "placebo", "success"),
                 "C1 success  ssc-placebo")
        contrast(arr(rows, p, "ssc", "test_r2"), arr(rows, p, "placebo", "test_r2"),
                 "C1 testR2   ssc-placebo")
        contrast(arr(rows, p, "ssc", "test_r2"), arr(rows, p, "sc", "test_r2"),
                 "C2 testR2   ssc-sc")

    print("\n=== pooled across problems (per-problem means, paired) ===")
    for key, label in (("success", "success rate"), ("test_r2", "median test R2")):
        for arm in ARMS:
            vals = []
            for p in probs:
                x = arr(rows, p, arm, key)
                if len(x):
                    vals.append(np.median(x) if key == "test_r2" else x.mean())
            print(f"  {arm:8s} {label}: mean over problems = {np.mean(vals):.4f}")

    print("\n=== wall-clock note: mean wall seconds per arm (budget-matched runs) ===")
    for arm in ARMS:
        w = np.concatenate([arr(rows, p, arm, "wall") for p in probs])
        print(f"  {arm:8s} wall={w.mean():5.2f}s  (n={len(w)})")


if __name__ == "__main__":
    main()
