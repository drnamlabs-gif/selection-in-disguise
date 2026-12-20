# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# Direct measurement of kappa, the price of one library unit (one library entry
# compared with the desired outputs on one case) relative to one node evaluation
# (one node executed on one case), in two implementations:
#   python   : the code used for every run in the paper (NumPy, one array
#              operation per node over all cases; one array operation for a
#              whole library scan)
#   compiled : the same evaluator and scan compiled with numba (a stack machine
#              over a postfix program, one tight loop over cases per node; a
#              double loop entries x cases for the scan), as in compiled GP systems
# Programs and libraries are taken from real populations: SC runs on each
# problem are stopped after G generations and their population is used.
import json, os, sys, time
import numpy as np
from argparse import Namespace
import numba as nb
import gp_ablation as G

HERE = os.path.dirname(os.path.abspath(__file__))
REP = 7


def population(problem, seed, gens):
    """Population of an SC run after `gens` generations (budget sized to stop there)."""
    f, nvars, domain, n = G.PROBLEMS[problem]
    rng = np.random.default_rng(seed)
    X = rng.uniform(domain[0], domain[1], size=(n, nvars)); y = f(X)
    pop = [G.random_tree(rng, 2 + (i % 5), nvars, full=(i % 2 == 0)) for i in range(500)]
    budget = G.Budget(10 ** 12, free_checks=False)
    fits = [G.fitness(t, X, y, budget) for t in pop]
    cfg = dict(ncases=n, domain=domain, nvars=nvars, max_trial=12, placebo_q=0, synt_lo=0, synt_hi=6)
    stats = {"trials": 0, "accepts": 0, "fallbacks": 0, "events": 0}
    for _ in range(gens):
        new = []
        while len(new) < 500:
            a = min(rng.integers(500, size=3), key=lambda i: fits[i][0]); b = min(rng.integers(500, size=3), key=lambda i: fits[i][0])
            c1, c2 = G.crossover("sc", rng, pop[a], pop[b], cfg, budget, stats)
            new += [c if G.tree_depth(c) <= 15 else G.copy_tree(pop[a]) for c in (c1, c2)]
        pop = new; fits = [G.fitness(t, X, y, budget) for t in pop]
    return pop, X, y


def postfix(t, out):
    if isinstance(t, tuple):
        out.append((8, t[1], 0.0) if t[0] == "x" else (9, 0, float(t[1])))
    else:
        for c in t[1:]:
            postfix(c, out)
        out.append((t[0], 0, 0.0))
    return out


@nb.njit(cache=True, fastmath=False)
def run_prog(ops, var, cst, X, stack):
    n = X.shape[0]; sp = 0
    for k in range(ops.shape[0]):
        o = ops[k]
        if o == 8:
            for i in range(n): stack[sp, i] = X[i, var[k]]
            sp += 1
        elif o == 9:
            for i in range(n): stack[sp, i] = cst[k]
            sp += 1
        elif o < 4:
            a = stack[sp - 2]; b = stack[sp - 1]
            if o == 0:
                for i in range(n): a[i] = a[i] + b[i]
            elif o == 1:
                for i in range(n): a[i] = a[i] - b[i]
            elif o == 2:
                for i in range(n): a[i] = a[i] * b[i]
            else:
                for i in range(n): a[i] = 1.0 if abs(b[i]) < 1e-9 else a[i] / b[i]
            sp -= 1
        else:
            a = stack[sp - 1]
            if o == 4:
                for i in range(n): a[i] = np.sin(a[i])
            elif o == 5:
                for i in range(n): a[i] = np.cos(a[i])
            elif o == 6:
                for i in range(n): a[i] = np.exp(min(max(a[i], -50.0), 50.0))
            else:
                for i in range(n): a[i] = 0.0 if abs(a[i]) < 1e-9 else np.log(abs(a[i]))
    return stack[0, 0]


@nb.njit(cache=True)
def run_all(progs, starts, var, cst, X, stack):
    s = 0.0
    for p in range(starts.shape[0] - 1):
        s += run_prog(progs[starts[p]:starts[p + 1]], var[starts[p]:starts[p + 1]], cst[starts[p]:starts[p + 1]], X, stack)
    return s


@nb.njit(cache=True)
def scan(sems, d, mask):
    best, bj = 1e300, -1
    for j in range(sems.shape[0]):
        s = 0.0
        for i in range(sems.shape[1]):
            if mask[i]:
                s += abs(sems[j, i] - d[i])
        if s < best:
            best, bj = s, j
    return bj


def best_of(fn):
    ts = []
    for _ in range(REP):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def measure(problem, gens, seed=1):
    pop, X, y = population(problem, seed, gens)
    n = X.shape[0]
    nodes = sum(G.tree_size(t) for t in pop)            # node evaluations per case
    trees, sems, _ = G.build_library(pop, X)
    L = len(trees)
    rng = np.random.default_rng(0)
    D = [y + rng.normal(0, 0.1, n) for _ in range(200)]  # desired-output vectors
    M = np.isfinite(D[0])
    # python implementation (as used in the paper)
    t_ev = best_of(lambda: [G._ev(t, X) for t in pop])
    t_sc = best_of(lambda: [int(np.argmin(np.abs(sems[:, M] - d[M]).mean(1))) for d in D])
    k_py = (t_sc / (200 * L * n)) / (t_ev / (nodes * n))
    # compiled
    pf = [postfix(t, []) for t in pop]
    starts = np.cumsum([0] + [len(p) for p in pf]).astype(np.int64)
    flat = [x for p in pf for x in p]
    ops = np.array([x[0] for x in flat], np.int64); var = np.array([x[1] for x in flat], np.int64); cst = np.array([x[2] for x in flat])
    stack = np.empty((64, n)); Xc = np.ascontiguousarray(X)
    run_all(ops, starts, var, cst, Xc, stack); scan(sems, D[0], M)   # compile
    t_evc = best_of(lambda: run_all(ops, starts, var, cst, Xc, stack))
    t_scc = best_of(lambda: [scan(sems, d, M) for d in D])
    k_c = (t_scc / (200 * L * n)) / (t_evc / (nodes * n))
    # check the compiled evaluator against the reference on a few programs
    err = max(float(np.nanmax(np.abs(G._ev(pop[i], X) - (lambda s: (run_prog(ops[starts[i]:starts[i + 1]], var[starts[i]:starts[i + 1]], cst[starts[i]:starts[i + 1]], Xc, stack), stack[0].copy())[1])(None)))) for i in range(20))
    return dict(problem=problem, gens=gens, ncases=n, mean_size=nodes / len(pop), lib=L,
                ns_per_node_case_py=1e9 * t_ev / (nodes * n), ns_per_unit_py=1e9 * t_sc / (200 * L * n), kappa_python=k_py,
                ns_per_node_case_c=1e9 * t_evc / (nodes * n), ns_per_unit_c=1e9 * t_scc / (200 * L * n), kappa_compiled=k_c,
                max_abs_diff_compiled_vs_reference=err)


if __name__ == "__main__":
    out = []
    for p in ("F1", "F5", "F8", "F9", "F10"):
        for g in (5, 20):
            r = measure(p, g); out.append(r)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    kp = [r["kappa_python"] for r in out]; kc = [r["kappa_compiled"] for r in out]
    s = dict(runs=out, kappa_python_median=float(np.median(kp)), kappa_python_range=[float(min(kp)), float(max(kp))],
             kappa_compiled_median=float(np.median(kc)), kappa_compiled_range=[float(min(kc)), float(max(kc))])
    print("kappa python median", round(s["kappa_python_median"], 4), "range", np.round(s["kappa_python_range"], 4))
    print("kappa compiled median", round(s["kappa_compiled_median"], 3), "range", np.round(s["kappa_compiled_range"], 3))
    json.dump(s, open(os.path.join(HERE, "kappa_bench.json"), "w"), indent=1)
