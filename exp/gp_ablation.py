# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# The placebo test nobody ran: compute-matched ablation of semantic crossover.
# GP system replicates Uy et al. (GPEM 2011) Table 4 exactly; the crossover
# operator is the only thing that varies across arms:
#   sc      standard subtree crossover
#   sac     reject semantically-equivalent swap (SSD < 1e-4), one retry
#   ssc     accept iff 1e-4 < SSD < 0.4, MaxTrial=12, fallback random
#   placebo identical control flow and evaluation burn as ssc, but accept by
#           a coin flip with probability q (no semantic information used)
#   synt    syntactic band on subtree sizes, burns no evaluations
# Every node executed on every point is charged to one global budget,
# INCLUDING semantic-check evaluations. Held-out test set of 1000 points.
#
# Usage: python gp_ablation.py --problem F5 --arm ssc --seed 1 --budget 15000000

import argparse
import json
import math
import sys
import time

import numpy as np

sys.setrecursionlimit(100000)

# ---------------------------------------------------------------- primitives
def p_div(a, b):
    return np.where(np.abs(b) < 1e-9, 1.0, a / np.where(np.abs(b) < 1e-9, 1.0, b))

def p_log(a):
    return np.where(np.abs(a) < 1e-9, 0.0, np.log(np.abs(np.where(np.abs(a) < 1e-9, 1.0, a))))

def p_exp(a):
    return np.exp(np.clip(a, -50.0, 50.0))

FUNCS = [
    ("add", 2, lambda a, b: a + b),
    ("sub", 2, lambda a, b: a - b),
    ("mul", 2, lambda a, b: a * b),
    ("div", 2, p_div),
    ("sin", 1, lambda a: np.sin(a)),
    ("cos", 1, lambda a: np.cos(a)),
    ("exp", 1, p_exp),
    ("log", 1, p_log),
]
N_FUNCS = len(FUNCS)

# tree = [op_idx, child, ...] for functions; ("x",0) ("x",1) ("c",1.0) terminals


def random_tree(rng, depth, nvars, full):
    if depth <= 0 or (not full and rng.random() < 0.3):
        if rng.random() < 0.75:
            return ("x", int(rng.integers(nvars)))
        return ("c", 1.0)
    f = int(rng.integers(N_FUNCS))
    return [f] + [random_tree(rng, depth - 1, nvars, full) for _ in range(FUNCS[f][1])]


def tree_size(t):
    if isinstance(t, tuple):
        return 1
    return 1 + sum(tree_size(c) for c in t[1:])


def tree_depth(t):
    if isinstance(t, tuple):
        return 1
    return 1 + max(tree_depth(c) for c in t[1:])


def copy_tree(t):
    if isinstance(t, tuple):
        return t
    return [t[0]] + [copy_tree(c) for c in t[1:]]


class Budget:
    def __init__(self, total, free_checks=False):
        self.total = total
        self.used = 0
        self.check_used = 0   # burned inside crossover checks
        self.free_checks = free_checks  # their most charitable accounting

    def charge(self, nodes, npoints, check=False):
        amt = nodes * npoints
        if check:
            self.check_used += amt
            if self.free_checks:
                return
        self.used += amt

    @property
    def exhausted(self):
        return self.used >= self.total


def eval_tree(t, X, budget=None, check=False):
    """X: (npoints, nvars). Returns (npoints,). Charges size*npoints."""
    if budget is not None:
        budget.charge(tree_size(t), X.shape[0], check)
    return _ev(t, X)


def _ev(t, X):
    if isinstance(t, tuple):
        if t[0] == "x":
            return X[:, t[1]]
        return np.full(X.shape[0], t[1])
    f = FUNCS[t[0]]
    args = [_ev(c, X) for c in t[1:]]
    return f[2](*args)


# ------------------------------------------------------- subtree bookkeeping
def collect_nodes(t, out, parent=None, idx=None):
    out.append((t, parent, idx))
    if not isinstance(t, tuple):
        for i, c in enumerate(t[1:], start=1):
            collect_nodes(c, out, t, i)


def random_node(rng, t):
    nodes = []
    collect_nodes(t, nodes)
    return nodes[int(rng.integers(len(nodes)))]


def replace_at(parent, idx, new, root, node):
    """Replace node (located at parent[idx]) with new; returns new root."""
    if parent is None:
        return new
    parent[idx] = new
    return root


# ------------------------------------------------------------- the operators
def ssd(rng, t1, t2, npts, domain, nvars, budget):
    P = rng.uniform(domain[0], domain[1], size=(npts, nvars))
    a = eval_tree(t1, P, budget, check=True)
    b = eval_tree(t2, P, budget, check=True)
    with np.errstate(invalid="ignore"):
        d = np.mean(np.abs(a - b))
    return d if np.isfinite(d) else np.inf


def swap_build(p1, p2, n1, n2):
    """Children from swapping node n1 of p1 with node n2 of p2 (copies)."""
    c1, c2 = copy_tree(p1), copy_tree(p2)
    nodes1, nodes2 = [], []
    collect_nodes(c1, nodes1)
    collect_nodes(c2, nodes2)
    t1, par1, i1 = nodes1[n1]
    t2, par2, i2 = nodes2[n2]
    s1, s2 = copy_tree(t1), copy_tree(t2)
    c1 = replace_at(par1, i1, s2, c1, t1)
    c2 = replace_at(par2, i2, s1, c2, t2)
    return c1, c2


def pick_pair(rng, p1, p2):
    n1 = int(rng.integers(tree_size(p1)))
    n2 = int(rng.integers(tree_size(p2)))
    return n1, n2


def node_at(t, n):
    nodes = []
    collect_nodes(t, nodes)
    return nodes[n][0]


def crossover(arm, rng, p1, p2, cfg, budget, stats):
    npts, domain, nvars = cfg["ncases"], cfg["domain"], cfg["nvars"]
    if arm == "sc":
        n1, n2 = pick_pair(rng, p1, p2)
        return swap_build(p1, p2, n1, n2)
    if arm == "sac":
        n1, n2 = pick_pair(rng, p1, p2)
        d = ssd(rng, node_at(p1, n1), node_at(p2, n2), npts, domain, nvars, budget)
        if d < 1e-4:                      # equivalent: one retry, then swap anyway
            n1, n2 = pick_pair(rng, p1, p2)
        return swap_build(p1, p2, n1, n2)
    if arm == "ssc":
        for _ in range(cfg["max_trial"]):
            n1, n2 = pick_pair(rng, p1, p2)
            stats["trials"] += 1
            d = ssd(rng, node_at(p1, n1), node_at(p2, n2), npts, domain, nvars, budget)
            if 1e-4 < d < 0.4:
                stats["accepts"] += 1
                return swap_build(p1, p2, n1, n2)
        stats["fallbacks"] += 1
        n1, n2 = pick_pair(rng, p1, p2)
        return swap_build(p1, p2, n1, n2)
    if arm == "placebo":
        for _ in range(cfg["max_trial"]):
            n1, n2 = pick_pair(rng, p1, p2)
            stats["trials"] += 1
            # burn the same evaluations as ssc, use none of the information
            ssd(rng, node_at(p1, n1), node_at(p2, n2), npts, domain, nvars, budget)
            if rng.random() < cfg["placebo_q"]:
                stats["accepts"] += 1
                return swap_build(p1, p2, n1, n2)
        stats["fallbacks"] += 1
        n1, n2 = pick_pair(rng, p1, p2)
        return swap_build(p1, p2, n1, n2)
    if arm == "synt":
        for _ in range(cfg["max_trial"]):
            n1, n2 = pick_pair(rng, p1, p2)
            stats["trials"] += 1
            s1 = tree_size(node_at(p1, n1))
            s2 = tree_size(node_at(p2, n2))
            # moderate, non-identical exchange, no evaluation needed
            if s1 != s2 and cfg["synt_lo"] <= s1 + s2 <= cfg["synt_hi"]:
                stats["accepts"] += 1
                return swap_build(p1, p2, n1, n2)
        stats["fallbacks"] += 1
        n1, n2 = pick_pair(rng, p1, p2)
        return swap_build(p1, p2, n1, n2)
    raise ValueError(arm)


# ------------------------------------------- RDO (semantic backpropagation)
# Random Desired Operator (Pawlak, Wieloch, Krawiec, IEEE TEVC 2015), the
# variation operator inside SBP-GP: pick a random node of the parent, invert
# the functions on the path from the root to obtain the semantics that node
# would need for the program to hit the target, and replace the node with the
# library subtree whose semantics is closest to that desired semantics.
# Library = all distinct subtrees (size <= LIB_MAX_SIZE) of the current
# population; their semantics come from the population evaluation and are
# NOT charged (real implementations cache them). The library SEARCH is
# charged: comparing one library entry against the desired vector on N
# points costs N, the same unit as executing one node on N points.
# Arms: rdo (search charged), rdo_free (search not charged), rdo_placebo
# (search charged, but a uniformly random library entry is inserted, so the
# desired semantics, i.e. the target, is never used).
LIB_MAX_SIZE = 30


def node_values(t, X):
    """Preorder list of (node, parent_index, child_pos, value)."""
    out = []

    def rec(n, par, pos):
        i = len(out)
        out.append([n, par, pos, None])
        if isinstance(n, tuple):
            v = X[:, n[1]] if n[0] == "x" else np.full(X.shape[0], n[1])
        else:
            v = FUNCS[n[0]][2](*[rec(c, i, k) for k, c in enumerate(n[1:], start=1)])
        out[i][3] = v
        return v
    with np.errstate(all="ignore"):
        rec(t, None, None)
    return out


def build_library(pop, Xtr):
    """Distinct (by semantics rounded to 6 decimals) subtrees of <= LIB_MAX_SIZE
    nodes in the population, with the number of occurrences of each semantics."""
    seen, trees, sems, counts = {}, [], [], []
    for ind in pop:
        for n, _, _, v in node_values(ind, Xtr):
            if tree_size(n) > LIB_MAX_SIZE or not np.all(np.isfinite(v)):
                continue
            key = tuple(np.round(v, 6))
            if key in seen:
                counts[seen[key]] += 1
                continue
            seen[key] = len(trees); trees.append(n); sems.append(v); counts.append(1)
    return trees, np.array(sems), np.array(counts, float)


def _nearest_branch(base_list, cur):
    """Among base + 2*pi*k for each base, the value closest to cur."""
    best = None
    for b in base_list:
        k = np.round((cur - b) / (2 * np.pi))
        c = b + 2 * np.pi * k
        best = c if best is None else np.where(np.abs(c - cur) < np.abs(best - cur), c, best)
    return best


def invert(fidx, pos, d, vals_children, cur):
    """Desired value of child `pos` given desired output d of the function.
    NaN marks a point where the child's value does not matter or cannot be
    made to work (treated as don't-care in the library search)."""
    name = FUNCS[fidx][0]
    with np.errstate(all="ignore"):
        if name == "add":
            s = vals_children[2 if pos == 1 else 1]; return d - s
        if name == "sub":
            return d + vals_children[2] if pos == 1 else vals_children[1] - d
        if name == "mul":
            s = vals_children[2 if pos == 1 else 1]
            return np.where(np.abs(s) > 1e-9, d / np.where(np.abs(s) > 1e-9, s, 1), np.nan)
        if name == "div":
            if pos == 1:
                return d * vals_children[2]
            return np.where(np.abs(d) > 1e-9, vals_children[1] / np.where(np.abs(d) > 1e-9, d, 1), np.nan)
        if name == "sin":
            a = np.arcsin(np.where(np.abs(d) <= 1, d, np.nan))
            return _nearest_branch([a, np.pi - a], cur)
        if name == "cos":
            a = np.arccos(np.where(np.abs(d) <= 1, d, np.nan))
            return _nearest_branch([a, -a], cur)
        if name == "exp":
            return np.where(d > 0, np.log(np.where(d > 0, d, 1)), np.nan)
        if name == "log":
            return np.where(cur < 0, -1.0, 1.0) * np.exp(np.clip(d, -50, 50))
    raise ValueError(name)


def rdo(rng, parent, Xtr, ytr, lib, budget, mode, stats):
    trees, sems, counts = lib
    nv = node_values(parent, Xtr)
    k = int(rng.integers(len(nv)))
    # path root -> k
    path = [k]
    while nv[path[-1]][1] is not None:
        path.append(nv[path[-1]][1])
    path = path[::-1]
    d = ytr.astype(float).copy()
    for a, b in zip(path[:-1], path[1:]):
        node = nv[a][0]
        kids = {nv[j][2]: nv[j][3] for j in range(a + 1, len(nv)) if nv[j][1] == a}
        d = invert(node[0], nv[b][2], d, kids, nv[b][3])
    budget.charge(len(trees), Xtr.shape[0], check=True)     # library search
    if mode == "placebo":            # uniform over distinct library semantics
        j = int(rng.integers(len(trees)))
    elif mode == "freq":             # placebo weighted by occurrences in the population
        j = int(rng.choice(len(trees), p=counts / counts.sum()))
    else:
        m = np.isfinite(d)
        stats["dontcare"] += float(1 - m.mean())
        if not m.any():
            j = int(rng.integers(len(trees)))
            stats["rdo_fallback"] += 1
        else:
            j = int(np.argmin(np.abs(sems[:, m] - d[m]).mean(1)))
    stats["rdo_calls"] += 1
    stats["ins_size"] += tree_size(trees[j])
    new = copy_tree(trees[j])
    child = copy_tree(parent)
    nodes = []
    collect_nodes(child, nodes)
    t, par, i = nodes[k]
    return replace_at(par, i, new, child, t)


# ------------------------------------------------------------------ problems
DATASETS =["vineyard", "elusage", "rabe", "faculty", "neavote"]
DS_FILES = {
    "vineyard": "192_vineyard", "elusage": "228_elusage",
    "rabe": "663_rabe_266", "faculty": "1096_FacultySalaries",
    "neavote": "523_analcatdata_neavote",
}


def load_dataset(name, seed):
    """PMLB tsv.gz -> 70/30 split by seed. Each feature mapped linearly to
    [-1,1] with the training min and max; target standardized with the
    training mean and standard deviation."""
    import gzip
    import os
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "data", DS_FILES[name] + ".tsv.gz")
    with gzip.open(path, "rt") as f:
        header = f.readline().strip().split("\t")
        rows = np.array([[float(v) for v in l.strip().split("\t")]
                         for l in f if l.strip()])
    X, y = rows[:, :-1], rows[:, -1]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    ntr = int(0.7 * len(y))
    tr, te = idx[:ntr], idx[ntr:]
    lo, hi = X[tr].min(0), X[tr].max(0)
    span = np.where(hi - lo < 1e-12, 1.0, hi - lo)
    Xs = 2 * (X - lo) / span - 1
    mu, sd = y[tr].mean(), max(y[tr].std(), 1e-12)
    ys = (y - mu) / sd
    return Xs[tr], ys[tr], Xs[te], ys[te]


PROBLEMS = {
    "F1":  (lambda x: x[:, 0] ** 3 + x[:, 0] ** 2 + x[:, 0], 1, (-1, 1), 20),
    "F2":  (lambda x: x[:, 0] ** 4 + x[:, 0] ** 3 + x[:, 0] ** 2 + x[:, 0], 1, (-1, 1), 20),
    "F3":  (lambda x: sum(x[:, 0] ** k for k in range(1, 6)), 1, (-1, 1), 20),
    "F4":  (lambda x: sum(x[:, 0] ** k for k in range(1, 7)), 1, (-1, 1), 20),
    "F5":  (lambda x: np.sin(x[:, 0] ** 2) * np.cos(x[:, 0]) - 1, 1, (-1, 1), 20),
    "F6":  (lambda x: np.sin(x[:, 0]) + np.sin(x[:, 0] + x[:, 0] ** 2), 1, (-1, 1), 20),
    "F7":  (lambda x: np.log(x[:, 0] + 1) + np.log(x[:, 0] ** 2 + 1), 1, (0, 2), 20),
    "F8":  (lambda x: np.sqrt(x[:, 0]), 1, (0, 4), 20),
    "F9":  (lambda x: np.sin(x[:, 0]) + np.sin(x[:, 1] ** 2), 2, (-1, 1), 100),
    "F10": (lambda x: 2 * np.sin(x[:, 0]) * np.cos(x[:, 1]), 2, (-1, 1), 100),
}


def fitness(ind, Xtr, ytr, budget):
    out = eval_tree(ind, Xtr, budget)
    with np.errstate(invalid="ignore"):
        err = np.abs(out - ytr)
    if not np.all(np.isfinite(err)):
        return 1e10, 0
    return float(np.sum(err)), int(np.sum(err < 0.01))


def run(args):
    rng = np.random.default_rng(args.seed)
    if args.problem in DATASETS:
        Xtr, ytr, Xte, yte = load_dataset(args.problem, args.seed)
        nvars, domain, ncases = Xtr.shape[1], (-1, 1), Xtr.shape[0]
    else:
        f, nvars, domain, ncases = PROBLEMS[args.problem]
        Xtr = rng.uniform(domain[0], domain[1], size=(ncases, nvars))
        ytr = f(Xtr)
        if args.noise > 0:   # additive Gaussian noise on TRAINING targets only
            ytr = ytr + rng.normal(0, args.noise * ytr.std(), size=ytr.shape)
        Xte = rng.uniform(domain[0], domain[1], size=(1000, nvars))
        yte = f(Xte)         # noiseless test targets

    arm = args.arm
    # rdo arms: the node-eval budget never includes the library search; the
    # search cost is logged per generation so any per-comparison price kappa
    # can be applied afterwards (kappa = 0 is the free accounting).
    free = arm in ("ssc_free", "rdo", "rdo_free", "rdo_placebo", "rdo_shuf", "rdo_freq")
    if arm == "ssc_free":
        arm = "ssc"
    rdo_mode = {"rdo": "rdo", "rdo_free": "rdo", "rdo_placebo": "placebo",
                "rdo_shuf": "rdo", "rdo_freq": "freq"}.get(arm)
    # rdo_shuf: the full RDO search (backpropagation + argmin) against desired
    # outputs computed from a fixed random permutation of the training targets,
    # so the target's values are kept and their alignment with the inputs destroyed
    y_des = ytr
    if arm == "rdo_shuf":
        y_des = ytr[np.random.default_rng([args.seed, 777]).permutation(len(ytr))]
    cfg = dict(ncases=ncases, domain=domain, nvars=nvars, max_trial=12,
               placebo_q=args.placebo_q, synt_lo=args.synt_lo, synt_hi=args.synt_hi)
    budget = Budget(args.budget, free_checks=free)
    stats = {"trials": 0, "accepts": 0, "fallbacks": 0, "events": 0,
             "rdo_calls": 0, "rdo_fallback": 0, "dontcare": 0.0, "ins_size": 0}

    # ramped half-and-half, depths 2..6
    pop = []
    for i in range(args.pop):
        d = 2 + (i % 5)
        pop.append(random_tree(rng, d, nvars, full=(i % 2 == 0)))
    fits = [fitness(ind, Xtr, ytr, budget) for ind in pop]
    lib = build_library(pop, Xtr) if rdo_mode else None

    best, best_fit, best_hits = None, np.inf, 0
    traj = []
    gen, t0 = 0, time.time()
    success_at = None
    while not budget.exhausted:
        newpop = []
        while len(newpop) < args.pop and not budget.exhausted:
            def tourn():
                idx = rng.integers(len(pop), size=3)
                return min(idx, key=lambda i: fits[i][0])
            a, b = tourn(), tourn()
            if rng.random() < 0.9:
                stats["events"] += 1
                if rdo_mode:
                    c1 = rdo(rng, pop[a], Xtr, y_des, lib, budget, rdo_mode, stats)
                    c2 = rdo(rng, pop[b], Xtr, y_des, lib, budget, rdo_mode, stats)
                else:
                    c1, c2 = crossover(arm, rng, pop[a], pop[b], cfg, budget, stats)
            else:
                c1, c2 = copy_tree(pop[a]), copy_tree(pop[b])
            out = []
            for c, par_idx in ((c1, a), (c2, b)):
                if rng.random() < 0.05:
                    nodes = []
                    collect_nodes(c, nodes)
                    n = int(rng.integers(len(nodes)))
                    t, par, i = nodes[n]
                    c = replace_at(par, i, random_tree(rng, 5, nvars, False), c, t)
                if tree_depth(c) > 15:
                    c = copy_tree(pop[par_idx])
                out.append(c)
            newpop.extend(out)
        pop = newpop[:args.pop]
        fits = [fitness(ind, Xtr, ytr, budget) for ind in pop]
        if rdo_mode:
            lib = build_library(pop, Xtr)
        for ind, (fv, hits) in zip(pop, fits):
            if fv < best_fit:
                best, best_fit, best_hits = copy_tree(ind), fv, hits
        if args.traj:
            with np.errstate(all="ignore"):
                o = _ev(best, Xte)
            r2g = float(1 - np.sum((o - yte) ** 2) / np.sum((yte - yte.mean()) ** 2)) if np.all(np.isfinite(o)) else None
            traj.append([budget.used, budget.check_used, round(time.time() - t0, 3), round(best_fit, 5), best_hits,
                         None if r2g is None else round(r2g, 5)])
        if best_hits == ncases and success_at is None:
            success_at = budget.used
            break
        gen += 1

    te_out = _ev(best, Xte)  # measurement, not charged
    if np.all(np.isfinite(te_out)):
        rmse = float(np.sqrt(np.mean((te_out - yte) ** 2)))
        ss = float(np.sum((yte - yte.mean()) ** 2))
        r2 = float(1 - np.sum((te_out - yte) ** 2) / ss)
    else:
        rmse, r2 = float("inf"), -float("inf")

    acc = stats["accepts"] / max(stats["trials"], 1)
    rec = dict(problem=args.problem, arm=args.arm, seed=args.seed,
               success=int(success_at is not None), success_at=success_at,
               best_fit=round(best_fit, 4), hits=best_hits, ncases=ncases,
               test_rmse=round(rmse, 5), test_r2=round(r2, 5),
               gens=gen, wall=round(time.time() - t0, 2),
               used=budget.used,
               check_frac=round(budget.check_used /
                                max(budget.used + (budget.check_used if free else 0), 1), 4),
               accept_rate=round(acc, 4), fallback=stats["fallbacks"],
               events=stats["events"],
               event_accept=round(1 - stats["fallbacks"] / max(stats["events"], 1), 4),
               best_size=tree_size(best), noise=args.noise,
               rdo_calls=stats["rdo_calls"], rdo_fallback=stats["rdo_fallback"],
               dontcare=round(stats["dontcare"] / max(stats["rdo_calls"], 1), 4),
               ins_size=round(stats["ins_size"] / max(stats["rdo_calls"], 1), 2),
               lib_size=(len(lib[0]) if lib else 0), check_used=budget.check_used)
    if args.traj:
        rec["traj"] = traj
    print("RESULT " + json.dumps(rec), flush=True)
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", default="F5",
                    choices=list(PROBLEMS) + DATASETS)
    ap.add_argument("--arm", default="ssc",
                    choices=["sc", "sac", "ssc", "ssc_free", "placebo", "synt",
                             "rdo", "rdo_free", "rdo_placebo"])
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--traj", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--budget", type=int, default=15_000_000)
    ap.add_argument("--pop", type=int, default=500)
    ap.add_argument("--placebo_q", type=float, default=0.35)
    ap.add_argument("--synt_lo", type=int, default=4)
    ap.add_argument("--synt_hi", type=int, default=30)
    run(ap.parse_args())
