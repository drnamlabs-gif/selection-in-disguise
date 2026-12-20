# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# Statistics for the revised manuscript (GPEM R1).
# Per problem: Fisher's exact test on success counts, Mann-Whitney U on
# held-out R2 (winsorised at -1), Holm correction over the problems of a
# suite. Problem-wide: Wilcoxon signed-rank test over problems on the paired
# per-problem statistic, Friedman test over all arms, and a logistic
# regression of success on arm with problem fixed effects (likelihood-ratio
# test and odds ratio vs sc).
import json, glob, sys, os
import numpy as np
from scipy import stats as st
import statsmodels.formula.api as smf
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NG = [f"F{i}" for i in range(1, 11)]
DS = ["neavote", "faculty", "rabe", "vineyard", "elusage"]
ARMS = ["sc", "sac", "ssc", "ssc_free", "placebo", "synt"]


def load(prefix):
    rows = []
    for s in ("stage1", "stage2", "stage3"):
        f = os.path.join(HERE, f"{prefix}_{s}.jsonl")
        if os.path.exists(f):
            rows += [json.loads(l) for l in open(f)]
    rows = [r for r in rows if "error" not in r]
    for r in rows:
        r["test_r2"] = max(r["test_r2"], -1.0) if r.get("test_r2") is not None and np.isfinite(r["test_r2"]) else -1.0
    return pd.DataFrame(rows)


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def per_problem(df, probs, a, b, key):
    out = []
    for p in probs:
        x = df[(df.problem == p) & (df.arm == a)][key].values; y = df[(df.problem == p) & (df.arm == b)][key].values
        if key == "success":
            pv = st.fisher_exact([[x.sum(), len(x) - x.sum()], [y.sum(), len(y) - y.sum()]])[1]; eff = x.mean() - y.mean()
        else:
            pv = st.mannwhitneyu(x, y, alternative="two-sided").pvalue; eff = np.median(x) - np.median(y)
        out.append((p, eff, pv))
    adj = holm([o[2] for o in out])
    return [(p, e, pv, pa) for (p, e, pv), pa in zip(out, adj)]


def problem_wide(df, probs, arms, key):
    stat = (lambda v: v.mean()) if key == "success" else (lambda v: np.median(v))
    M = np.array([[stat(df[(df.problem == p) & (df.arm == a)][key].values) for a in arms] for p in probs])
    fr = st.friedmanchisquare(*M.T)
    w = {}
    for j, a in enumerate(arms):
        if a == "sc": continue
        d = M[:, j] - M[:, arms.index("sc")]
        w[a] = (float(d.mean()), float(st.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0)
    return M, fr, w


def logit(df, arms):
    d = df[df.arm.isin(arms)].copy(); d["arm"] = pd.Categorical(d.arm, categories=arms)
    full = smf.logit("success ~ C(arm, Treatment('sc')) + C(problem)", d).fit(disp=0)
    red = smf.logit("success ~ C(problem)", d).fit(disp=0)
    lr = 2 * (full.llf - red.llf); p = st.chi2.sf(lr, len(arms) - 1)
    ors = {a: (float(np.exp(full.params[f"C(arm, Treatment('sc'))[T.{a}]"])), float(full.pvalues[f"C(arm, Treatment('sc'))[T.{a}]"])) for a in arms if a != "sc"}
    return lr, p, ors


if __name__ == "__main__":
    R = {}
    ng = load("grid"); ds = load("ds_grid")
    print("== Nguyen success table"); 
    for p in NG: print(p, [round(ng[(ng.problem == p) & (ng.arm == a)].success.mean(), 2) for a in ARMS])
    print("== Nguyen median test R2"); 
    for p in NG: print(p, [round(float(np.median(ng[(ng.problem == p) & (ng.arm == a)].test_r2)), 4) for a in ARMS])
    print("pooled mean of per-problem median R2", [round(float(np.mean([np.median(ng[(ng.problem == p) & (ng.arm == a)].test_r2) for p in NG])), 4) for a in ARMS])
    for key in ("success", "test_r2"):
        M, fr, w = problem_wide(ng, NG, ARMS, key)
        print(f"== problem-wide Nguyen {key}: Friedman chi2={fr.statistic:.2f} p={fr.pvalue:.3g}; Wilcoxon vs sc:", {a: (round(m, 4), round(p, 4)) for a, (m, p) in w.items()})
        R[f"ng_{key}"] = dict(friedman=[fr.statistic, fr.pvalue], wilcoxon=w)
    lr, p, ors = logit(ng, ARMS)
    print(f"== logistic (problem FE) Nguyen: LR={lr:.1f} p={p:.3g}", {a: (round(o, 2), round(pp, 4)) for a, (o, pp) in ors.items()})
    R["ng_logit"] = dict(lr=lr, p=p, ors=ors)
    lr2, p2, ors2 = logit(ng, ["sc", "ssc", "placebo"])
    d = ng[ng.arm.isin(["ssc", "placebo"])].copy(); d["arm"] = pd.Categorical(d.arm, categories=["placebo", "ssc"])
    f = smf.logit("success ~ C(arm) + C(problem)", d).fit(disp=0)
    print("== logistic ssc vs placebo (problem FE): OR", round(float(np.exp(f.params["C(arm)[T.ssc]"])), 2), "p", f.pvalues["C(arm)[T.ssc]"])
    R["ng_ssc_vs_placebo_logit"] = [float(np.exp(f.params["C(arm)[T.ssc]"])), float(f.pvalues["C(arm)[T.ssc]"])]
    for a, b, key in (("ssc", "placebo", "success"), ("ssc", "placebo", "test_r2"), ("ssc", "sc", "test_r2"), ("ssc", "sc", "success"), ("ssc_free", "sc", "success")):
        res = per_problem(ng, NG, a, b, key)
        print(f"== per-problem {a} vs {b} [{key}] (effect, p, p_holm):", [(p, round(e, 4), f"{pv:.2g}", f"{pa:.2g}") for p, e, pv, pa in res])
        R[f"pp_{a}_{b}_{key}"] = res
    print("== PMLB median test R2")
    for p in DS: print(p, [round(float(np.median(ds[(ds.problem == p) & (ds.arm == a)].test_r2)), 3) for a in ARMS])
    M, fr, w = problem_wide(ds, DS, ARMS, "test_r2")
    print(f"== problem-wide PMLB test_r2: Friedman chi2={fr.statistic:.2f} p={fr.pvalue:.3g}; Wilcoxon vs sc:", {a: (round(m, 4), round(p, 4)) for a, (m, p) in w.items()})
    for a in ("ssc", "ssc_free", "placebo"):
        res = per_problem(ds, DS, a, "sc", "test_r2")
        print(f"== PMLB per-dataset {a} vs sc:", [(p, round(e, 4), f"{pv:.2g}", f"{pa:.2g}") for p, e, pv, pa in res])
        R[f"ds_{a}_sc"] = res
    R["ds_wilcoxon"] = w; R["ds_friedman"] = [fr.statistic, fr.pvalue]
    wall = {a: float(ng[ng.arm == a].wall.mean()) for a in ARMS}; print("wall", wall); R["wall"] = wall
    json.dump(R, open(os.path.join(HERE, "analysis_rev.json"), "w"), indent=1, default=float)
