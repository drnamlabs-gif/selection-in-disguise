# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# Revision grids RA (Nguyen), RB (PMLB), RC (noise). RDO results are read at a
# price kappa per library unit by truncating each run's trajectory where
# node evaluations + kappa * library units reach the 15e6 budget.
import json, glob, os, sys
import numpy as np, pandas as pd
from scipy import stats as st
from scipy.stats import page_trend_test
import statsmodels.formula.api as smf

HERE = os.path.dirname(os.path.abspath(__file__))
B = 15_000_000
KAPPAS = [0, 0.001, 0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 0.6, 0.7, 1]
NG = [f"F{i}" for i in range(1, 11)]
DS = ["neavote", "faculty", "rabe", "vineyard", "elusage"]


def load():
    rows = []
    for f in glob.glob(os.path.join(HERE, "rev", "*.jsonl")):
        rows += [json.loads(l) for l in open(f)]
    return [r for r in rows if "error" not in r]


def at_kappa(r, k):
    """(success, test_r2, frac of budget spent on library) at price k."""
    tr = r["traj"]; ok = [t for t in tr if t[0] + k * t[1] <= B]
    if not ok:
        return 0, -1.0, 0.0
    last = ok[-1]; n = r["ncases"]
    succ = int(any(t[4] >= n for t in ok))
    r2 = max(last[5], -1.0) if last[5] is not None and np.isfinite(last[5]) else -1.0
    return succ, r2, (k * last[1]) / (last[0] + k * last[1]) if last[0] + k * last[1] > 0 else 0.0


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); adj[j] = min(1, run)
    return adj


def frame(rows, grid, k):
    out = []
    for r in rows:
        if r["grid"] != grid: continue
        s, r2, lf = at_kappa(r, k) if r.get("traj") else (r["success"], max(r["test_r2"] if r["test_r2"] is not None and np.isfinite(r["test_r2"]) else -1, -1), 0)
        out.append(dict(problem=r["problem"], arm=r["arm"], seed=r["seed"], noise=r["noise"], success=s, test_r2=r2, libfrac=lf, wall=r["wall"], lib=r["lib_size"]))
    return pd.DataFrame(out)


def compare(df, probs, a, b, key):
    stat = np.mean if key == "success" else np.median
    pp = []
    for p in probs:
        x = df[(df.problem == p) & (df.arm == a)][key].values; y = df[(df.problem == p) & (df.arm == b)][key].values
        pv = st.fisher_exact([[x.sum(), len(x) - x.sum()], [y.sum(), len(y) - y.sum()]])[1] if key == "success" else st.mannwhitneyu(x, y).pvalue
        pp.append((p, stat(x) - stat(y), pv))
    adj = holm([q[2] for q in pp])
    d = np.array([q[1] for q in pp])
    w = st.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    return dict(mean_diff=float(d.mean()), wilcoxon_p=float(w),
                n_sig_pos=int(sum((q[1] > 0) and (pa < .05) for q, pa in zip(pp, adj))),
                n_sig_neg=int(sum((q[1] < 0) and (pa < .05) for q, pa in zip(pp, adj))),
                per=[(q[0], round(float(q[1]), 4), float(pa)) for q, pa in zip(pp, adj)])


def logit_or(df, a, b):
    d = df[df.arm.isin([a, b])].copy(); d["t"] = (d.arm == a).astype(int)
    if d.groupby("problem").success.sum().min() == 0:
        d = d[d.problem.isin(d.groupby("problem").success.sum().pipe(lambda s: s[s > 0]).index)]
    f = smf.logit("success ~ t + C(problem)", d).fit(disp=0)
    return float(np.exp(f.params["t"])), float(f.pvalues["t"])


if __name__ == "__main__":
    rows = load(); R = {}
    print("== RA Nguyen: success / median test R2 per arm, kappa sweep")
    for k in KAPPAS:
        df = frame(rows, "RA", k); R[f"RA_{k}"] = {}
        tab = {a: [round(df[(df.problem == p) & (df.arm == a)].success.mean(), 2) for p in NG] for a in ("sc", "rdo", "rdo_placebo")}
        r2 = {a: [round(float(np.median(df[(df.problem == p) & (df.arm == a)].test_r2)), 4) for p in NG] for a in ("sc", "rdo", "rdo_placebo")}
        lf = df[df.arm == "rdo"].libfrac.mean()
        print(f"-- kappa={k}  mean lib share of spend (rdo)={lf:.3f}")
        for a in tab: print(f"  {a:12s} succ {tab[a]} mean={np.mean(tab[a]):.3f}")
        for a in r2: print(f"  {a:12s} R2   {r2[a]} mean={np.mean(r2[a]):.4f}")
        for a, b in (("rdo", "sc"), ("rdo", "rdo_placebo"), ("rdo_placebo", "sc")):
            for key in ("success", "test_r2"):
                c = compare(df, NG, a, b, key); R[f"RA_{k}"][f"{a}-{b}-{key}"] = c
                print(f"  {a}-{b} [{key}] meandiff={c['mean_diff']:+.4f} Wilcoxon p={c['wilcoxon_p']:.3g} sig+={c['n_sig_pos']} sig-={c['n_sig_neg']}")
            try:
                o, p = logit_or(df, a, b); R[f"RA_{k}"][f"{a}-{b}-OR"] = (o, p); print(f"  {a}-{b} OR={o:.2f} p={p:.3g}")
            except Exception as e:
                print("  logit failed", e)
        R[f"RA_{k}"]["tab"] = tab; R[f"RA_{k}"]["r2"] = r2; R[f"RA_{k}"]["libfrac"] = float(lf)
    df0 = frame(rows, "RA", 0)
    print("wall RA", df0.groupby("arm").wall.mean().round(2).to_dict(), "lib size", df0[df0.arm == "rdo"].lib.mean())
    R["RA_wall"] = df0.groupby("arm").wall.mean().to_dict()
    # measured price of one library unit: wall time regressed through the origin on
    # (node evaluations, library units) over every run of the grid
    R["kappa_measured"] = {}
    for g in ("RA", "RB"):
        d = np.array([(r["traj"][-1][0], r["traj"][-1][1], r["wall"]) for r in rows if r["grid"] == g and r.get("traj")], float)
        c = np.linalg.lstsq(d[:, :2], d[:, 2], rcond=None)[0]
        ci = np.linalg.lstsq(np.c_[np.ones(len(d)), d[:, :2]], d[:, 2], rcond=None)[0]
        R["kappa_measured"][g] = dict(through_origin=float(c[1] / c[0]), with_intercept=float(ci[2] / ci[1]), n=len(d))
        print(f"measured kappa {g}: {c[1] / c[0]:.4f} (through origin), {ci[2] / ci[1]:.4f} (with intercept), n={len(d)}")
    print("\n== RB PMLB median test R2, kappa sweep")
    for k in KAPPAS:
        df = frame(rows, "RB", k); R[f"RB_{k}"] = {}
        r2 = {a: [round(float(np.median(df[(df.problem == p) & (df.arm == a)].test_r2)), 3) for p in DS] for a in ("sc", "rdo", "rdo_placebo")}
        print(f"-- kappa={k}"); [print(f"  {a:12s} {r2[a]}") for a in r2]
        for a, b in (("rdo", "sc"), ("rdo", "rdo_placebo")):
            c = compare(df, DS, a, b, "test_r2"); R[f"RB_{k}"][f"{a}-{b}"] = c
            print(f"  {a}-{b} meandiff={c['mean_diff']:+.4f} Wilcoxon p={c['wilcoxon_p']:.3g} sig+={c['n_sig_pos']} sig-={c['n_sig_neg']} per={c['per']}")
        R[f"RB_{k}"]["r2"] = r2
    print("wall RB", frame(rows, "RB", 0).groupby("arm").wall.mean().round(2).to_dict())
    print("\n== RC noise (RDO at kappa=0: library uncharged)")
    rc = frame(rows, "RC", 0)
    ng = pd.DataFrame([json.loads(l) for s in ("stage1", "stage2", "stage3") for l in open(os.path.join(HERE, f"grid_{s}.jsonl"))])
    ng = ng[ng.arm.isin(["sc", "ssc", "ssc_free", "placebo"])][["problem", "arm", "seed", "success", "test_r2"]].assign(noise=0.0)
    ng["test_r2"] = ng.test_r2.clip(lower=-1)
    ra0 = df0[["problem", "arm", "seed", "success", "test_r2"]].assign(noise=0.0)
    allc = pd.concat([ng, ra0[ra0.arm != "sc"], rc[["problem", "arm", "seed", "success", "test_r2", "noise"]]])
    R["RC"] = {}
    for nz in (0.0, 0.01, 0.05, 0.10):
        d = allc[allc.noise == nz]; R["RC"][nz] = {}
        print(f"-- noise={nz}  n={len(d)}")
        for a in ("ssc", "ssc_free", "placebo", "rdo", "rdo_placebo"):
            if a not in set(d.arm): continue
            c = compare(d, NG, a, "sc", "test_r2"); cs = compare(d, NG, a, "sc", "success")
            R["RC"][nz][a] = dict(r2=c, succ=cs)
            print(f"  {a:12s}-sc R2 meandiff={c['mean_diff']:+.4f} p={c['wilcoxon_p']:.3g} sig+={c['n_sig_pos']} sig-={c['n_sig_neg']} | succ meandiff={cs['mean_diff']:+.3f} p={cs['wilcoxon_p']:.3g}")
        print("   mean succ:", d.groupby("arm").success.mean().round(3).to_dict())
        print("   mean of median R2:", {a: round(float(np.mean([np.median(d[(d.problem == p) & (d.arm == a)].test_r2) for p in NG])), 4) for a in sorted(set(d.arm))})
    # H4 / H5d trend test: Page's L over noise levels 0 < 0.01 < 0.05 < 0.10, problems as blocks,
    # alternative = the per-problem difference in median R2 against sc decreases with noise
    R["RC_trend"] = {}
    lv = (0.0, 0.01, 0.05, 0.10)
    for a in ("ssc", "ssc_free", "placebo", "rdo"):
        M = np.array([[q[1] for q in R["RC"][nz][a]["r2"]["per"]] for nz in lv]).T
        p = float(page_trend_test(M[:, ::-1]).pvalue); R["RC_trend"][a] = p
        print(f"  Page trend (decreasing with noise) {a}: p={p:.3g}")
    R["RC_success"] = {str(nz): allc[allc.noise == nz].groupby("arm").success.mean().to_dict() for nz in lv}
    json.dump(R, open(os.path.join(HERE, "analysis_rdo.json"), "w"), indent=1, default=float)
