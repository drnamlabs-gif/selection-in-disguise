# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# Supplementary statistics added later in the revision:
#  - odds ratios against sc with 95% confidence intervals (logistic, problem effects)
#  - pooled per-run median regression of held-out R2 on arm with dataset effects (PMLB),
#    with 95% confidence intervals, for the first-round arms and for rdo at several prices
#  - per-problem success under training noise, against the size of the noise
#  - program sizes, inserted subtree sizes, don't-care fractions, wall-time ratios
#  - the added rdo controls (rdo_shuf, rdo_freq) once their runs exist (rev2/)
import json, os, glob
import numpy as np, pandas as pd
from scipy import stats as st
import statsmodels.formula.api as smf
import analyze_rev as AR
import analyze_rdo as AD
import gp_ablation as G

HERE = os.path.dirname(os.path.abspath(__file__))
NG, DS = AD.NG, AD.DS
R = {}


def or_ci(df, arms):
    d = df[df.arm.isin(arms)].copy(); d["arm"] = pd.Categorical(d.arm, categories=arms)
    if d.groupby("problem").success.sum().min() == 0:
        d = d[d.problem.isin(d.groupby("problem").success.sum().pipe(lambda s: s[s > 0]).index)]
    f = smf.logit("success ~ C(arm, Treatment('sc')) + C(problem)", d).fit(disp=0)
    out = {}
    for a in arms[1:]:
        k = f"C(arm, Treatment('sc'))[T.{a}]"; lo, hi = f.conf_int().loc[k]
        out[a] = dict(OR=float(np.exp(f.params[k])), lo=float(np.exp(lo)), hi=float(np.exp(hi)), p=float(f.pvalues[k]))
    return out


def medreg(df, arms):
    """Median regression of per-run held-out R2 on arm + dataset (pooled over datasets)."""
    d = df[df.arm.isin(arms)].copy(); d["arm"] = pd.Categorical(d.arm, categories=arms)
    f = smf.quantreg("test_r2 ~ C(arm, Treatment('sc')) + C(problem)", d).fit(q=0.5, max_iter=5000)
    out = {}
    for a in arms[1:]:
        k = f"C(arm, Treatment('sc'))[T.{a}]"; lo, hi = f.conf_int().loc[k]
        out[a] = dict(diff=float(f.params[k]), lo=float(lo), hi=float(hi), p=float(f.pvalues[k]))
    return out


def show(title, d, fmt="{:+.4f}"):
    print(title)
    for a, v in d.items():
        print("  ", a, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items()})


if __name__ == "__main__":
    ng = AR.load("grid"); ds = AR.load("ds_grid")
    R["H1_or"] = or_ci(ng, ["sc", "sac", "ssc", "ssc_free", "placebo", "synt"]); show("== Nguyen success: OR vs sc, 95% CI", R["H1_or"])
    R["H3_medreg"] = medreg(ds, ["sc", "sac", "ssc", "ssc_free", "placebo", "synt"]); show("== PMLB median regression vs sc (dataset effects)", R["H3_medreg"])

    rows = AD.load()
    R["H5c_medreg"] = {}
    for k in (0, 0.1, 0.2, 0.3):
        df = AD.frame(rows, "RB", k)
        R["H5c_medreg"][str(k)] = medreg(df, ["sc", "rdo", "rdo_placebo"]); show(f"== PMLB rdo median regression vs sc, kappa={k}", R["H5c_medreg"][str(k)])
    R["H5_or"] = {}
    for k in (0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1):
        df = AD.frame(rows, "RA", k)
        R["H5_or"][str(k)] = or_ci(df, ["sc", "rdo", "rdo_placebo"]); show(f"== Nguyen rdo OR vs sc, kappa={k}", R["H5_or"][str(k)])
    # Friedman across sc, rdo, rdo_placebo (success, Nguyen; median R2, PMLB) at kappa 0
    a0 = AD.frame(rows, "RA", 0); b0 = AD.frame(rows, "RB", 0)
    M = np.array([[a0[(a0.problem == p) & (a0.arm == a)].success.mean() for a in ("sc", "rdo", "rdo_placebo")] for p in NG])
    Mb = np.array([[np.median(b0[(b0.problem == p) & (b0.arm == a)].test_r2) for a in ("sc", "rdo", "rdo_placebo")] for p in DS])
    R["rdo_friedman"] = dict(nguyen=list(map(float, st.friedmanchisquare(*M.T))), pmlb=list(map(float, st.friedmanchisquare(*Mb.T))))
    print("== Friedman sc/rdo/rdo_placebo kappa 0:", R["rdo_friedman"])

    # noise: per-problem success at noise 0.01, and noise sd against the 0.01 hit threshold
    rc = AD.frame(rows, "RC", 0)
    R["noise_success"] = {}
    print("== noise 0.01: per-problem success (sc, rdo), noise sd, P(true function hits every case)")
    for p in NG:
        f, nv, dom, n = G.PROBLEMS[p]
        sds = [];
        for s in range(1, 101):
            rng = np.random.default_rng(s); X = rng.uniform(dom[0], dom[1], size=(n, nv)); sds.append(f(X).std())
        nsd = 0.01 * float(np.mean(sds))
        p_true = float((2 * st.norm.cdf(0.01 / nsd) - 1) ** n)
        d = rc[(rc.noise == 0.01) & (rc.problem == p)]
        r = dict(noise_sd=nsd, p_true_all_hits=p_true, sc=float(d[d.arm == "sc"].success.mean()), rdo=float(d[d.arm == "rdo"].success.mean()))
        R["noise_success"][p] = r; print("  ", p, {k: round(v, 4) for k, v in r.items()})

    # sizes and fractions
    raw = pd.DataFrame([{k: r.get(k) for k in ("grid", "problem", "arm", "best_size", "dontcare", "wall", "noise")} for r in rows])
    R["sizes"] = {g: raw[raw.grid == g].groupby("arm").best_size.median().to_dict() for g in ("RA", "RB")}
    R["dontcare"] = {g: float(raw[(raw.grid == g) & (raw.arm == "rdo")].dontcare.mean()) for g in ("RA", "RB")}
    R["wall"] = {g: dict(mean=raw[raw.grid == g].groupby("arm").wall.mean().to_dict(), median=raw[raw.grid == g].groupby("arm").wall.median().to_dict()) for g in ("RA", "RB")}
    print("== median best-program size", R["sizes"]); print("== rdo don't-care fraction", R["dontcare"]); print("== wall", R["wall"])
    ngs = ng.groupby("arm").best_size.median().to_dict(); dss = ds.groupby("arm").best_size.median().to_dict()
    R["sizes_round1"] = dict(nguyen=ngs, pmlb=dss); print("== round-1 median sizes", R["sizes_round1"])

    # round-2 controls
    r2 = []
    for f in glob.glob(os.path.join(HERE, "rev2", "*.jsonl")):
        r2 += [json.loads(l) for l in open(f)]
    r2 = [r for r in r2 if "error" not in r]
    if r2:
        allr = rows + r2
        R["r2"] = {}
        for k in (0, 0.2, 0.3, 1):
            a = AD.frame(allr, "RA", k); d = AD.frame(allr, "RD", k); A = pd.concat([a, d])
            b = AD.frame(allr, "RB", k); e = AD.frame(allr, "RE", k); B = pd.concat([b, e])
            arms = ("sc", "rdo", "rdo_placebo", "rdo_freq", "rdo_shuf")
            tab = {x: [round(A[(A.problem == p) & (A.arm == x)].success.mean(), 2) for p in NG] for x in arms}
            r2tab = {x: [round(float(np.median(A[(A.problem == p) & (A.arm == x)].test_r2)), 4) for p in NG] for x in arms}
            btab = {x: [round(float(np.median(B[(B.problem == p) & (B.arm == x)].test_r2)), 3) for p in DS] for x in arms}
            cmp = {}
            for x in ("rdo_freq", "rdo_shuf"):
                cmp[f"rdo-{x}-success"] = AD.compare(A, NG, "rdo", x, "success")
                cmp[f"rdo-{x}-test_r2"] = AD.compare(A, NG, "rdo", x, "test_r2")
                cmp[f"{x}-sc-success"] = AD.compare(A, NG, x, "sc", "success")
                cmp[f"rdo-{x}-pmlb"] = AD.compare(B, DS, "rdo", x, "test_r2")
                cmp[f"{x}-sc-pmlb"] = AD.compare(B, DS, x, "sc", "test_r2")
            R["r2"][str(k)] = dict(tab=tab, r2=r2tab, pmlb=btab, cmp=cmp, medreg=medreg(B, list(arms)))
            print(f"== round-2 controls kappa={k}")
            for x in arms: print(f"   {x:12s} succ {tab[x]} mean={np.mean(tab[x]):.3f} | pmlb {btab[x]}")
            for c, v in cmp.items(): print(f"   {c}: mean={v['mean_diff']:+.4f} W p={v['wilcoxon_p']:.3g} +{v['n_sig_pos']} -{v['n_sig_neg']}")
        raw2 = pd.DataFrame([{k: r.get(k) for k in ("grid", "problem", "arm", "ins_size", "best_size", "noise")} for r in r2])
        R["ins_size"] = raw2.groupby(["grid", "arm"]).ins_size.mean().to_dict()
        R["ins_size"] = {f"{g}/{a}": float(v) for (g, a), v in R["ins_size"].items()}
        print("== mean inserted subtree size", R["ins_size"])
        # H5d at kappa > 0 (RF = RC rdo with trajectories); compare with RC sc
        R["H5d_kappa"] = {}
        for k in (0, 0.2, 0.3):
            f_ = AD.frame(allr, "RF", k); s_ = rc[rc.arm == "sc"]
            for nz in (0.01, 0.05, 0.10):
                X = pd.concat([f_[f_.noise == nz], s_[s_.noise == nz]])
                c = AD.compare(X, NG, "rdo", "sc", "test_r2"); R["H5d_kappa"][f"{k}/{nz}"] = c
                print(f"   H5d kappa={k} noise={nz}: mean={c['mean_diff']:+.4f} W p={c['wilcoxon_p']:.3g} +{c['n_sig_pos']} -{c['n_sig_neg']}")
        # consistency: RF at kappa 0 should reproduce RC rdo (same seeds, same cluster)
        f0 = AD.frame(allr, "RF", 0); c0 = rc[rc.arm == "rdo"]
        m = f0.merge(c0, on=["problem", "seed", "noise"], suffixes=("_rf", "_rc"))
        R["RF_vs_RC_identical"] = float((np.abs(m.test_r2_rf - m.test_r2_rc) < 1e-4).mean()) if len(m) else None
        print("== RF reproduces RC rdo (fraction of runs with identical R2):", R["RF_vs_RC_identical"])
    json.dump(R, open(os.path.join(HERE, "analysis_r2.json"), "w"), indent=1, default=float)
