# Revision hypotheses (frozen 2026-12-18, before any RA/RB/RC result was read)

H1-H3 are the first-submission predictions P1-P3 (EXP_DESIGN.md), restated:
- H1 (accounting). Charged: SSC success = SC success problem-wide. Uncharged (ssc_free): SSC > SC.
- H2 (information vs computation). SSC > placebo (the information has value); placebo < SC
  (uninformative executions cost success).
- H3 (generalization). On held-out data of the PMLB datasets, no informed arm beats SC.

New at revision (R1 requests):
- H4 (noise, grid RC). The uncharged advantage of SSC over SC on the Nguyen problems shrinks as the
  noise on the training targets grows (0.01, 0.05, 0.10 x sd(y)), measured on noiseless held-out R2.
  Problem-wide test: Wilcoxon over problems on median-R2(ssc_free) - median-R2(sc), at each noise level,
  and the trend over noise levels. Expected: positive at noise 0, smaller or zero at 0.10.
- H5 (RDO, grids RA, RB). (a) RDO beats its placebo (random library subtree, same search cost) on
  Nguyen success and held-out R2: the target-directed information is worth something. (b) Against SC,
  the verdict depends on the price kappa of one library comparison (N cases = N units): at kappa = 0
  RDO beats SC on Nguyen; at kappa = 1 it does not. Report the kappa at which the problem-wide
  success difference changes sign. (c) On PMLB held-out R2, RDO does not beat SC at any kappa
  (exact-fitting of desired semantics overfits small noisy data). (d) Under training noise (RC), the
  RDO advantage at kappa = 0 shrinks with noise, as in H4.

Analysis for H5 uses the per-generation trajectories: a run "succeeds within budget at kappa" if it
reached all hits at a generation where used + kappa * check_used <= 15e6; held-out R2 at kappa is the
R2 of the best-so-far program at the last generation within that budget. kappa in {0, 0.001, 0.01, 0.1, 1}.

## Outcome (appended 2026-12-18 after all 22,500 runs)
- H1, H2, H3 supported (problem-wide tests in analysis_rev.json).
- H4 NOT supported: ssc_free - sc held-out R2 shrinks 0.0104 -> 0.0063 from noise 0 to 0.10 but stays
  significant on F5, F9, F10 at every level. The "noiseless" attribution in v1 is withdrawn.
- H5a supported: rdo >> rdo_placebo on all 10 Nguyen problems at every kappa <= 0.1.
- H5b partly: rdo beats sc at kappa 0 and loses at kappa 1, but the sign change lies between
  kappa 0.3 and 0.5; measured price (wall-clock regression) is 0.022-0.030, where rdo still wins 10/10.
- H5c supported: on PMLB rdo is worse than sc on 3/5 datasets at kappa 0 (better on rabe_266);
  held-out R2 improves with kappa (shorter runs) = overfitting.
- H5d supported: rdo falls below sc on 7/10 problems at noise 0.05.

## Correction to the outcome note (2026-12-18, second check)
- H5b: the sign change of the problem-wide success difference rdo - sc lies between kappa 0.6
  (+0.006) and 0.7 (-0.052), not between 0.3 and 0.5 as written above; significance (Wilcoxon over
  problems) is lost between kappa 0.2 (p = 0.004) and 0.3 (p = 0.13). Fine sweep now in analyze_rdo.py.
- H4: the pre-registered trend test (Page's L over noise 0, 0.01, 0.05, 0.10, problems as blocks)
  gives p = 0.18 for ssc_free and p = 0.98 for ssc: no significant decrease. For rdo p = 3e-8 (H5d).
- H5c: problem-wide supported; on rabe_266 rdo is significantly better than sc at every kappa <= 0.1.

## Second check (2026-12-18), analyses added after the results above were known
These were not pre-registered; they were added later in the revision, after the outcomes above were known.
- Measured price of a library unit, by direct timing (exp/kappa_bench.py): compiled 0.19-0.40
  (median 0.30); NumPy 0.02-1.0. The earlier wall-clock regression (0.022-0.030) is withdrawn: it
  pooled placebo runs that are charged for library units but do no search, and within rdo runs alone
  it is not identified.
- Odds ratio rdo vs sc on Nguyen success by kappa: 78 (0), 8.7 (0.2), 3.8 (0.3), 2.4 (0.4), 1.6 (0.5),
  1.04 (0.6, n.s.), 0.71 (0.7), 0.20 (1).
- New controls (grids RD Nguyen, RE PMLB; exp/rev2): rdo_shuf (full RDO against a permuted target)
  success 0.008; rdo_freq (library draw weighted by frequency) 0.221; uniform placebo 0.023; sc 0.353.
- RF: rdo noise grid rerun with trajectories; 72% of runs bit-identical to RC (nodes differ in CPU),
  statistics agree. H5d at kappa 0.2: rdo better/worse than sc on 6/1, 3/3, 3/5 problems at noise
  0.01/0.05/0.10.
- Interval estimates for null hypotheses (exp/analyze_r2.py): H1 OR(ssc vs sc) 1.06 [0.86, 1.31];
  H3 median regression, every arm within +-0.021 of sc; H5c pooled rdo - sc +0.002 [-0.012, 0.016].
