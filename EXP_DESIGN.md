# The placebo test nobody ran: experiment design
# Dr. Nam H. Le. drnamlabs.com

Goal: isolate WHAT produces SSC's reported advantage over standard crossover
(Uy et al., GPEM 2011) by adding the two controls the literature never ran, and
add the measurement it never made (held-out generalization).

## GP system (= Uy 2011 Table 4, their home turf)
- Tree GP, ramped half-and-half init depth 6, max depth 15
- Tournament selection size 3, crossover prob 0.9, subtree mutation prob 0.05
  (mutation tree max depth 5)
- Function set: +, -, *, / (protected), sin, cos, exp, log (protected)
- Terminals: X, 1 (bivariate: X, Y)
- Population 500, generational
- Fitness: sum |err| on fitness cases; hit = |err| < 0.01; success = hits on all
  TRAINING cases (their metric, kept for comparability)

## Problems
Nguyen F1-F10 exactly as Uy 2011 Table 3 (20 random fitness cases in [-1,1]
etc.; 100 for bivariate). NEW: held-out test set, 1000 fresh points from the
same domain; report test RMSE and R2 of the best-on-training individual.
Optionally later: extrapolation band [-2,2] and 3 small PMLB datasets.

## Arms (crossover operator is the ONLY difference)
1. SC      standard subtree crossover (baseline)
2. SAC     reject one swap if SSD < 1e-4 (equivalence), one retry (their spec)
3. SSC     accept iff 1e-4 < SSD < 0.4, MaxTrial=12, fallback random
           (their best setting; SSD on fresh random points, N = #fitness cases)
4. PLACEBO identical control flow to SSC: picks subtrees, EVALUATES both on N
           random points (burning identical node-evals per trial), but accepts
           with a coin flip of probability q = SSC's measured per-trial
           acceptance rate on that problem. Uses NO semantic information.
           Separates "spending evaluations inside the operator under node-eval
           accounting" from "using behavioral information".
5. SYNT    syntactic band: accept iff subtree size ratio and depth difference in
           a band calibrated to SSC's acceptance rate; burns NO evaluations.
           Tests whether "exchange chunks of moderate magnitude" explains the
           effect without any semantics.

## Cost accounting (both currencies, reported for every arm)
- Node evaluations: every node executed on every point is charged, INCLUDING
  semantic checks (tree of size s on N points costs s*N). Budget 15e6 (theirs).
- Wall-clock: single thread, same machine; separate wall-clock-matched
  comparison at the median SC run time.

## Metrics per run
success (their criterion), best training fitness, TEST RMSE/R2 of best
individual, wall seconds, node-evals spent inside crossover checks (% of total),
mean program size of final best.

## Statistics (house rules)
100 runs/arm/problem on VACC. Welch t + Mann-Whitney + Cohen's d + bootstrap
95% CI on per-run statistics. Two confirmatory contrasts, pre-registered here:
  C1: SSC vs PLACEBO on success rate and test R2 (the semantics effect proper)
  C2: SSC vs SC on test R2 (does the reported training advantage transfer?)
Everything else exploratory.

## Falsifiable predictions (written before running)
P1: under node-eval accounting, PLACEBO recovers a large share of SSC's
    advantage over SC (the accounting effect), and SYNT recovers part of the
    rest (the exchange-magnitude effect).
P2: SSC's residual advantage over PLACEBO on TRAINING success does not
    translate into a test-R2 advantage of the same size (fitting-not-learning).
P3: under wall-clock accounting, SSC's advantage over SC shrinks further
    (unbilled SSD/retry overhead).
If P1-P3 come out false, the paper reports that too — the piece is an audit,
not an execution.

## Protocol
- Prototype: F5 (sin(x^2)cos(x)-1), 3 seeds, budget 2e6, all 5 arms, local CPU.
  Validate: budget accounting exact, SSC acceptance ~ Table 8 ballpark (~75-85%
  of events succeed within 12 trials), SC success rate sane.
- Calibration: measure SSC per-trial acceptance per problem -> q for PLACEBO,
  band for SYNT.
- Full grid: 10 problems x 5 arms x 100 seeds on VACC general partition, one
  seed per job array task bundle.
