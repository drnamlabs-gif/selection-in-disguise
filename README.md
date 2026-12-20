# Selection in Disguise: code and data

Code, raw results and data for the paper *Selection in Disguise: A Reassessment of Indirect Semantic Operators in Genetic Programming* (Nam H. Le, under revision at Genetic Programming and Evolvable Machines).

The experiments ask one question about indirect semantic operators, i.e. operators that execute candidate material and use its outputs to accept, reject or choose a variation: how much of their reported advantage comes from the behavioural information they use, and how much from the extra program executions they spend obtaining it? Every node executed on every fitness case is charged to one budget, the executions inside the operator included, and each informed operator is paired with a placebo that spends the same executions but ignores the information.

## Layout

```
EXP_DESIGN.md              design and predictions, written before the first grid was run
REV_PREREG.md              revision hypotheses H1-H5, frozen before the revision grids were read, with outcomes
                           and a log of the analyses added afterwards
exp/gp_ablation.py         the GP system and all operators (one run per call)
exp/run_grid.py            first-submission grids (Nguyen and PMLB), placebo calibration
exp/run_rev.py             revision grids RA, RB, RC (rev.sbatch) and, with R2=1, RD, RE, RF (rev2.sbatch)
exp/analyze_grid.py        statistics for the first-submission grids
exp/analyze_rev.py         problem-wide statistics (Friedman, Wilcoxon, logistic regression, Holm)
exp/analyze_rdo.py         RDO price sweep (kappa), noise grid, Page trend test
exp/analyze_r2.py          interval estimates, added RDO controls, H5d at kappa > 0
exp/kappa_bench.py         direct timing of the price of a library unit (NumPy and numba-compiled)
exp/rev/*.jsonl            revision grids RA, RB, RC (one record per run, per-generation trajectories for RA, RB)
exp/rev2/*.jsonl           grids RD, RE (rdo_shuf, rdo_freq on Nguyen and PMLB) and RF (RC's rdo arm with trajectories)
exp/*.jsonl                one JSON record per run
exp/analysis_*.txt         printed output of analyze_grid.py
exp/data/                  the five PMLB regression datasets used (tsv.gz, as distributed by PMLB)
```

## GP system

Tree GP following Uy et al. (GPEM 2011, Table 4): population 500, ramped half-and-half initialisation (depths 2 to 6), tournament size 3, variation probability 0.9, subtree mutation probability 0.05 (new subtrees of depth up to 5), maximum depth 15, function set {+, -, *, protected /, sin, cos, protected exp, protected log}, terminals {inputs, 1}. Fitness is the sum of absolute errors on the training cases; a hit is an absolute error below 0.01; a run succeeds when every training case is a hit. Budget: 15,000,000 node evaluations.

## Arms

| Arm | What varies | Uses behavioural information | Operator executions charged |
|---|---|---|---|
| `sc` | standard subtree crossover | no | none needed |
| `sac` | semantics aware crossover: reject a swap whose subtrees are equivalent (mean abs. difference < 1e-4), one retry | yes | yes |
| `ssc` | semantic similarity based crossover: accept a swap iff 1e-4 < SSD < 0.4, up to 12 trials, then a random swap | yes | yes |
| `ssc_free` | as `ssc` | yes | no (the accounting of the original papers) |
| `placebo` | control flow and executions of `ssc`, acceptance by a coin flip with probability q = median per-trial SSC acceptance on that problem | no | yes |
| `synt` | accept a swap by subtree sizes only (sizes differ, combined size in [0, 6]), up to 12 trials | no | none needed |
| `rdo` | Random Desired Operator of SBP-GP (Pawlak et al. 2015): invert the path from the root to a random node to get the desired semantics, insert the closest subtree from a library of all distinct population subtrees (size <= 30) | yes, including the target | library search logged separately |
| `rdo_placebo` | as `rdo`, but a library subtree drawn uniformly over distinct semantics is inserted | no | library search logged separately |
| `rdo_freq` | as `rdo_placebo`, but the draw is weighted by how often each semantics occurs in the population | no | library search logged separately |
| `rdo_shuf` | the full `rdo` operator (backpropagation and closest match) against a fixed random permutation of the training targets | target values, not their relation to the inputs | library search logged separately |

For the `rdo` arms the node-evaluation budget excludes the library search; the number of library comparisons (one comparison on N cases counted as N) is logged per generation (`traj`), so the results can be read at any price per comparison, from free to one node evaluation.

## Problems

* Nguyen F1 to F10 as specified by Uy et al. (2011): 20 random training cases (100 for the bivariate F9 and F10), plus 1000 fresh test points from the same domain.
* Five PMLB regression datasets (192_vineyard, 228_elusage, 663_rabe_266, 1096_FacultySalaries, 523_analcatdata_neavote): 70/30 train/test split drawn per seed, each feature scaled to [-1, 1] with training-set minimum and maximum, target standardised with training-set mean and standard deviation.
* Revision grid RC: Nguyen F1 to F10 with Gaussian noise of standard deviation 0.01, 0.05 or 0.10 times the training-target standard deviation added to the training targets only; test targets are noiseless.

## Running

Python 3.13, NumPy 2.2, SciPy 1.16 (statsmodels 0.14 and pandas for the analysis scripts).

```
cd exp
python gp_ablation.py --problem F5 --arm ssc --seed 1          # one run, prints RESULT {...}
python run_grid.py all --seeds 100 --workers 12                 # first-submission Nguyen grid
python run_grid.py all --set pmlb --seeds 100 --workers 12      # PMLB grid
python run_rev.py <task> 500                                    # one task of the revision grids
R2=1 python run_rev.py <task> 300                               # one task of grids RD, RE, RF
python analyze_grid.py; python analyze_rev.py; python analyze_rdo.py; python analyze_r2.py
python kappa_bench.py                                           # needs numba
```

On the machine that produced them, the code in this repository reproduces the first-submission records exactly (checked run by run on a sample of seeds); the revision only added arms and options that are off by default. On a different processor, runs with the same seed can diverge, because the last bits of transcendental functions differ and GP amplifies them; for this reason `sc` is rerun inside each revision grid as its own control, and its statistics agree with the first grid. Nodes of the same cluster can also differ: rerunning the `rdo` noise grid (RF against RC) reproduced 72% of runs exactly, with the same statistics.

## License

MIT. The PMLB datasets keep the terms of their original sources (see https://epistasislab.github.io/pmlb/).
