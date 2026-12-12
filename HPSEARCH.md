# Systematic hyperparameter search: methodology

This document specifies the hyperparameter-search protocol used to benchmark the optimizers and
SAM variants in this framework, and the reasoning behind each choice. The search is a **declared
algorithm with an equal budget per method**, **no headline hyperparameter selection is based on
the test-data split** (Section 4 names three other choices that did), and **reported means carry
confidence intervals**.

The code lives in four modules: `optframework/search.py` (spaces + samplers),
`optframework/studies.py` (the experimental plan), `optframework/analysis.py` (statistics) and
`optframework/plots.py` (figures). All four are driven by `hpsearch.py`.

---

## 1. Why a *systematic* search is necessary

Choi et al. (2019) show that the *ranking* of optimizers depends on how carefully each one's
hyperparameters were tuned and on the search space drawn around them, and Schmidt et al. (2021)
that trying several optimizers at their defaults works about as well as tuning one. Tuning is
therefore an algorithm here:

1. **Declarative search spaces** (`SAM_SPACES`, `OPT_SPACES`). Every searched hyperparameter of
   every method is declared once, with an explicit *range* and *scale* (Section 2).
2. **An equal budget per method.** Each method is searched with the *same number of trials*
   drawn the *same way* from its declared space (Section 3), so a space with more parameters is
   searched more sparsely.
3. **A fixed evaluation protocol** for every single run: held-out validation selects, the test
   split only reports (Section 4).
4. **Budget-aware reporting.** Results are reported as a function of the tuning budget, with
   uncertainty (Section 5).

---

## 2. The search spaces (declared, per method)

Each space is a list of typed parameters. Multiplicative quantities that span orders of magnitude
(learning rates, perturbation radii, KL weights) are searched in **log** space; bounded quantities
(LookSAM's `alpha`) in **linear** space; small discrete sets (`precondition_frequency`, `k`,
`lookback`) as **categorical** choices. Ranges are set so that the optimum should lie in the
interior and a sensitivity curve show *both* sides of the peak. It did not always (partly due to
the noisiness): 15 of the 59 selected values sit at or almost at an end of their declared range,
and the supplementary run widens five of these vision ranges (see the paper's Limitations and
`study_limitations.md` §2.30).

### SAM variants (`SAM_SPACES`)

| variant | searched hyperparameters (range, scale) |
|---|---|
| `erm` | (no hyperparameters; the baseline) |
| `sam` | `rho` ∈ [1e-3, 1.0] log |
| `asam` | `rho` ∈ [1e-2, 5.0] log |
| `looksam` | `rho` ∈ [1e-2, 1.0] log · `alpha` ∈ [0.1, 0.95] lin · `k` ∈ {2,3,5,10} |
| `msam` | `rho` ∈ [1e-2, 2.0] log · `momentum` ∈ {0.8, 0.9, 0.95, 0.99} |
| `saf` | `reinforce` ∈ [1e-2, 1.0] log · `temperature` ∈ {1,2,3,5} · `lookback` ∈ {1,2,3} · `kl_start_epoch` ∈ {1,2,5} |
| `mesa` | `reinforce` ∈ [1e-2, 1.0] log · `temperature` ∈ {1,2,5,8} · `ema_decay` ∈ {0.99,0.995,0.999,0.9995} · `kl_start_epoch` ∈ {0,1,2} |

### Optimizers (`OPT_SPACES`)

| optimizer | searched hyperparameters (range, scale) |
|---|---|
| `adamw` | `lr` ∈ [1e-4, 3e-2] log · `weight_decay` ∈ [1e-5, 1e-1] log |
| `sgd` | `lr` ∈ [1e-3, 1.0] log · `momentum` ∈ {0, 0.9, 0.95, 0.99} · `weight_decay` ∈ [1e-5, 1e-2] log |
| `soap` | `lr` ∈ [3e-4, 3e-2] log · `weight_decay` ∈ [1e-4, 1e-1] log · `precondition_frequency` ∈ {1,2,5,10,20} · `betas` ∈ {(.9,.9),(.95,.95),(.99,.99)} |
| `kl-soap` | `lr` ∈ [3e-4, 3e-2] log · `weight_decay` ∈ [1e-4, 1e-1] log · `precondition_frequency` ∈ {1,2,5,10,20} · `init_factor` ∈ [1e-2, 1.0] log |
| `kl-shampoo` | same as `kl-soap` |

The learning rate is always searched; each optimizer's secondary axes are searched with it
under the same trial budget, though not the same axes for every optimizer
(`study_limitations.md` §2.27).

---

## 3. The two search algorithms

Both consume the same declared space and are deterministic given a seed, so the entire plan is
reproducible from one global seed (for a fixed scipy version, `ENVIRONMENT.md`).

* **Grid** (`SearchSpace.grid`): a Cartesian product over per-axis grids, used for the 1-D
  learning-rate and `rho` **sensitivity** sweeps and the 2-D `lr × rho` **interaction** heatmap.
* **Sobol quasi-random** (`SearchSpace.sobol`): a scrambled Sobol low-discrepancy sample of the
  *full* space, used for the multi-dimensional tuning of each method. For a fixed number of
  trials, random search is more efficient than grid search when only a few dimensions matter
  (Bergstra & Bengio 2012), which is the regime of the vision searches (for most methods one
  axis dominates, usually the learning rate or `rho`); a low-discrepancy sequence covers the
  box more evenly than i.i.d. uniform draws at the same budget, with no surrogate model that
  could itself bias the comparison.

Bayesian optimisation / Hyperband are not used for the headline comparison: adaptive samplers
concentrate trials near the optimum, which destroys the even coverage needed to estimate
per-hyperparameter sensitivity and an unbiased *expected-performance-vs-budget* curve.

---

## 4. The evaluation protocol (the same for every method)

* **Train / validation / test.** A validation set is held out from the official *training*
  split (clean, un-augmented). The official *test* split is only reported: no epoch and no
  headline setting is selected on it (`study_limitations.md` §2.17, §2.21 and §2.22 name
  three other choices that used test results).
* **Epoch selection.** Within a run, the epoch is chosen by best validation accuracy; the test
  accuracy at that epoch (`test_acc_at_best_val`) is the headline per-run number.
* **Language models.** Selection uses the vision rule unchanged: the epoch and the configuration
  are both chosen on validation accuracy, here next-token accuracy on WikiText-103's own
  validation split (not held out from training). The headline number is the test *perplexity*,
  the standard language-model metric, at the selected epoch (`test_ppl_at_best_val`). The two
  metrics are strongly correlated across runs (Spearman -0.97 between test accuracy and test
  perplexity over the 290 headline runs) but often disagree between the close candidates that
  selection chooses among. Because selection does not optimise the reported metric, the paper
  also reports two choices made on validation perplexity. Its Limitations (Section 5) and
  `study_limitations.md` §2.10 re-choose each run's epoch on it, keeping the configurations:
  KL-SOAP stays first and SGD last, SOAP and KL-Shampoo swap places, and SAM beats or ties ERM in
  9 rather than 11 of the 12 pairs. Its Section 3.2 reruns SAM and ASAM with AdamW at the radii a
  validation-perplexity scan selects, 26 and 62 times those chosen on accuracy (chosen after test
  results had been seen; `study_limitations.md` §2.22).
* **Configuration selection.** Across a search, the *configuration* is chosen by **mean
  validation** accuracy over seeds (`analysis.select_best`); the test accuracy of that
  configuration is then reported.
* **Replication.** Every configuration is run over several seeds, except in the language study's
  search and sensitivity sweeps, which use one (seed 0). On vision a seed sets the
  initialisation, the train/validation partition, the data order and the augmentation; GPT-2
  starts from the same pre-trained weights and a fixed training subset, so there a seed sets the
  data order and the dropout masks. Pooling over seeds is what makes the confidence intervals
  meaningful (Bouthillier et al. 2021).
* **Schedule.** Linear warmup (optional) then cosine decay, identical across methods.

---

## 5. Statistics and uncertainty

* **Confidence intervals.** Every interval over seeds is a **Student-*t*** 95% CI
  (`analysis.seed_ci`), used for the tables and for every band and error bar over seeds in
  the figures. With the 3–5 seeds a study can afford, a 95% *t* interval contains the true
  mean 95% of the time (simulated with normally distributed seed results); a 95% percentile
  bootstrap interval does so only about 75% of the time at 3 seeds and 84% at 5, so the
  bootstrap (`seed_ci(..., method="bootstrap")`, `analysis.bootstrap_ci`) is kept for
  comparison only. Diverged seeds (non-finite metric) are left out; `n_seeds` counts the seeds
  behind a mean and `n_runs` all runs of the configuration. Summaries over many values
  (binned sensitivity, ranks over groups) keep the bootstrap.
* **Expected validation performance vs. budget** (`analysis.expected_max_performance`). Given
  the pool of per-configuration validation scores from the Sobol search, we compute the expected
  best-of-`n` score as a function of the budget `n` (Dodge et al. 2019), in closed form via order
  statistics, with the unbiased estimator of Tang et al. (2020). Dodge et al.'s own closed form,
  which samples the pool with replacement and so underestimates, is available with
  `unbiased=False`. This is the **budget-fair** way to compare methods: it answers "what should I
  expect from method *M* after *n* tuning trials?".
* **Marginal sensitivity** (`analysis.marginal_sensitivity`). The marginal effect of each
  hyperparameter, estimated by binning the Sobol sample with a per-bin bootstrap CI.
* **Accuracy–compute Pareto front** (`analysis.pareto_front`). Methods are also compared on the
  accuracy they buy *per unit of training compute* (FLOPs / backward passes, logged by the trainer),
  so the cheaper methods (MSAM, SAF, MESA) are judged on the trade-off they actually offer. The
  count leaves out the optimizer's own arithmetic, so the front, which `plots.pareto` draws over
  every optimizer of a task, is valid between sharpness methods under one optimizer, not between
  optimizers (`study_limitations.md` §6.6).
* **Aggregate ranking.** Within each group of comparable cells (same model, dataset and setting
  of the other axis; only groups holding every compared method), each method's *rank* (1 = best)
  is taken (Demšar 2006), and the ranks are averaged with a 5,000-resample percentile-bootstrap
  CI over groups (`analysis.rank_table`; a method whose every seed diverged in a cell ranks last
  there). The rankings table, `plots.rank_summary` and `paper/verify_claims.py` all use this one
  function, so the intervals agree everywhere.

---

## 6. The studies and the figures they produce

The plan (`studies.build_plan`) is six studies, five for language, which has no `interaction`
grid. Each writes to `<out-dir>/<study>/index.jsonl` (the out-dir defaults to
`./runs/<preset>`; the committed studies are `./results` and `./results_llm_h100`); figures
land in `<out-dir>/figures/` and tables in `<out-dir>/tables/`.

| study | search | question | figure |
|---|---|---|---|
| `lr_sensitivity` | grid (1-D) | How sharply does each optimizer depend on its LR? | `lr_sensitivity` |
| `opt_search` | Sobol | Equal-budget tuning of each optimizer. | `expected_performance`, `partial_dependence` |
| `interaction` | grid (2-D) | Does the best `rho` move with the learning rate? (On the shipped 8x8 grid, SAM on AdamW for ResNet/CIFAR-10: the grid does not resolve it; see `study_limitations.md` §2.25.) | `interaction_heatmap` |
| `rho_sensitivity` | grid (1-D) | Where is each SAM variant's best `rho`, and is it above the ERM baseline? | `rho_sensitivity` |
| `sam_search` | Sobol | Equal-budget tuning of each SAM variant. | `expected_performance`, `partial_dependence` |
| `headline` | composed | The tuned optimizer × SAM matrix across models, with sharpness probes. | `headline_heatmap`, `pareto`, `rank_summary`, `sharpness_generalization`, `seed_strip` (language also `generalization_dynamics`) |

**The selection bridge.** The headline matrix does not re-search: it uses, for each optimizer, the
validation-selected configuration from `opt_search`, and for each SAM variant, the
validation-selected configuration from `sam_search` (run on the tuned base optimizer). The SAM
hyperparameters are tuned on the base optimizer (AdamW) and reused across optimizers; no study of
this plan checks that reuse (the `interaction` study varies only AdamW's learning rate; the
supplementary study does, on the reference task, `study_limitations.md` §2.32), so the headline
compares independently tuned components, as the paper states.

**`sharpness_generalization`** uses the framework's opt-in first-order and Hessian sharpness
probes on the headline runs (the Hessian probe on the vision headline only), to test the premise
underlying every SAM method (that flatter minima generalise better) on our own data; across
optimizers the Hessian probe mostly measures which optimizer ran (`study_limitations.md` §2.26).

---

## 7. Running it

```bash
python hpsearch.py plan    --preset publication_full --workers 16   # list studies, runs, time; trains nothing
python hpsearch.py run     --preset publication_full --workers 16   # run all studies, then figures
python hpsearch.py figures --preset publication_full                # rebuild figures from results
python hpsearch.py run     --preset publication_full --only headline --workers 16   # resume one study
python hpsearch.py run     --preset llm-h100 --out-dir ./results_llm_h100 --only headline \
    --models gpt2-large --optimizers adamw,kl-shampoo \
    --sams erm,sam,asam,msam,mesa --seeds 3,4                  # part of one study
```

`--models` (headline models), `--optimizers` and `--sams` narrow a preset to part of its matrix
(every value must belong to the preset), and `--seeds` replaces the headline seeds. The configs
are built exactly as in the full run (so completed runs are skipped), and such a run never freezes
a hyperparameter selection in `selection.json`. The last command is the language seed supplement
(seeds 3-4 for the ten GPT-2 Large AdamW and KL-Shampoo cells, chosen after the first three seeds;
`study_limitations.md` §2.17); `run_seed_supplement.py` runs the same command.

Scale is set by the preset; the studies, the selection and the statistics are the same code for
all of them (Section 8 lists where the language presets differ). The figures below are what
`hpsearch.py plan` itself reports (vision presets with `--workers 16`, language presets with the
GPU count given); the times on CPU cores were measured:

| preset | scope | runs | run-epochs | est. time |
|---|---|---|---|---|
| `quick` | synthetic data, end-to-end smoke test of the whole pipeline | 278 | 2,139 | 45.2 m; 4-6 m on 4 CPU cores |
| `medium` | full method set, fewer seeds/budget, ResNet only | 900 | 16,340 | 5.71 h |
| `publication` | CIFAR-10, ResNet+CNN, 3-seed search / 4-seed headline | 1,129 | 22,426 | 7.83 h |
| `publication_full` | + MLP/ViT, FashionMNIST, 5 seeds, budget 32, longer schedules | 2,951 | 138,243 | 48.11 h |
| `llm-smoke` | random-init tiny GPT on a synthetic token stream (offline) | 39 | 44 | 1-2 m on 4 CPU cores |
| `llm-quick` | GPT-2 355M trial run before `llm` (1 GPU) | 25 | 28 | 9.3 m |
| `llm` | GPT-2 355M on WikiText-103, 6 SAM x 5 optimizers (1 GPU) | 380 | 1,533 | 56.2 h |
| `llm-h100-quick` | 4xH100 trial run of `llm-h100` (all three sizes) | 29 | 69 | 3.3 GPU-h; 50 m on 4 GPUs |
| `llm-h100` | GPT-2 124M/355M/774M on WikiText-103 (see Section 8) | 395 | 1,881 | 799 GPU-h; 200 h on 4 GPUs |

The vision estimates assume the 42-core A100 host of the published searches (`plan` takes the
`--workers` given, 12 by default, so pass `--workers 16` to reproduce these). They model
CIFAR-10's data loading; `quick`'s synthetic data loads far faster, and its 278 runs take 4-6
minutes with `--device cpu --workers 4` on a four-core machine. The
language estimates use the H100 seconds per training token measured in the published `llm-h100`
study, one fine-tune per GPU; `plan` prints the single-GPU total and the wall-clock on the GPUs
given (`--gpus`) or visible. `publication_full` is the preset behind the published vision
results (1,551 search + 1,400 headline = 2,951), and `llm-h100` the one behind the published
language results (395 of their 420 runs; the other 25 are the seed supplement's 20 and five
points added to SGD's learning-rate sweep). `all` is an alias of `run`.

On the A100 host of the published searches the vision runs behaved as **data-loading
bound**: throughput rose with the number of concurrent workers (1.15 and 1.34
run-epochs per second at 12 and 16 workers, measured on that host and noted in
`optframework/studies.py`), and the planner assumes it does until the cores saturate.

### The supplementary vision study

`python supplementary_runs.py` is a separate driver for a rerun of the vision benchmark under a
changed protocol. Its search spaces are `SUPP_OPT_SPACES` and `SUPP_SAM_SPACES` in
`optframework/search.py`; `SUPPLEMENTARY_RUNS.md` gives them side by side with the published
ones, the design and its reasons. The presets above, and the published results, are unchanged by
it.

---

## 8. The language-model search (GPT-2 / WikiText-103)

The language study reuses the same machinery (Sobol sampler, equal budget per method,
validation-based selection, statistics) but declares **its own ranges**, because fine-tuning a
pretrained GPT-2 lives at far smaller learning rates than training a 10k-parameter model from
scratch. These are `LM_SAM_SPACES` and `LM_OPT_SPACES` in `optframework/search.py`, selected by
`space_for(..., domain="lm")`. Two structural differences from the vision search:

- **`saf` is omitted.** SAF would have to keep the logits of every training token over the
  whole vocabulary: 50,257 values for each of 15 million tokens, about 3 TB per stored epoch.
  The language grid is therefore 6 sharpness methods × 5 optimizers, not 7 × 5.
- **The budget is 6 Sobol trials per method** (each optimizer and each SAM variant; against 32
  for vision), reflecting the cost of a GPT-2 fine-tune. It is equal across methods, but SGD was
  searched twice (below).

### SAM variants (`LM_SAM_SPACES`)

| variant | searched hyperparameters (range, scale) |
|---|---|
| `erm` | (no hyperparameters; the baseline) |
| `sam` | `rho` ∈ [1e-3, 0.5] log |
| `asam` | `rho` ∈ [1e-2, 2.0] log |
| `looksam` | `rho` ∈ [1e-2, 1.0] log · `alpha` ∈ [0.1, 0.95] lin · `k` ∈ {2,3,5,10} |
| `msam` | `rho` ∈ [1e-2, 1.0] log · `momentum` ∈ {0.8, 0.9, 0.95, 0.99} |
| `mesa` | `reinforce` ∈ [1e-2, 1.0] log · `temperature` ∈ {1,2,5,8} · `ema_decay` ∈ {0.99,0.995,0.999,0.9995} · `kl_start_epoch` ∈ {0,1,2} |

### Optimizers (`LM_OPT_SPACES`)

| optimizer | searched hyperparameters (range, scale) |
|---|---|
| `adamw` | `lr` ∈ [1e-5, 1e-3] log · `weight_decay` ∈ [1e-3, 3e-1] log |
| `sgd` | `lr` ∈ [1e-4, 1e-2] log · `momentum` = 0.9 (fixed) · `weight_decay` ∈ [1e-6, 1e-4] log |
| `soap` | `lr` ∈ [1e-4, 3e-3] log · `weight_decay` ∈ [1e-3, 1e-1] log · `precondition_frequency` ∈ {1,2,5,10,20} · `betas` ∈ {(.9,.95),(.95,.95),(.9,.99)} |
| `kl-soap` | `lr` ∈ [1e-4, 3e-3] log · `weight_decay` ∈ [1e-3, 1e-1] log · `precondition_frequency` ∈ {1,2,5,10,20} · `init_factor` ∈ [1e-2, 1.0] log |
| `kl-shampoo` | same as `kl-soap` |

**`sgd` was searched twice.** Its first space took the vision learning rates and momenta (`lr` ∈
[1e-3, 1.0], `momentum` ∈ {0, 0.9, 0.95, 0.99}) with `weight_decay` ∈ [1e-4, 1e-1]; the learning
rates lay about one to three and a half orders of magnitude above those selected for the others:
four of the six trials diverged (a non-finite training loss, 0% validation accuracy), one reached
5.1% and one 37% (43% or more in every trial of the other four optimizers), so SGD ranked last in
every group (mean rank 5.00). The space above replaced it (its trial at the highest learning rate,
5.0e-3, diverged too, as did the five points of SGD's learning-rate sweep at 1e-2 and above), and
the driver re-selected SGD from the new trials alone and moved the superseded runs to
`results_llm_h100/superseded/`. The rerun ran on an A100 where the rest ran on H100s. SGD now ranks
last at 124M and 355M and third at 774M (mean rank 4.33 in the rank table). `study_limitations.md`
§2.21 sets out what the second search and the other GPU mean for the comparison, and §2.14 covers
three collapsed 355M runs.

Evaluation follows Section 4 (language models).

---

## 9. References

- Bergstra & Bengio (2012). *[Random Search for Hyper-Parameter
  Optimization](https://jmlr.org/papers/v13/bergstra12a.html).* JMLR.
- Bouthillier et al. (2021). *[Accounting for Variance in Machine Learning
  Benchmarks](https://proceedings.mlsys.org/paper_files/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html).*
  MLSys.
- Choi et al. (2019). *[On Empirical Comparisons of Optimizers for Deep
  Learning](https://arxiv.org/abs/1910.05446).* arXiv:1910.05446.
- Demšar (2006). *[Statistical Comparisons of Classifiers over Multiple Data
  Sets](https://www.jmlr.org/papers/v7/demsar06a.html).* JMLR.
- Dodge et al. (2019). *[Show Your Work: Improved Reporting of Experimental
  Results](https://doi.org/10.18653/v1/D19-1224).* EMNLP-IJCNLP.
- Schmidt et al. (2021). *[Descending through a Crowded Valley — Benchmarking Deep Learning
  Optimizers](https://proceedings.mlr.press/v139/schmidt21a.html).* ICML.
- Tang et al. (2020). *[Showing Your Work Doesn't Always
  Work](https://doi.org/10.18653/v1/2020.acl-main.246).* ACL.
