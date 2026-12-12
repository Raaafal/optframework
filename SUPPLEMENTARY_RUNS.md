# The supplementary vision study

`supplementary_runs.py` reruns the vision benchmark under a changed protocol that addresses
limitations of the published vision study. Those limitations are recorded in `study_limitations.md`;
a reference of the form §6.12 in this file is to a section of that file. One command runs the study
from the first search to the tables:

```bash
python supplementary_runs.py --out-dir ./supplementary_rerun
```

It is sized for one node with four H100 GPUs (Section 3). Run the same command again to continue
after any stop. Without `--out-dir`, results go to `./results_supplementary`, which holds the
published run and which this code does not continue (Section 1.3); the published `results/` and
`results_llm_h100/` are not read or written.

---

## 1. Running it

### 1.1 Before the first launch

Install the package and its requirements as for the published study (`README.md`, `ENVIRONMENT.md`);
use one environment for the whole study. The launcher downloads CIFAR-10 and Fashion-MNIST into
`./data` and fetches the KL optimizers' file (`optframework/_kl.py`) if they are missing; on a node
without internet access, copy both there first. Two optional checks need no GPU:

```bash
python supplementary_runs.py --plan     # stages, run counts, estimated time; writes nothing
python supplementary_runs.py --smoke    # the whole pipeline at toy size on synthetic data
```

### 1.2 The launch

```bash
python supplementary_runs.py --out-dir ./supplementary_rerun
```

Run it in `tmux`, `screen` or under `nohup`; everything it prints is also appended to `launcher.log`
in the output directory. By default it uses every visible GPU and 32 concurrent runs, the
concurrency of the published H100 runs: eight to a GPU on four GPUs.

It first makes 40 two-epoch check runs (86 seconds in the published run). A check run passes if
it records a result that is not a diverged one. If some fail, the launcher checks every GPU with
a plain run, drops a GPU that fails that check twice, and makes the failed check runs once more
on the GPUs that are left; if they fail again, it stops before any run of the study is started
(exit status 3).

### 1.3 Stopping and continuing

Stop it any way you like (Ctrl-C, a closed terminal, a reboot, a killed job) and run the same
command again; no option has to be repeated, since the design of a results directory is stored in
its `design.json` (written once the first launch's check runs have passed).

- A recorded run is never run again; an interrupted run starts over (a vision run takes minutes:
  8 at the median and 41 at most in this study's run).
- The selections between the stages are frozen in `selection.json` and reused, so an interrupted
  study builds exactly the runs an uninterrupted one builds; a frozen search is not run again.
- On Linux the runs in progress end with the launcher, also when it is killed; a second launcher on
  the same directory is refused.
- A relaunch that finds every run recorded or left out starts nothing: it
  reports what the directory holds and rebuilds the tables.
- A relaunch with code that plans other runs than the directory was started with, down to a changed
  default of a stage-1 run or a sharpness trial, is refused; `--accept-plan-change` overrides.

**The shipped `results_supplementary/`** is refused too (exit status 3, before anything is started;
the directory is left as it was), although the current code plans the same runs: the code that ran
hashed the sharpness trials unrounded, the current code at nine significant digits, so its plan
fingerprint is `79b1285a…`, not the stored `e488d27c…`. Nothing is left to run there. To relaunch
it, use the code that ran (its launcher needs a GPU and makes the 40 check runs at every launch
unless `--no-preflight` is passed), or pass `--accept-plan-change`: the current code then starts
nothing, rebuilds `tables/` in the current format (Section 5) and exits with status 0. `--plan` and
`--tables` do not make the check.

### 1.4 Failures

The record decides whether a run is done, not its exit status.

- A run that ends without a record (an error, a kill, the time limit) is tried again in a later
  pass, three times in all (`--max-attempts`), then listed in `attempts.json` and left out; the
  output of every attempt is kept under `logs/`.
- A run that diverges (a non-finite training loss; a step that fails while the weights, the
  gradients or the optimizer's statistics are not finite; a failed matrix decomposition in the
  optimizer; no epoch with a finite validation loss) is recorded as diverged with no score and
  counts as complete.
- After a pass with failures each GPU gets a plain check run, and a second one where the first
  fails; a GPU that fails both is dropped, and the failures of that pass are not counted against
  their runs. Until a stage has had one clean check of the machine, 16 failures end a pass early.
- A run is stopped at its time limit (`--run-timeout-hours`, default 4; the longest planned run is
  estimated at 42 minutes), which ends the pass for a check of the GPUs.
- The launcher stops (exit status 2) when nothing can run (no run of a stage has ever completed and
  every run started in a pass of 16 or more fails, or the check run fails on every GPU; nothing is
  then counted against any run) and, instead of freezing a selection made from the remainder, when a
  method of a search has fewer than half of its trials complete. The same command continues once the
  cause is fixed.

`--retry-failed` forgets the failures of the headline, the timing stage and a search whose selection
is not frozen yet; to retry a search run left out before its selection was frozen (`selection.json`
lists it), delete `selection.json` too, and the selections are made again.

| exit status | meaning |
|---|---|
| 0 | The study is complete. |
| 1 | It finished, but runs were left out (including search runs that a frozen selection was made without), or the tables could not be written (`--tables` builds them again). |
| 2 | It stopped part-way: nothing can run, a search lost too many of its trials, or the launcher itself met an error (its traceback is in `launcher.log`). |
| 3 | It was refused before any run of the study was started: an option, another launcher in the directory, a changed plan, no GPU, or check runs that failed twice. |
| 130, 143 | It was stopped by Ctrl-C or by SIGTERM; the same command continues. |

Limits: a hang costs up to four hours per attempt (lower `--run-timeout-hours` once the first hours
show that runs take what the plan estimates); a GPU library error in a decomposition that is not
reported as `torch.linalg.LinAlgError` and leaves every tensor finite counts as a failed run, not as
divergence; and a configuration that takes its GPU down with it is not counted as failed and would
take the next GPU too, until none is left. The handling of failed runs and of GPUs was not exercised
in the study, in which no run failed and no GPU was dropped.

### 1.5 Options

| option | meaning |
|---|---|
| `--out-dir DIR` | Results directory (default `./results_supplementary`). |
| `--plan` | List stages, run counts, what is complete and the estimated time; run nothing. |
| `--smoke` | The pipeline at toy size on synthetic data (default directory `./runs/supplementary_smoke`). |
| `--tables` | Only rebuild `tables/` from the recorded runs. |
| `--workers N` | Concurrent runs (default: a third of the CPU threads the process may use, at most 32). |
| `--gpus 0,1,2` | GPUs to use (default: all visible). |
| `--device cuda` or `cpu` | Device type of every run (default `cuda`; `--smoke` falls back to `cpu`). Which GPUs are used is `--gpus`. |
| `--data-root DIR` | Dataset directory (default `./data`). |
| `--max-attempts N` | Tries per failing run (default 3). |
| `--retry-failed` | Forget earlier failures, so left-out runs are tried again (not those of a search whose selection is frozen). |
| `--run-timeout-hours H` | Ceiling on one run (default 4). |
| `--no-preflight` | Skip the check runs. |
| `--accept-plan-change` | Continue although the code plans other runs than the directory holds. |
| `--opt-trials`, `--sam-trials`, `--search-epochs`, `--search-seeds` | Change the design. Only at the first launch into a directory; the defaults are the study documented here. |

### 1.6 What it writes

```
results_supplementary/
  design.json            the design and the plan's fingerprint
  selection.json         the frozen selections, with how each was made and what it lacked
  launcher.log           everything the launcher printed, with times
  launches.jsonl         one line per launch: code version, GPUs, host, arguments
  attempts.json          runs that failed, and how often (absent if none did)
  .launcher.lock         the lock that keeps a second launcher out
  preflight/             the check runs (no result of the study)
  opt_search/            stage 1: index.jsonl and one record per run
  sam_search/            stage 2
  headline/              stage 3
  timing/timing.jsonl    stage 4
  logs/<stage>/          the output of runs that failed: <run>.log, and
                         <run>.attemptN.log for the attempts before the last
  tables/                selected_hyperparameters.csv, headline.csv, headline.md,
                         gain_over_erm.csv, rankings.csv, timing.csv
```

The records and indexes have the format of the published ones, so `optframework.analysis` and the
plotting functions read them. `results_*/` is in `.gitignore`; add the directory with `git add -f`
to commit it.

---

## 2. What it runs

| stage | runs | what | selected from it |
|---|---|---|---|
| 1 `opt_search` | 2,560 | Every optimizer searched on every task: 8 tasks × 5 optimizers × 32 Sobol trials × 2 seeds, ERM, 50 epochs. | Each optimizer's settings on each task. |
| 2 `sam_search` | 970 | Every sharpness method searched under every optimizer on the reference task (ResNet/CIFAR-10): 5 optimizers × (6 methods × 16 Sobol trials + ERM) × 2 seeds, 50 epochs, each optimizer at its own stage-1 settings for that task. | Each method's settings under each optimizer. |
| 3 `headline` | 1,400 | 8 tasks × 5 optimizers × 7 methods × 5 seeds, 50 epochs, with the sharpness and Hessian probes. Each optimizer runs at the settings selected for the task, each sharpness method at the settings selected under that optimizer. | The tables. |
| 4 `timing` | 280 | The time per training step of every headline cell, measured alone on a GPU. | The cost column. |

That is 4,930 training runs and 280 timing measurements, 5,210 in all. Tasks: `resnet`, `cnn`,
`mlp`, `vit` on CIFAR-10 and Fashion-MNIST. Optimizers: AdamW, SGD, SOAP, KL-SOAP, KL-Shampoo.
Sharpness methods: ERM, SAM, ASAM, LookSAM, Momentum-SAM, SAF, MESA. Batch size, augmentation,
validation split and schedule are the published ones. The ten ERM runs of stage 2 repeat the stage-1
winners of the reference task; nothing is selected from them.

### 2.1 What differs from the published protocol

The last column names the limitation in `study_limitations.md` that the change addresses, or the
section of this file that gives the reason.

| | published | supplementary | reason |
|---|---|---|---|
| Optimizer settings | Searched on ResNet/CIFAR-10, reused on the other seven tasks. | Searched on each task. | §2.31, §6.1 |
| Sharpness settings | Searched under AdamW on ResNet/CIFAR-10, reused under the other four optimizers and on the other seven tasks. | Searched under each optimizer on ResNet/CIFAR-10; still reused on the other seven tasks (Section 4). | §2.32 |
| Search length | 30 epochs; the headline runs 50. | 50 epochs, as the headline. | §6.12 |
| Search seeds | 0, 1, 2, which are also three of the five headline seeds. | 10 and 11; the headline uses 0 to 4, the published headline's seeds. | Section 4 |
| Search budget | 32 trials × 3 seeds, for optimizers and for sharpness methods. | 32 trials × 2 seeds for optimizers; 16 trials × 2 seeds for sharpness methods. | Section 3.1 |
| Search ranges | Fifteen selected values in the 15% of a range nearest one of its ends, six of them at the end itself. | Eight of those ends moved outward (Section 2.2). | §2.15, §2.30 |
| SOAP's betas | Searched, while AdamW's are fixed. | Fixed at (0.95, 0.95) for SOAP too. | §2.27 |
| KL routing | 4-D convolution kernels go to the AdamW fallback unless a side is 1. | Kernels go to the KL optimizer as matrices (Section 2.3). | §2.4, §2.12, §6.1 in part, §6.2 |
| Divergence | A diverged run trains on, and its near-chance accuracy is scored. | The run ends, is recorded as diverged, and has no score. | §5 |
| Selection | One winner per method, whatever the index holds. | Within one task, or under one optimizer; complete trials only. | §5 |
| Cost | Recorded run time, with 16 to 32 runs sharing a node. | Time per training step (forward, backward and optimizer together), measured alone on a GPU. | §6.7 |
| Machine | The reference task split across A100 and H100 nodes. | Meant for one node; a relaunch on another GPU type is warned about, not refused. | §2.24 |

### 2.2 Search ranges

Changed values are in bold.

| | published | supplementary |
|---|---|---|
| AdamW | lr 10⁻⁴ to 3×10⁻²; weight decay 10⁻⁵ to 10⁻¹ | lr 10⁻⁴ to **10⁻¹**; weight decay unchanged |
| SGD | lr 10⁻³ to 1; momentum {0, 0.9, 0.95, 0.99}; weight decay 10⁻⁵ to 10⁻² | unchanged |
| SOAP | lr 3×10⁻⁴ to 3×10⁻²; weight decay 10⁻⁴ to 10⁻¹; preconditioning frequency {1, 2, 5, 10, 20}; betas {0.9, 0.95, 0.99} | lr 3×10⁻⁴ to **10⁻¹**; weight decay **10⁻⁵** to 10⁻¹; frequency unchanged; betas **fixed at 0.95** |
| KL-SOAP, KL-Shampoo | lr 3×10⁻⁴ to 3×10⁻²; weight decay 10⁻⁴ to 10⁻¹; frequency {1, 2, 5, 10, 20}; `init_factor` 10⁻² to 1 | lr 3×10⁻⁴ to **10⁻¹**; weight decay **10⁻⁵** to 10⁻¹; frequency unchanged; `init_factor` **10⁻³** to 1; **`kernel_view` = matrix** |
| SAM | rho 10⁻³ to 1 | unchanged |
| ASAM | rho 10⁻² to 5 | rho **10⁻³** to 5 |
| LookSAM | rho 10⁻² to 1; alpha 0.1 to 0.95; k {2, 3, 5, 10} | rho **10⁻³** to 1; alpha **0** to 0.95; k unchanged |
| Momentum-SAM | rho 10⁻² to 2; momentum {0.8, 0.9, 0.95, 0.99} | unchanged |
| SAF | reinforce 10⁻² to 1; temperature {1, 2, 3, 5}; lookback {1, 2, 3}; start epoch {1, 2, 5} | lookback {1, 2, 3, **5**}; start epoch {1, 2, 5, **10**}; rest unchanged |
| MESA | reinforce 10⁻² to 1; temperature {1, 2, 5, 8}; EMA decay {0.99, 0.995, 0.999, 0.9995}; start epoch {0, 1, 2} | reinforce **10⁻³** to 1; EMA decay {**0.95, 0.98**, 0.99, 0.995, 0.999, 0.9995}; rest unchanged |

The rules, which are also the comment above the spaces (`SUPP_OPT_SPACES`, `SUPP_SAM_SPACES`) in
`optframework/search.py`: an end of a range is moved outward where the published selection lay in
the 15% of the range nearest that end and a value beyond the end means something; the
learning-rate ceiling is raised to 0.1 where the published sweep peaked at the top of the range
(AdamW, KL-Shampoo; §2.30) or the published selection lay in the top 15% of the range (SOAP,
KL-SOAP); the four optimizers with decoupled weight decay share one weight-decay range, 10⁻⁵ to 0.1;
LookSAM's radius takes SAM's range; SOAP's betas are fixed (§2.27); the KL optimizers' `init_factor`
also reaches down to 10⁻³, the default of upstream's later revision. Nothing is narrowed except
SOAP's betas, and the published spaces are untouched.

Three ceilings that published selections lay near stayed, because the run in
`results_supplementary/` was made with them: the KL optimizers' weight-decay ceilings of 0.1 and
KL-Shampoo's `init_factor` of 1. Four other such ends cannot usefully move: AdamW's weight-decay
floor (the selected 3.6×10⁻⁵ already decays almost nothing), SOAP's frequency of 1, LookSAM's k of 2
(k = 1 would be SAM) and MESA's start epoch of 0. The paper's fifteen are a different count (values
within 1% of the range from an end, or on the first or last value of an ordered set, in both
domains; eight of them in vision); the five it counts as widened are ASAM's rho, MESA's reinforce
and EMA decay, SAF's look-back and start epoch. SAF starts its KL term no earlier than its
look-back, so 12 of the 16 pairs of look-back and start epoch are distinct in effect.
`tables/selected_hyperparameters.csv` gives every selected value's position in its range.

### 2.3 The KL optimizers precondition the convolution kernels

In the published runs the KL optimizers take a tensor that squeezes to two or three dimensions, so a
4-D convolution kernel goes to their AdamW fallback unless one of its sides is 1: the
KL-preconditioned share of the weights was 4.1% (`cnn`), 1.6% (`resnet`) and 41.6% (`vit`) on
CIFAR-10, and differed on Fashion-MNIST, whose single input channel made the first layer eligible
(§2.4, §6.2). With `kernel_view="matrix"` each 4-D kernel is handed to the KL optimizer as its
`(out, in·kh·kw)` matrix, the usual Kronecker-factored treatment of a convolution. The share becomes
98.7% and 98.6% (`cnn`, CIFAR-10 and Fashion-MNIST), 98.3% and 98.2% (`resnet`), 95.6% and 93.1%
(`vit`), and stays 99.1% and 97.7% on `mlp`, which has no kernels; the same tensors are routed on
both datasets. The fallback keeps the vectors (biases, normalisation weights and the `vit`'s class
token) at the KL optimizer's learning rate and weight decay, as in the published runs; `fallback_lr`
and `fallback_weight_decay` are not used, as they would be two more dimensions to search for the KL
optimizers alone.

The view is a way of routing, not another algorithm: a test checks, for all seven sharpness methods
under both KL optimizers, that a network trained with it ends, bit for bit, with the weights of the
same network trained with its kernels stored as matrices under the published routing. The view is
this framework's choice, not upstream's, preferred to a 3-D view of each kernel (output × input ×
kernel area), which routes the same shares, because it is the standard one and does not depend on
the pinned revision of the KL code.

### 2.4 Selection between the stages

A stage's selection is made once, when the stage has finished, and frozen. The winner of a cell (an
optimizer on a task; a sharpness method under an optimizer) is the trial with the highest validation
accuracy, averaged over the two search seeds; the test split plays no part. Only trials whose every
seed is recorded take part. A diverged seed has no score; a trial that lost a seed that way wins
only if every trial of the cell lost at least as many. The selection is the winning trial's own
settings, as the method ran them. `selection.json` records when each selection was frozen, how many
runs the stage had, which were left out, and any of these cases that applied; in a cell in which
every trial diverged in every seed, the first trial is carried forward and will diverge again in the
headline.

### 2.5 The timing stage

For each of the 280 headline cells the model, optimizer and sharpness method are built as a run
builds them; sixteen training batches are reused on the GPU, so data loading is not timed. After 60
warm-up steps, five blocks of 60 steps are timed, and the result is the median of the block means;
60 is a multiple of every preconditioning frequency and LookSAM period in the search spaces, so each
block holds its share of the expensive steps. SAF's and MESA's KL terms are active. One measurement
runs per GPU at a time, alone. What is timed is the whole training step, not the optimizer's update
alone. It is the reported cost measure for vision, because the recorded run times of the published
vision study are not comparable across optimizers (§6.7) and the reported FLOPs leave out the
optimizer's arithmetic (§6.6).

---

## 3. Size and time

The run took 27.7 hours on the four-H100 node, 32 runs at a time: 11.6 hours for `opt_search`, 7.6
for `sam_search`, 8.2 for the headline and 8 minutes for the timing (`launcher.log`).

`--plan` estimates it: at 32 concurrent runs, 12.4 h for `opt_search`, 9.3 h for `sam_search`, 7.9 h
for the headline and 35 min for the timing, about 30.2 h (1.3 days). The run was sized by the
estimate of the code that ran, 32.9 hours; the time-cost model was fitted again later (Section
6.4): the model (`EPOCH_SECONDS`, `METHOD_FACTOR` and `PROBE_SECONDS` in
`optframework/supplementary.py`) is fitted to the 1,291 published headline runs made on H100s, 32
at a time (on the four-H100 node). It estimates the cost of the KL optimizers from their recorded
speed, when they preconditioned almost nothing on `cnn` and `resnet`; if they were as slow as SOAP,
the total would be about 40.5 hours (1.7 days). The run took 27.7 hours, less than either total. On
the four-H100 node the published study ran ResNet/CIFAR-10 only with the KL optimizers, so the
model's AdamW, SGD and SOAP entries for it are the ResNet/Fashion-MNIST ones times 1.26. Expect
three quarters to one and a quarter of the estimate on a four-H100 node. The default concurrency is
a third of the CPU threads, at most 32 (each run uses one process and two data-loading workers):
with fewer than 96 threads it drops below 32 and the study takes proportionally longer. Retries, the
check runs and the checks of the machine are not included.

### 3.1 Why this size

At the published budget (32 trials × 3 seeds, 30 epochs), a per-task optimizer search, a
per-optimizer sharpness search and the headline cost 11.2 + 16.6 + 7.9 hours by the model of Section
3, and about 54 hours at 50 epochs. The study stays at about 30 hours (up to about 40) by spending
the budget where the published searches were short. Searches run 50 epochs with two seeds instead of
30 with three: at 30 epochs 81% of the published optimizer-search runs (64% for SOAP to 90% for SGD)
and 70% of the sharpness-search runs reached their best validation accuracy in the last three
epochs, so the horizon could bias every selection (§6.12). Optimizers keep 32 trials, since an
optimizer's winner sets every cell of a column; sharpness methods get 16, since their space is
searched five times here (once per optimizer) instead of once (under AdamW) and the published
search showed its optimum is flat near the weak end (§6.12).

---

## 4. Decisions and their reasons

- **The per-optimizer sharpness search is included**, although it may return near-ERM settings again
  (§6.12), because the main study tuned the sharpness settings under AdamW only, which may explain
  why the methods trail ERM further under the other four optimizers than under AdamW (§2.32). The
  run made it: the methods' mean gains over ERM stayed close to zero (§2.32), and validation
  accuracy again fell with the method's strength in all 30 searches (rank correlation with the
  radius, or with the `reinforce` weight of MESA and SAF: -0.08 to -0.98).
- **It runs on one task**, ResNet/CIFAR-10, and the headline applies the winner on all eight tasks:
  the transfer across optimizers (§2.32) is removed, the transfer across tasks, which the published
  study had as well, is kept. A search on every task is 7,760 runs instead of 970, about 41 hours
  instead of 9 (54 on the upper estimate). This is the largest limitation the design keeps; a
  per-task stage 2 would need a change to the stage builder and the selection.
- **Each sharpness method inherits the optimizer settings selected under ERM** and searches only its
  own, so the design favours ERM in this respect, as the published one did. A joint search would
  multiply stage 2 by the number of optimizer trials.
- **Seeds.** The published searches used seeds 0 to 2, three of the headline's five, so their
  settings were selected on the validation splits of three of every five of the headline's CIFAR-10
  runs (the searches ran on CIFAR-10 only). Search seeds 10 and 11 are not headline seeds, so no
  headline run repeats a search run or uses its validation split, though the randomly drawn splits
  overlap by about a tenth. The headline keeps the published headline's seeds 0 to 4 on purpose, so
  the two protocols are compared on the same splits and initialisations.
- **Ranges and betas** (Section 2.2): the learning-rate ceilings are raised because the published
  sweep peaks at the top of the range for AdamW and KL-Shampoo (§2.30) and SOAP's and KL-SOAP's
  selected learning rates lay in the top 15% of their ranges; searching betas for SOAP alone gave it
  a dimension the others lacked (§2.27).
- **Kept as published:** the pinned KL revision (§6.3), as upstream's current file changes its
  defaults, handles only two-dimensional tensors and drops two constructor arguments
  (`THIRD_PARTY_NOTICES.md` §A), and would make the KL columns differ from the published ones in
  two ways at once; no warmup and no gradient clipping (§6.4), as adding them would change every
  column and the comparison would no longer isolate the protocol changes. Divergence is recorded
  (Section 6.2), not prevented.
- **A failed run does not stop the study** (Section 1.4 lists what does): it is meant to run to its
  end unattended, so a search stage is selected and frozen at once.

---

## 5. After the run

`results_supplementary/tables/` holds:

| file | content |
|---|---|
| `headline.md`, `headline.csv` | Test accuracy at the validation-selected epoch for every task, optimizer and method: the mean over the seeds that have an accuracy, with a 95% Student-t interval; `n_diverged` and `n_missing` count the other seeds († and ‡ in `headline.md`). |
| `gain_over_erm.csv` | The seed-paired gain of every sharpness method over ERM in the same task and optimizer, in points, with its interval, over the seeds in which both have an accuracy (`n_pairs`). |
| `rankings.csv` | Mean rank of each optimizer and of each sharpness method over the cells, with a bootstrap interval (`analysis.rank_table`, as Table 3 of the paper). |
| `selected_hyperparameters.csv` | Every selected value, the value the search drew (they differ only for SAF's start epoch, which the method raises to its look-back), and the drawn value's position in its range. |
| `timing.csv` | Seconds per step and the ratio to AdamW with ERM on the same task; for a configuration that diverged while it was timed they are empty and `finite` is false (none of the 280 did). |

Only the runs and timing measurements of the frozen selections are read. A seed that diverged has no
accuracy and is left out of its cell's mean, interval, rank and paired gain, so a method that
diverges in two of five seeds and does well in the other three looks as good as those three: read a
cell marked † together with its count.

The tables in `results_supplementary/tables/` were rebuilt with `--tables`. The run itself wrote
them without the columns that count diverged and missing seeds (no headline seed diverged or is
missing) and without the column of values the search sampled, and, in the two rows where the
search drew SAF's start epoch as 1 but SAF started at 2 (it cannot start before its `lookback` of 2
epochs), gave the position of 2 instead of 1; every other value is the same.

The paper reports the run beside the main study: Table 2 gives both protocols, Table 3 the run's
mean ranks, Table 4 the vision results under both protocols, and Figure 3 accuracy against measured
cost on the reference task.

---

## 6. Code changes

Every change keeps the published runs valid: no recorded number changes, every committed run is
still recognised as complete on resume, the published selections are reproduced, and
`paper/verify_claims.py` passes all 289 of its claims.

### 6.1 New files

`supplementary_runs.py` (the command), `optframework/supplementary.py` (the design, the stages, the
selection between them, the stage runner, the timing stage, the cost model and the tables),
`optframework/timing.py` (time per training step of one configuration,
`python -m optframework.timing`), and their tests: 57 in `tests/test_supplementary.py`, 70 in
`tests/test_protocol_changes.py`.

### 6.2 Changes to existing code

The last column names the limitation in `study_limitations.md` that the change concerns.

| file | change | limitation |
|---|---|---|
| `optframework/optimizers.py` | `kernel_view="matrix"` for the KL optimizers; `fallback_lr` and `fallback_weight_decay` for their AdamW fallback, kept in ratio to the scheduled rate by `set_lr`. | §2.4, §6.2; §6.1 |
| `optframework/train.py` | Divergence ends a run and is recorded (Section 1.4; `diverged`, `epochs_completed`, the epoch and reason, NaN result metrics, `*_before_divergence`); an accuracy from a non-finite evaluation is recorded as missing; `optimizer_param_group_sizes` gives the KL-preconditioned share. | §5; §2.4, §2.29 |
| `optframework/analysis.py`, `optframework/studies.py` | Selection within a named cell (`select_tuned(where=)`), with an error instead of a pooled winner, on any metric (`lower_is_better`); a configuration that lost a seed to divergence is not selected while one that lost fewer exists. | §5; §2.10 in part |
| `optframework/search.py`, `optframework/cli.py` | The supplementary spaces; `launcher_lock`; the run options the launcher's handling of failures needs, among them `die_with_parent` (Linux only). | §2.15, §2.30 |
| `optframework/sam.py`, `optframework/gpt.py` | `effective_hparams` (SAF starts its KL term no earlier than `lookback`); a language record says whether activation checkpointing was on. | §6.8 |
| `hpsearch.py` | The launcher lock; no sharpness study or headline on the winners of an unfinished search (`--keep-going` overrides, with a warning, and never freezes them); selection within the study's own task and base optimizer; a SAF selection read back from the index is no longer taken for a superseded one; `tables` warns instead of listing a pooled winner. | §5 |

The defaults of the new options are the published behaviour.

### 6.3 What a run of the published code would do differently now

A published configuration that trains normally follows the published protocol, though not always
its exact arithmetic (§4). New runs differ when a training loss becomes non-finite (the run ends,
recorded as diverged with no score, instead of training on NaN and being scored at near-chance
accuracy; no vision headline run of the main study is affected, as no vision record of the main
study has a non-finite training loss), when a step fails on non-finite weights, gradients or
optimizer statistics or on a failed matrix decomposition (diverged, instead of a crash that a
launcher counted as failed and started again), when no validation loss is finite (diverged,
instead of unmarked NaN metrics), and when an evaluation loss is not finite (the accuracy is
missing, instead of that of the argmax of non-finite logits). No old record is rewritten. Resuming
compares a run's settings, not its code version, so a published results directory continued with
the new code (`hpsearch.py run --out-dir ./results`) would mix records made under the old and the
new rules; the published directories are complete. `hpsearch.py run`
also locks its directory and refuses to build the sharpness studies or the headline on an
unfinished optimizer search.

### 6.4 Changes made after the run

The run used an earlier version of the package on the branch `final_code`.
The changes below were made afterwards; Sections 1 to 5 describe the code with them. The search
spaces are those of the run: the current code plans exactly the runs of the shipped directory
(Sections 1.3 and 2.2).

After the run, we fixed faults in the launcher's handling of failed runs, of hung or dropped GPUs,
of relaunches and of refusals, in the check runs, the plan fingerprint (Section 1.3), the handling
of overflowed optimizer statistics and the marking of diverged runs, the tables (Section 5), the
time estimate (fitted again, its total moved from 32.9 to 30.2 hours, the upper estimate from 43.2
to 40.5) and a refusal of `hpsearch.py`. In the published supplementary run no run failed
and no GPU was dropped, and no run has a non-finite loss or score without being recorded as diverged
(26 runs are recorded as diverged, all of them SGD runs of the optimizer search).
