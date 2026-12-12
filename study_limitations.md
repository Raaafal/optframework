# Study limitations and known caveats

Numbers come from the committed records and code unless a paragraph says otherwise, and
`paper/verify_claims.py` re-checks 289 statements of the paper against them. A cell is one task,
optimizer and sharpness method, averaged over seeds.

## 1. Packaging & licensing

### 1.1 License
The code is MIT-licensed (third parties: `THIRD_PARTY_NOTICES.md`); the KL optimizers' file, whose
upstream has no license, is not distributed but fetched (`python -m optframework.fetch_kl`) at a
pinned, checksum-verified commit, so KL-SOAP and KL-Shampoo can be installed only while upstream
keeps it. No code was copied from the GPL-3.0 repository MarlonBecker/MSAM.

### 1.2 Bundled results and their scope
The paper reports the committed results compactly, as validation of the framework: the software is
the contribution.

### 1.3 Maturity / public development history
The framework was written for this study, so its public development history is short.

### 1.4 Reproducibility environment
All 3,377 main-study records came from the same package, PyTorch, Python and CUDA versions
(`ENVIRONMENT.md`). The tables regenerate from the committed records byte for byte, and the figures
with the same content (`requirements-lock.txt` pins an environment). GPU training does not in
general repeat bit for bit, and the published runs did not use `--deterministic`.

## 2. Empirical / scientific limitations

### 2.1 Tiny vision models
The vision models are small by design (at most 11,650 parameters in this study), so findings may not
transfer to large ones; fine-tuning GPT-2 (124M to 774M parameters) addresses scale only in part.

### 2.2 A benchmark, not a new method
The framework adds no new method; it applies Momentum-SAM, unchanged, over SOAP and the KL
optimizers (§2.7).

### 2.3 The scope of the "second-order × SAM" gap claim
Libraries offering SAM variants beside second-order optimizers exist, and so do curvature-aware
sharpness methods; the gap claimed is only that no equal-budget benchmark of the two across vision
and language was found in the literature.

### 2.4 The KL optimizers precondition only 2D/3D tensors (partial second-order)
KL-Shampoo and KL-SOAP leave vectors, most 4D convolution kernels and GPT-2's token embedding (a
side above 10,000; 8% of the weights at 774M, 31% at 124M) to an AdamW fallback, and precondition
1.6-6.2% of the weights of `cnn` and `resnet` in the main study, 93-99% of every model in the
supplementary run (§6.2).

### 2.5 SAF excluded at language-model scale
SAF would have to store the logits of every training token over the whole vocabulary (50,257 values
for each of 15 million tokens, about 3 TB per stored epoch), which is infeasible, so language has
six sharpness settings where vision has seven.

### 2.6 Compute estimates vs. measured FLOPs
Logged FLOPs leave out the optimizer's arithmetic (§6.6) and the recomputation of activation
checkpointing (§6.8).

### 2.7 Momentum-SAM perturbs in gradient space, not preconditioned space
Momentum-SAM keeps its own momentum buffer of raw gradients and never reads the optimizer's state,
so it composes with every optimizer; over SOAP and the KL optimizers it runs unchanged, perturbing
in gradient space, not preconditioned space.

### 2.8 Language-model evaluation is bfloat16-quantized (metric resolution)
Perplexities move in steps of about 0.07% at 774M, 0.14% at 355M and 0.2% at 124M. At every size and
sharpness setting the best optimizer leads the second by more than a step; SAM's median margin over
ERM is 0.075% (12 pairs of §2.10). At SAM's and ASAM's selected radii the perturbation is mostly
rounding (measured on pre-trained GPT-2 124M); its effect on perplexity was not measured.

### 2.9 The rank CIs resample cells, and cells sharing a task are not independent
The optimizers are ranked in 56 vision groups that are only 8 tasks under 7 sharpness settings, so
the rank intervals show spread, not significance. Resampling whole tasks, SOAP's vision interval
([1.04, 1.87]) still overlaps no other optimizer's (the nearest, KL-Shampoo's, begins at about 2.3);
in language, resampling the three sizes, the four non-SGD optimizers' intervals all overlap.

### 2.10 Language runs select on validation accuracy but are reported and ranked on perplexity
Choosing a run's epoch on validation perplexity instead of accuracy (first epoch on ties;
hyperparameters unchanged) changes it in 111 of the 290 headline runs: KL-SOAP still ranks first and
SGD last, but SOAP and KL-Shampoo swap places, and SAM beats or ties ERM in 9 of the 12 pairs of a
size and a non-SGD optimizer (11 on accuracy; a difference below a tenth of the evaluation
resolution of §2.8 counts as a tie; 10 with the last of tied epochs).

### 2.11 On the reference task, the separate rho sweep and the main results both put SAM ahead of ERM
On ResNet/CIFAR-10 with AdamW, a 30-epoch radius sweep puts SAM 0.64 points above ERM and the
headline 0.49 points above (on all five seeds), each at its own tuned radius, and near the
headline's radius the sweep puts SAM 0.11 points below ERM. That ERM ranks best on the small vision
models holds on average over all 40 (task, optimizer) groups (SAM is above ERM in 10), not in
ResNet/CIFAR-10.

### 2.12 "SOAP ranks first on vision" is carried by the cells where KL preconditioning is largely inactive
SOAP has the best accuracy in 25 of the 28 `cnn` and `resnet` groups of §2.9 (the KL optimizers
mostly on their AdamW fallback), in 13 of the 14 `vit` groups (they precondition 42-93% of the
weights), but in 6 of the 14 `mlp` groups (98-99%); a KL optimizer is best in the other 8. So SOAP's
first place does not rest on those cells alone: it holds on `vit` and is lost only on `mlp`. Over
all 56 groups a second-order optimizer is best in 54 and AdamW in two. In the supplementary run,
where the KL optimizers precondition 93-99% of every model, SOAP is best in 25 groups, KL-SOAP in 24
and KL-Shampoo in 7.

### 2.13 The KL pair's language order depends on model size
Of the two, KL-Shampoo has the lower perplexity in all six sharpness settings at 124M, KL-SOAP in
all six at 355M and 774M; in all 18 a second-order optimizer has the lowest perplexity, though at
124M only KL-Shampoo beats AdamW.

### 2.14 Collapsed runs in two language SGD cells
Three 355M SGD runs collapsed, so two cells have mean perplexities of 1368 and 616 where their other
seeds score between 16 and 17. Without them MESA ties SAM for the best language sharpness rank, and
the optimizer order does not change.

### 2.15 LookSAM's last place tracks its reuse step, at the edge of its declared range
In the main study's vision search, LookSAM's validation accuracy falls the more it reuses its
sharpness direction, and the selected configuration has nearly the least reuse its range allows; the
supplementary search, with a wider range among other changes (§7), selects a smaller reuse weight
(with reuse on more steps under SOAP and KL-SOAP), and there LookSAM is no longer last. The main
study's radius sweep agrees: it ran LookSAM **at the package defaults** (`alpha` 0.7, `k` 5), and
its records (`results/rho_sensitivity/index.jsonl`: ResNet/CIFAR-10, AdamW, 30 epochs, 11 radii × 3
seeds) show that none of its 33 LookSAM runs passes 36% test accuracy at its validation-selected
epoch at any radius (highest run 35.99%; best three-seed mean 33.82%, at rho 0.1); ERM in the same
sweep reaches 69% to 70%. The paper does not use this sweep: its 135 runs count only towards the run
and run-hour totals in its Table 2, and LookSAM's rank there comes from the headline runs
**at the searched settings.**

### 2.16 In language, the search set MESA to start at the third epoch, so MESA is ERM until then
In three 774M cells every MESA run's reported epoch comes before its KL term starts, so it repeats
ERM; in the other twelve (size, optimizer) groups none does. The three cells' 11 same-seed pairs of
MESA and ERM runs differ in test perplexity by a median 0.068% (one evaluation step, §2.8), and by
3.31% in the one pair whose runs select different epochs: run-to-run noise.

### 2.17 The language seed supplement was chosen after seeing the three-seed results
Ten GPT-2 Large cells received two extra seeds. With seeds 0-2 only, the optimizers and the
sharpness methods rank in the same order, and SAM beats or ties ERM in 10 rather than 11 of the 12
pairs of §2.10.

### 2.18 At 355M, ten of the language headline's seed-0 runs use the seed-settings of a search trial
Those runs used the same '0' seed in hyperparameter search and in final runs, however this did not
influence weight initialization, since the runs started from pretrained weights; the seed still set
the data order and dropout masks. They are separate runs and show no advantage on the metric the
search selected on (validation accuracy above the mean of seeds 1 and 2 in 5 cells, below it in 5);
their test perplexity is 0.14-0.54% lower in the six AdamW cells, 0.27-0.34% higher in two of the
other four and within 0.04% in the last two. Without these ten runs the optimizers rank in the same
order.

### 2.19 GPT-2 trains with dropout, so two-pass methods see two dropout masks
As in davda54/sam, whose SAM/ASAM we adapted, each pass draws a fresh mask; the SAM authors' own
code shares one mask between the two passes, which was not tried. The vision models have no dropout.

### 2.20 The language test-to-train perplexity ratio is conservative
Training perplexity is averaged over the epoch with dropout on, so the ratio understates
overfitting; validation loss ends 5.6-11% above its minimum in all 16 non-SGD ERM runs at 774M.

### 2.21 The language SGD arm was searched twice, on another GPU
In the first search four of six trials diverged, one reached 5.1% and one 37% validation accuracy
(43% or more in every trial of the other optimizers), and its headline runs ranked last everywhere,
so SGD alone was searched again in a revised space, five points were added to its learning-rate
sweep, and its headline runs were repeated, all on an A100. The second search can only favour SGD,
which still ranks last at 124M and 355M and third at 774M. Three H100 runs (AdamW with ERM at 355M)
repeated on the A100 match the test perplexity of every epoch within 0.41%, but two of them select a
later epoch and report 1.30% and 1.44% higher test perplexity; 52 of the 54 SGD runs select their
last epoch, so they cannot select a later one. Unlike the other optimizers at 355M and 774M, SGD has
not begun to overfit by the fourth epoch, so a longer horizon would probably help it, and no
sharpness method improves SGD/ERM's mean by more than 0.12%.

### 2.22 In the language search, a wide range of SAM's and ASAM's radii gives nearly the same validation accuracy
The six trial radii of SAM, and of ASAM, differ in best validation accuracy by 0.03 and 0.02 points,
against up to 0.04 between a search trial and its repeat (§2.18), so the selected radii (0.0078 and
0.013) are close to arbitrary. In 18 follow-up AdamW runs at radii 26 and 62 times larger
(`results_rho_tuned/`; radii chosen after test results had been seen), SAM's mean test accuracy over
seeds 0-2 differs from ERM's by -0.35 (124M) to +0.22 points (774M), but by at most 0.04 at the
selected radius. In test perplexity, SAM and ASAM at these radii are worse than ERM on every seed at
124M (by 3.0% and 1.5%), better on every seed at 355M (by 1.2% each), and at 774M better than ERM's
mean in two of three runs each. At 355M they lift AdamW from fourth to second under SAM and ASAM,
0.2-0.4% behind KL-SOAP; a second-order optimizer still ranks first at every size and setting.

### 2.23 At 774M the ordering might reflect hyperparameter transfer
The settings tuned at 355M were reused at 124M and 774M, where the memory-capped batch is 40 and 12,
not 24; from 355M to 774M the test perplexity of SOAP and KL-SOAP falls by 6-9% in every sharpness
setting, that of AdamW and KL-Shampoo by under 1% or rises, and without 774M KL-SOAP and KL-Shampoo
are nearly level at the top of the language ranking.

### 2.24 On the vision reference task the optimizers did not all run on the same GPU type
109 of the 1,400 vision headline runs (every AdamW, SGD and SOAP run on ResNet/CIFAR-10 and four
KL-SOAP runs there) ran on an A100 and the rest on H100s, so only comparisons involving a KL
optimizer cross GPU types; the recorded software is the same. No vision run measures the GPU's
effect, but SOAP's worst cell on that task (74.18%) is above every other optimizer's best (72.66%,
SGD's, also on the A100).

### 2.25 Tuning the radius separately from the learning rate is supported on the reference task
In a grid of 8 learning rates × 8 radii × 3 seeds (`results/interaction`; AdamW with SAM, at weight
decay 0.01, not the tuned 3.6×10⁻⁵) the best radius on validation accuracy is among the three
smallest at every rate and tends to rise with it, but the radius of the grid's best cell (0.0027) is
within 0.21 points of the best at every rate (0.39 on test accuracy), each time less than the median
seed standard deviation of that rate's eight cells. The paper does not use this grid; it supports
the paper's separate tuning for SAM on AdamW on this task.

### 2.26 The Hessian probe mostly measures which optimizer ran
In all 8 vision tasks KL-SOAP's runs have the highest median top Hessian eigenvalue and KL-Shampoo's
the second, and the optimizer accounts for 57-91% of the eigenvalue's rank variance on each task, so
a correlation pooled over optimizers mostly compares optimizers: its sign follows which optimizers
are accurate on the task (-0.89 on cnn/Fashion-MNIST, +0.54 on mlp/CIFAR-10). Within a (task, optimizer) group the
eigenvalue's rank correlation with test accuracy is positive (sharper runs more accurate) in 34 of
the 40.

### 2.27 SOAP's search covers its betas, AdamW's does not
On vision the search picked SOAP's default betas, and SOAP's median trial beats every other
optimizer's best; the supplementary run fixes SOAP's betas, and SOAP still outranks AdamW there on
every model. In language the first-ranked optimizer, KL-SOAP, has no betas in its search.

### 2.28 Calibration, failed and retried runs, and what the totals count
The study's 3,377 runs are 2,951 vision, 420 language and 6 calibration runs (355M, AdamW with ERM,
SAM and ASAM), which set the four-epoch horizon; the superseded SGD runs, the three A100 repeats
(§2.21) and the 18 larger-radius runs (§2.22) are not counted. Some 774M runs hit a time limit or
ran out of memory and were rerun from scratch (how many was not logged); such failures do not depend
on a run's result.

### 2.29 What the published records identify
No main-study record names a code revision, a library version beyond PyTorch, CUDA and cuDNN, or a
checksum of the data or the GPT-2 weights. The code they were made with is the one the branch
`final_code_main_runs` keeps; its `requirements.txt` then gave only lower bounds and did not list
the language-model libraries. Ten of the "supplementary runs" repeat main-study
settings (`mlp`, SGD, ERM) and reproduce the original records exactly.

### 2.30 The vision learning-rate sweep peaks at the top of the range for AdamW and KL-Shampoo
On ResNet/CIFAR-10 a wider range might have tuned AdamW and KL-Shampoo a little higher: the sweep's
top rate beats the grid points nearest the tuned rates by less than one point. The tuned rates are
not at an end of their range, but 15 of the main study's 59 selected values sit at or almost at an
end of their range (the first or last of an ordered set of options, or within 1% of the range's
width on the search scale).

### 2.31 In the main vision study, the KL-specific settings were selected on the reference task only
The main study tuned each optimizer on ResNet/CIFAR-10, where the KL optimizers precondition 1.6% of
the weights and validation accuracy followed the learning rate, not the KL-specific settings
(`init_factor`, `precondition_frequency`), which were then used unchanged on `mlp` and `vit`. The
supplementary run searches every optimizer on every task, and there too validation accuracy has
almost no rank correlation with those settings (|Spearman| at most 0.17).

### 2.32 In the main vision study, the sharpness methods' mean gain over ERM is slightly negative, less so under AdamW
Every method's mean gain over ERM, over all optimizers and tasks, is negative (-0.06 to -0.51
accuracy points; averaged over the methods, -0.06 under AdamW and -0.15 to -0.23 under the other
optimizers), with sharpness settings tuned under AdamW alone on ResNet/CIFAR-10; with each method
searched under each optimizer (the supplementary run) it is +0.015 to -0.22. A sharpness method
gains half a point or more in 1 of the main study's 240 cells and in 5 of the supplementary run's.
Both runs keep the optimizer settings selected for ERM, which slightly favours ERM.

### 2.33 Zero-width intervals and impossible (negative) lower bounds on perplexity in the released language table
In `results_llm_h100/tables/headline_tuned.csv`, 17 of the 90 cells have a seed interval of zero
width due to the datatype precision (see §2.8) and the two SGD cells with collapsed runs (§2.14) a
negative lower bound; the paper does not report that table's intervals.

## 3. Platform caveat
On Windows a long-lived process that runs many experiments can die without an error message, so a
sweep runs each in its own subprocess.

## 4. Code changes made after the main study
Fixes made after the main study change no recorded number, but some make a new run differ from a
published one: the released code reproduces the published protocol, not its exact arithmetic. The
main-study code for reproduction is on the `final_code_main_runs` branch.

## 5. Known code issues
The released code has identified issues for further development, and none of the issues changes a
published number. Three have since been fixed, for new runs: an unfinished search no longer feeds
later studies, a method found in several cells is no longer pooled into one winner, and a diverged
run is recorded without a score. Others stay, among them: runs have no checkpoints, a result made
again with `run.py --rerun` does not replace the first one in the tables, the bfloat16 path of the
language runs is untested by automated tests, a new record's `code_version` can name the commit of
an unrelated enclosing repository, and its corpus checksum is reused while the file sizes match. A
new record stores its `code_version`, but resuming a partly finished sweep does not compare it: a
run counts as done when the output directory holds a record with the same settings, so a rerun
after a code change needs its own output directory.

## 6. Methodological caveats
None of the caveats below changes a published number or invalidates the two headline findings (a
second-order optimizer ranks first in each domain; sharpness-aware methods add little). Every method
was compared with a public implementation (`THIRD_PARTY_NOTICES.md`).

### 6.1 The KL optimizers' AdamW fallback runs at the KL optimizer's learning rate and weight decay
In the main study's vision runs the fallback's weight decay is about 1,100 to 1,700 times AdamW's.
On `cnn` this can decide a cell: in a one-seed CPU test on CNN/CIFAR-10 (not committed), KL-SOAP
scores 64.2% with its published settings and 69.1% with AdamW's weight decay, against 67.1% for
AdamW; KL-Shampoo was not tested. On that task SOAP's ERM cell (73.8%) still leads. **The
supplementary runs largely remove this issue, because the AdamW fallback holds only 1-7% of the
weights there (§2.4).**

### 6.2 Which weights the KL optimizers precondition depends on tensor layout and input channels
A 4D kernel goes to the KL optimizers only if one of its dimensions has size 1, as in the first
layer on Fashion-MNIST (one input channel) and not on CIFAR-10: on `vit` they precondition 93% of
the weights on the former and 42% on the latter. An option, off by default, now routes every kernel
to them as a matrix; **the supplementary run uses it.**

### 6.3 The KL optimizers are a pinned upstream revision, which upstream has since changed
The published KL results are for the pinned revision (§1.1, §2.29).

### 6.4 No run used warmup or gradient clipping
Every committed record has `warmup_epochs = 0` and the package has no gradient clipping, though
GPT-2 fine-tuning recipes commonly use both.

### 6.5 The Momentum-SAM gain is two of thirty comparisons, with no multiple-comparison adjustment (such as Bonferroni)
Momentum-SAM gains 0.23 points on average with AdamW and with SGD, on 7 of the 8 vision tasks each,
which about one of 30 method-optimizer pairs without any effect would reach by chance (9/256 each);
only the AdamW pair does so in both vision runs.

### 6.6 The measured compute (in FLOPs) counts the model's arithmetic only, and a full count would still understate time
`total_train_flops` leaves out the optimizer's step, so completed runs report equal FLOPs across
optimizers for a given task and sharpness setting; counting it (an analytic count of its matrix
products and factorisations, in no record), SOAP at 774M under ERM costs two to three times AdamW's
FLOPs but 15 times its training time (seeds 0-2, neither with activation checkpointing), so across
optimizers the usable cost measure is time where measured like for like (§6.7).

### 6.7 Some recorded training times are not like for like
Vision runs shared their node, so their times are only rough ratios within one GPU type; language
runs ran one per GPU, so their times compare within one GPU type and one activation-checkpointing
setting (§6.8). **No cross-GPU time comparisons were presented in the paper.**

### 6.8 Activation checkpointing was switched on partway through the 774M runs
Activation checkpointing was off in 26 of the 110 headline runs at 774M (AdamW's of seeds 0-2;
SOAP's with ERM and SAM, and with ASAM at seeds 0 and 1) and, after out-of-memory failures, on in 84
(inferred from time and memory, by the rule in `paper/verify_claims.py`; not recorded). By design it
leaves the gradients unchanged, so only cost comparisons are affected (the logged FLOPs omit its
recomputation): matched on sharpness method and checkpointing, the 774M second-order runs take 2.4
to 15.4 times AdamW's time. **Cost comparisons where methods differed in activation-checkpointing
settings were not presented in the paper.**

### 6.9 The language study does not fit an 80 GB GPU at its batch sizes
58 of the 420 language runs, every SOAP and KL-SOAP run at 774M among them, allocate more than the
85.09 GB (10^9 bytes; 79.2 GiB) that CUDA reports for the study's A100 80GB, so they reproduce as
published only on a GPU as large as the study's H100.

### 6.10 Four epochs fit best one of the three language sizes
Four epochs are too many at 774M and at the boundary of optimality at 124M: with each run's epoch
chosen on validation perplexity (§2.10), 89 of the 92 non-SGD runs at 774M select their first epoch
and at least 61 of the 72 at 124M their last.

### 6.11 Few search trials and seeds in the language study
For SOAP, KL-SOAP and every sharpness method the two best of the six one-seed trials differ by less
than a trial and its repeat can (§2.22). For SOAP and KL-SOAP one of those two preconditions every
step and the other every fifth, so their recorded cost (§6.8) follows from a choice the search could
not separate from a cheaper one. In 44 of the 48 non-SGD cells at 355M and 774M the test
perplexities of seeds 0-2 span more than SAM's median margin over ERM (§2.8); yet at every size the
leading second-order optimizer beats AdamW in all 18 pairs of runs with the same seed and sharpness
setting.

### 6.12 In the main vision study, the searches stop at 30 epochs
At 30 epochs 81% of the optimizer-search runs are still improving (best validation epoch among the
last three), and the headline runs use 50; in the sharpness search validation accuracy falls with
the strength of every method, which pushes each method towards ERM. These models also leave a
sharpness method little overfitting to remove: the validation loss of the 200 vision ERM headline
runs ends at most 2.1% above its minimum, against 5.6-11% for GPT-2 Large (§2.20). With 50-epoch
searches the supplementary run's mean gains stay near zero (§2.32) and a second-order optimizer is
best in every group (§2.12), so neither headline finding rests on the 30-epoch limit; as that run
also changes other settings (§7), it does not show the limit's effect on single cells.

## 7. Changes made for the supplementary vision study
To address the caveats of §6, the code was changed, and a supplementary vision study was run with
the new code (`SUPPLEMENTARY_RUNS.md`); that code is an earlier version of the code on the branch
`final_code`. The main study's results are unchanged: no main-study record or selection was altered,
the changed selection code reproduces the published selections, and the new behaviour (the fixes of
§5, the kernel routing of §6.2, own settings for the KL fallback of §6.1) is off by default or
applies to new runs only.

The supplementary study (an optimizer search on every task, a sharpness search under every optimizer
on ResNet/CIFAR-10 only, 50-epoch searches, some ranges widened, the convolution kernels routed to
the KL optimizers) addresses §2.4, §2.12, §2.15, §2.24, §2.27, §2.30 to §2.32, §6.2, §6.7 and §6.12
for vision, and §6.1 in part (the fallback keeps the KL optimizer's settings but holds only 1-7% of
the weights). It ran in one launch on four H100 GPUs in which no run failed (26 search runs
diverged, which the study records as a result). Its search budget per cell is smaller than the main
study's, and it differs from the main study in several points at once, so a changed cell cannot be
attributed to one of them. No language run was made afterwards.
