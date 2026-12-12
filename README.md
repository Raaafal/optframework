# optframework

A small, transparent framework for benchmarking optimizers and Sharpness-Aware
Minimization (SAM) variants under a single equal-budget protocol (the same
number of search trials for every method of a search; `study_limitations.md`
§2.21 has the one exception), on tiny vision models and on GPT-2 (a new vision
model is one registry entry). The optimizer and the SAM variant are
orthogonal: any of the optimizers composes with any of the SAM variants (SAF
excepted on GPT-2) by changing one word on the command line, and each run's
configuration is logged, so each reported number is traceable to it.

This repository accompanies the paper *optframework: Open, equal-budget
benchmarking of first- and second-order optimizers and sharpness-aware
minimization*. The run records, tables, and figures behind the paper are
committed under `results/` (vision) and `results_llm_h100/` (language), and the
records and tables of its supplementary vision run under
`results_supplementary/`; `results_calib/` holds the six calibration runs that
set the language training length. `results_anchor/` holds the A100 repeats of
three language runs, a check that they reproduce on another GPU, and
`results_rho_tuned/` 18 follow-up language runs of SAM and ASAM at larger radii;
neither is counted in the paper's 3,377 runs (`study_limitations.md` §2.21,
§2.22 and §2.28). See [Reproducing the published
results](#reproducing-the-published-results).

## Contents

- [Install](#install)
- [What is included](#what-is-included)
- [Quick start](#quick-start)
- [Reproducing the published results](#reproducing-the-published-results)
  - [The supplementary vision study](#the-supplementary-vision-study)
- [Extending](#extending)
- [Tests](#tests)
- [License and citation](#license-and-citation)

## Install

From the repository root:

```bash
pip install -r requirements.txt        # core: torch, torchvision, numpy, scipy, pandas, matplotlib, psutil, pytest
pip install -r requirements-llm.txt    # GPT-2 benchmark: transformers, datasets, tiktoken (the llm-smoke preset needs transformers too)
pip install -e .                       # optional: makes `python -m optframework.*` work from any directory
python -m optframework.fetch_kl        # one-time: fetches the KL optimizers (see below)
```

On a host without a GPU, install the CPU build of PyTorch first; the default
`torch` wheel on Linux pulls in several GB of CUDA libraries:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

`requirements*.txt` give version ranges. `requirements-lock.txt` pins the exact versions of an
environment (Python 3.13) in which the full test suite passed, every table and figure was
regenerated from the committed records, and all 289 claim checks pass; `ENVIRONMENT.md` records
the environment of the published training runs (PyTorch 2.9.0, Python 3.11).

Without `pip install -e .`, run the commands from the repository root (the
scripts `run.py` and `hpsearch.py` work from anywhere when called by their
path, e.g. `python <repo>/run.py`).

The KL optimizers (`kl-soap`, `kl-shampoo`) are not bundled: their upstream
repository specifies no license, so the file cannot be redistributed. The
`fetch_kl` command downloads the official implementation directly from the authors'
repository (pinned to an exact commit and checksum-verified) and applies small
documented changes. Everything else works without it (the affected tests skip,
and `kl-soap`/`kl-shampoo` explain what to run); `THIRD_PARTY_NOTICES.md` has the details.

Network access: `python -m optframework.fetch_kl` downloads from
`raw.githubusercontent.com`; the image datasets come from their torchvision
mirrors; the language benchmark needs `huggingface.co` and the host it
redirects downloads to (currently `us.aws.cdn.hf.co`) for WikiText-103 and the
GPT-2 weights, and `openaipublic.blob.core.windows.net` (the GPT-2 BPE for
`tiktoken`) on first use, after which it runs offline from `./data` and the
Hugging Face cache.
`run.py` and `supplementary_runs.py` download a missing dataset by default
(`run.py --no-download` turns this off), `hpsearch.py` only with `--download`
(its `llm` and `llm-quick` presets download by default).

## What is included

Optimizers (`--optimizer`): `adamw` and `sgd` (PyTorch), plus three
second-order methods: `soap` (vendored from
[nikhilvyas/SOAP](https://github.com/nikhilvyas/SOAP)), and `kl-soap` /
`kl-shampoo` (fetched from
[yorkerlin/KL-Methods](https://github.com/yorkerlin/KL-Methods); see Install).
The KL optimizers precondition only tensors that squeeze to 2D/3D, so a small
`HybridOptimizer` routes everything else (1D norms/biases, 4D conv kernels
without a side of 1, very large embeddings) to AdamW, by default at the KL
optimizer's learning rate and weight decay (`study_limitations.md` §6.1). The
optimizer hyperparameter `kernel_view="matrix"` hands the 4D kernels to the KL
optimizer as matrices instead; it is off by default (the published routing) and
used by the supplementary study below.

SAM variants (`--sam`): `erm` (no sharpness term), `sam`, `asam`
([davda54/sam](https://github.com/davda54/sam)), `looksam`
([Liu et al., CVPR 2022](https://doi.org/10.1109/CVPR52688.2022.01204)), `msam`
([MarlonBecker/MSAM](https://github.com/MarlonBecker/MSAM)), and the
"for free" pair `saf` / `mesa` ([AngusDujw/SAF](https://github.com/AngusDujw/SAF)).
Provenance and license status of all
vendored code are documented in `THIRD_PARTY_NOTICES.md`.

Models (`--model`): four tiny vision models (`mlp`, `cnn`, `resnet`, `vit`;
at most 11,650 parameters on the 10-class benchmarks, more on CIFAR-100) and GPT-2
(`gpt2`, `gpt2-medium`, `gpt2-large`, fine-tuned from pretrained weights).

Datasets (`--dataset`): `cifar10`, `cifar100`, `svhn`, `fashionmnist`,
`mnist`, `synthetic` (offline), and for language modeling `wikitext103`,
`wikitext2`, `lm-synthetic` (offline).

Evaluation protocol of every published run, and the default: a validation
split selects the reported epoch, and the official test split is only
reported and never used for selection (`test_acc_at_best_val`). For the
vision datasets the validation split is held out from the training data
(`--val-fraction`, default 0.1); WikiText uses its own official validation
split.

## Quick start

A single run names one optimizer and one SAM variant:

```bash
python run.py --sam sam --optimizer adamw --model resnet --dataset cifar10 \
              --epochs 100 --lr 0.001 --rho 0.05
```

Sweeps run the Cartesian product, each run isolated in its own subprocess:

```bash
python run.py --sam msam --optimizer kl-soap --models mlp,cnn,resnet,vit \
              --datasets cifar10,fashionmnist --seeds 0,1,2 --workers 4
```

Any method hyperparameter can be passed generically
(`--sam-hparam k=5 --opt-hparam precondition_frequency=10`), and two opt-in
probes measure sharpness on a fixed batch with weights restored bit-for-bit:
`--log-sharpness` (gradient norm, and loss rise after one ascent step of fixed
radius 0.05 along the normalised gradient, the same for every run whatever its
own `--rho`) and `--hessian-sharpness` (Hessian lambda_max by power iteration, trace by
Hutchinson's estimator).

Each run writes a self-describing JSON record (`config_flat`, per-epoch
`history`, `summary`, `metadata` including resolved hyperparameters, FLOPs
accounting, and hardware) plus a `.jsonl` per-epoch curve, and appends one
flat row to `index.jsonl`. Aggregate over seeds with:

```bash
python -m optframework.aggregate results/headline/index.jsonl test_acc_at_best_val
```

## Reproducing the published results

One driver runs a whole study plan: the equal-budget searches and then the
figures and tables. The methodology is specified in `HPSEARCH.md`; scale is set
by the preset. Two smoke presets validate the identical pipeline end to end
at toy scale, offline and on CPU if need be: `quick` (vision, synthetic
data) and `llm-smoke` (a tiny random-init GPT on a synthetic token stream):

```bash
python hpsearch.py run --preset quick --device cpu --workers 2       # writes ./runs/quick
python hpsearch.py run --preset llm-smoke --device cpu --workers 2   # writes ./runs/llm-smoke
```

Each takes minutes. They check that every stage runs, not which method is best.

Vision (4 models x 2 datasets x 7 SAM x 5 optimizers; about 2,950 runs
with the searches and sweeps; `plan` estimates two days on one A100 at
`--workers 16`, 64 hours at the default 12):

```bash
python hpsearch.py plan --preset publication_full   # list studies, run counts, time; trains nothing
python hpsearch.py run  --preset publication_full --download --out-dir ./results
```

Language (GPT-2 124M/355M/774M on WikiText-103, 6 SAM x 5 optimizers; `plan`
estimates about 800 GPU-hours, eight to nine days on four H100s with one
fine-tune per GPU; the study's 420 runs total 891 GPU-hours, of which the seed
supplement below took 57 and SGD's rerun on an A100 73):

```bash
python hpsearch.py run --preset llm-h100 --download --out-dir ./results_llm_h100
```

Pass `--download` on the first run of either domain to fetch the datasets
(WikiText-103 is then tokenised once into `./data/wikitext103`; the run
records a manifest with the token files' SHA-256).

A follow-up run extends the language headline with seeds 3-4 for ten GPT-2 Large
cells (AdamW and KL-Shampoo, every sharpness method but LookSAM), chosen after
the first three seeds: SGD aside, the six widest intervals of the language
headline were in those two rows (see the paper and `study_limitations.md`
§2.17). It is the language command restricted to those cells;
`run_seed_supplement.py` is a shortcut for it:

```bash
python hpsearch.py run --preset llm-h100 --out-dir ./results_llm_h100 --only headline \
    --models gpt2-large --optimizers adamw,kl-shampoo \
    --sams erm,sam,asam,msam,mesa --seeds 3,4
```

`--models`, `--optimizers` and `--sams` narrow any preset, and `--seeds`
replaces its headline seeds; every config is built as the full run builds it,
and such a run never freezes a hyperparameter selection in `selection.json`.

Completed runs are skipped, so an interrupted study continues where it stopped
and, on a CUDA machine, the commands above resume the committed studies rather
than recompute them. (A CPU run counts as a separate experiment: on a CPU-only
host the full commands refuse to run into the committed indexes, see below,
while a narrowed one, such as the supplement, would start new CPU runs.)
`run.py` resumes the same way (pass `--rerun` to run a config again). To re-run
a study from scratch, point `--out-dir` at a fresh directory.
`--dry-run` prints, per study, how many runs are already complete and which
would run (on a CPU-only host, add `--device cuda` to check the committed GPU
runs). When a study's index holds runs but none of the planned ones (they
were made with other settings, such as `--deterministic` or another device
type), the driver refuses to add a second experiment to it (`--allow-recompute`
overrides).

Each study's validation-selected hyperparameters are frozen in
`<out-dir>/selection.json` (the language study ships its own; the vision
selection, listed in `results/tables/tuned_hyperparameters.csv`, is re-derived
from the committed indexes and frozen by the first full `run` into
`./results`). When a method's search space is changed, the next `run`
re-selects that method from the new trials alone and moves its superseded runs
to `<out-dir>/superseded/`; every other method is reused as it is (a changed
space of the primary optimizer, on whose selection the sharpness studies are
built, stops the run instead).

Before adding runs to a committed study on another
machine or software stack, `python run_anchor.py` repeats three
committed runs and checks that they still reproduce. Move `./results_anchor/`
aside first: it holds the committed A100 repeats of `study_limitations.md`
§2.21, so the script would run nothing and report their comparison with the
committed H100 runs.

`python run_rho_tuned.py` is the plan of the 18 larger-radius language runs in
`./results_rho_tuned/` (SAM at rho 0.2 and ASAM at rho 0.8 with AdamW, three GPT-2
sizes, seeds 0-2). On the committed records it runs nothing; `--dry` lists the
plan. The radii were chosen after the radius scan's results, test results among
them, had been seen, so these runs are outside the study's protocol and totals
(`study_limitations.md` §2.22).

Figures and tables can be rebuilt at any time from the committed records,
without re-training anything:

```bash
python hpsearch.py figures --preset publication_full --out-dir ./results
python hpsearch.py tables  --preset publication_full --out-dir ./results
python hpsearch.py figures --preset llm-h100 --out-dir ./results_llm_h100
python hpsearch.py tables  --preset llm-h100 --out-dir ./results_llm_h100
python paper/make_figures.py     # Figs. 2 and 3 of the paper at printed size (and two rank panels it does not print), into paper/figures/
```

The statistics the paper states *in prose* are checked the same way, each
against the value printed in the paper, which the script holds as a constant:

```bash
python paper/verify_claims.py     # 289 claims; exit status is non-zero if any drifts
```

The script's docstring says which claims need PyTorch or pytest and gives the exit statuses.

Known caveats of the study design are collected in `study_limitations.md`.

The main study's runs were made with earlier code than this branch's. The
branch `final_code_main_runs` keeps the code that produced them.

### The supplementary vision study

The main study's protocol has limits that a rerun of the vision benchmark can
address (`study_limitations.md` §2.4, §2.31, §2.32 and §6.12): optimizer
settings tuned on one task and reused on seven, sharpness settings tuned under
AdamW only, searches shorter than the headline, and KL optimizers that
precondition a minority of the convolutional models' parameters. One command runs the
benchmark again under a changed protocol, into a directory of its own:

```bash
python supplementary_runs.py --out-dir ./supplementary_rerun   # run everything; run it again to continue
python supplementary_runs.py --plan     # stages, run counts and estimated time; runs nothing
python supplementary_runs.py --smoke    # the whole pipeline in minutes on synthetic data
```

It runs an optimizer search on each task, a sharpness search under each
optimizer (on the reference task; the sharpness settings are still reused
across the tasks), the headline matrix on seeds the searches do not use, and a
timing of every cell: 4,930 training runs and 280 timing measurements.
`SUPPLEMENTARY_RUNS.md` documents the design, the reason for each
decision and the code changes made for it.
The published results in `results/` and `results_llm_h100/` are not touched.

The study's records, selections, log and tables are in
`results_supplementary/`, made with an earlier commit of this branch (changes
since: `SUPPLEMENTARY_RUNS.md` Section 6.4). The current launcher refuses to
continue that directory (exit status 3, Section 1.3), so a new run needs a
fresh `--out-dir`.

## Extending

A new vision model is one entry in `MODELS` in `optframework/models.py`: a
module built from `in_channels` and `num_classes` that returns
`(batch, classes)` logits. Adding its name to `MODEL_ORDER` in
`optframework/plots.py` puts it in the per-model heatmap too.

A new optimizer is one registry entry in `optframework/optimizers.py`:

```python
OPTIMIZERS["myopt"] = lambda params, lr=1e-3, weight_decay=0.0: MyOptimizer(
    params, lr=lr, weight_decay=weight_decay)
```

The builder's named arguments (not `**kwargs`) are the hyperparameters the
optimizer takes: the registry reads them from its signature and rejects any other.

A new sharpness method subclasses `SharpnessMethod` in `optframework/sam.py`;
its hyperparameters are the named arguments of its `__init__` after `model` and
`base_optimizer` (as `rho=0.05` is SAM's):

```python
class MyMethod(SharpnessMethod):
    def __init__(self, model, base_optimizer, rho=0.05, **kw):
        super().__init__(model, base_optimizer, **kw)
        self.rho = rho

    def effective_hparams(self):                  # the values in effect, defaults included
        return {"rho": self.rho}

    def step(self, x, y, loss_fn, idx=None):
        ...                                       # forward/backward passes, self.opt.step()
        self._count_passes(2, 2, x.shape[0])      # e.g. two forward and two backward passes
        return loss_value, logits
SAM_METHODS["mymethod"] = MyMethod
```

Either immediately works with every model and dataset through `run.py`. To
include it in the equal-budget searches, declare its hyperparameter space in
`optframework/search.py` (vision and language have separate tables) and add its
name to a preset's `optimizers` or `sams` in `optframework/studies.py`; the
study's runs, tables and rank statistics then include it. To draw it in every
figure, also add it to `METHOD_ORDER` or `OPT_ORDER` in `optframework/plots.py`,
which set the figures' order and colours. Give the name its printed
spelling in `DISPLAY` there too: the registry tests require a display name for
every optimizer and method. A new optimizer also needs a marker in `OPT_MARKER`, or the
Pareto plot draws it with AdamW's circle.

## Tests

```bash
python -m pytest
```

Over 590 tests cover the registries, the optimizer builders (including a check that the `adamw`
registry entry matches `torch.optim.AdamW` after ten steps), every SAM variant and vision model
end-to-end through the trainer, the search samplers and statistics, the study driver, the
supplementary study's launcher, the figures and the CLI. Each sharpness method's step is
additionally checked against a hand computation of its update rule (and, for the perturbing ones, to
restore the weights bit for bit at zero learning rate), and the Hessian probes are validated against
closed-form eigenvalues and traces. Tests that need the fetched KL optimizers or the language extras
skip without them; `--require-kl` and `--require-llm` make them fail instead.

## Note for Windows users

On Windows, a long-lived process that loops many trainings with a
torchvision dataset (e.g. CIFAR-10) has died intermittently with a silent exit 255. `run.py`
sidesteps it: every multi-run sweep isolates each run in its own subprocess.

## License and citation

MIT for the original code (see `LICENSE`, also provided as `LICENSE.txt`); the
vendored and adapted components keep their upstream terms, per `THIRD_PARTY_NOTICES.md`,
with the full Apache-2.0 text at `licenses/Apache-2.0.txt` and PyTorch's license at
`licenses/PyTorch-LICENSE.txt`. To cite the framework, use
`CITATION.cff` or cite the paper above; please also cite the original method
papers when using the corresponding components.

**AI usage.** The authors used Claude Code (Anthropic) as a coding assistant. They reviewed
all of the code and take full responsibility for it.
