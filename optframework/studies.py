"""The experimental plan: a small set of *studies* that together tune every method and produce
every figure, under one reproducible protocol.

Each study is a self-contained sweep with a clear scientific purpose and a clear output figure:

==================  ===========  ==================================================  ===============
study               search       question it answers                                 figure(s)
==================  ===========  ==================================================  ===============
``lr_sensitivity``  grid (1-D)   how sharply does each optimizer depend on its LR?   lr_sensitivity
``rho_sensitivity`` grid (1-D)   where is each SAM variant's best rho, vs. ERM?      rho_sensitivity
``interaction``     grid (2-D)   does the best rho move with the learning rate?      interaction
``opt_search``      Sobol        equal-budget tuning of each optimizer               expected/partial
``sam_search``      Sobol        equal-budget tuning of each SAM variant             expected/partial
``headline``        composed     tuned optimizer x SAM, across models/datasets       heatmap/pareto/rank
==================  ===========  ==================================================  ===============

The protocol is fixed for *every* run: a held-out validation split selects the epoch (and, for
the search studies, the configuration); the untouched test split is reported; results are pooled
over seeds into confidence intervals (Student-t over seeds, bootstrap for the rank tables). The
optimizer LR and SAM hyperparameters used in the ``headline`` matrix are the
*validation-selected* winners of ``opt_search`` / ``sam_search`` -- so the headline numbers are
tuned, not guessed, and tuned with an equal, declared budget.

Scale is entirely controlled by :class:`Preset`: the same code runs a minutes-long ``quick``
smoke preset and the multi-hour ``publication`` preset.
"""
from __future__ import annotations

import math
import os
import posixpath
from dataclasses import dataclass, field

from .config import ExperimentConfig
from .search import (OPT_SPACES, SAM_SPACES, Param, SearchSpace, axis_space, lr_space, space_for,
                     to_config)

# Wall-clock model for the dry-run estimate. Tiny models on an A100 are *data-loading bound*, so
# throughput is set by host CPU, not the GPU: it scales with the number of concurrent workers
# (until the cores saturate) and a 2x-pass SAM method costs far less than 2x wall-clock. Measured
# aggregate throughput in run-epochs/s, by concurrent-worker count (CIFAR-10, 42-core box):
#   workers=12 -> 1.15,  workers=16 -> 1.34 (short bursts).  Sustained over a multi-hour run on
#   the network filesystem the rate settles lower -- a full ResNet/30-epoch study measured
#   ~0.80 run-epochs/s at workers=16 -- so the steady-state per-worker figure below is the honest
#   one for sizing long runs. The real rate is always reported live during `run`.
THROUGHPUT_PER_WORKER = 0.80 / 16.0      # sustained run-epochs/s per worker (network-FS bound)
THROUGHPUT_SATURATION = 18               # cores saturate beyond ~this many workers
# Relative wall-clock cost per extra method pass (much less than the nominal FLOP factor because
# the dominant cost -- host-side data loading -- is incurred once per step regardless).
METHOD_COST = {"erm": 1.0, "sam": 1.5, "asam": 1.5, "looksam": 1.15, "msam": 1.05,
               "saf": 1.05, "mesa": 1.12}


def throughput_runep_s(workers: int) -> float:
    """Estimated aggregate throughput (run-epochs/s) at a given worker count."""
    effective = min(workers, THROUGHPUT_SATURATION) + 0.4 * max(0, workers - THROUGHPUT_SATURATION)
    return THROUGHPUT_PER_WORKER * effective


@dataclass
class Preset:
    """Everything that sets the *scale* of the search (the methodology is fixed in the builders)."""

    name: str
    # axes
    optimizers: tuple = ("adamw", "sgd", "soap", "kl-soap", "kl-shampoo")
    sams: tuple = ("erm", "sam", "asam", "looksam", "msam", "saf", "mesa")
    rho_variants: tuple = ("sam", "asam", "looksam", "msam")
    primary_model: str = "resnet"
    primary_dataset: str = "cifar10"
    primary_optimizer: str = "adamw"
    headline_models: tuple = ("resnet", "cnn")
    headline_datasets: tuple = ("cifar10",)
    # resolutions / budgets
    grid_lr: int = 9
    grid_rho: int = 9
    interaction_n: int = 7
    sobol_budget: int = 32
    seeds_search: tuple = (0, 1, 2)
    seeds_final: tuple = (0, 1, 2, 3, 4)
    seeds_interaction: tuple = (0, 1, 2)
    epochs_search: int = 30
    epochs_final: int = 50
    # protocol knobs shared by every run
    domain: str = "vision"               # "vision" (tiny models) or "lm" (GPT-2 fine-tuning)
    sharpness_on_headline: bool = True   # enable the (opt-in) gradient-norm probe on the headline
    hessian_on_headline: bool = True     # the costlier Hessian probe (disabled for the LM headline)
    common: dict = field(default_factory=lambda: dict(
        batch_size=128, val_batch_size=256, val_fraction=0.1, augment=True,
        num_workers=2, device="cuda", data_root="./data", download=False,
    ))


PRESETS: dict[str, Preset] = {
    # Minutes-long end-to-end validation of the whole pipeline on the offline synthetic problem.
    # The synthetic task is easy: most runs reach validation accuracy 1.0 on its small validation
    # split, so the selection steps choose among ties (the first configuration in sorted order
    # wins). It checks that every stage runs, not which method is best.
    "quick": Preset(
        name="quick",
        optimizers=("adamw", "sgd", "soap"),
        sams=("erm", "sam", "asam", "msam", "saf", "mesa"),
        rho_variants=("sam", "asam", "msam"),
        primary_model="cnn", primary_dataset="synthetic", primary_optimizer="adamw",
        headline_models=("cnn",), headline_datasets=("synthetic",),
        grid_lr=5, grid_rho=5, interaction_n=4, sobol_budget=8,
        seeds_search=(0, 1), seeds_final=(0, 1, 2), seeds_interaction=(0, 1),
        epochs_search=6, epochs_final=8, sharpness_on_headline=True,
        common=dict(batch_size=64, val_batch_size=128, val_fraction=0.1, augment=False,
                    num_workers=2, device="cuda", data_root="./data", download=False),
    ),
    # A comprehensive CIFAR-10 search with tiny models, sized to finish in a monitorable window on
    # a single A100 (about 8 h at --workers 16 by `plan`'s estimate). Every figure gets enough
    # seeds for confidence intervals and enough budget/grid for clean sensitivity curves.
    "publication": Preset(
        name="publication",
        grid_lr=9, grid_rho=9, interaction_n=6, sobol_budget=16,
        seeds_search=(0, 1, 2), seeds_final=(0, 1, 2, 3), seeds_interaction=(0, 1),
        epochs_search=16, epochs_final=20, headline_models=("resnet", "cnn"),
    ),
    # The maximal search behind the published vision results: larger Sobol budget, five seeds,
    # longer schedules, a second headline dataset. Same code, more compute (about two days on one
    # A100 at --workers 16 by `plan`'s estimate).
    "publication_full": Preset(
        name="publication_full",
        grid_lr=11, grid_rho=11, interaction_n=8, sobol_budget=32,
        seeds_search=(0, 1, 2), seeds_final=(0, 1, 2, 3, 4), seeds_interaction=(0, 1, 2),
        epochs_search=30, epochs_final=50,
        headline_models=("resnet", "cnn", "mlp", "vit"),
        headline_datasets=("cifar10", "fashionmnist"),
    ),
    # A mid-size preset: the full method set but fewer seeds/budget (about 6 h at --workers 16).
    "medium": Preset(
        name="medium",
        grid_lr=7, grid_rho=7, interaction_n=6, sobol_budget=16,
        seeds_search=(0, 1, 2), seeds_final=(0, 1, 2), seeds_interaction=(0, 1),
        epochs_search=15, epochs_final=20, headline_models=("resnet",),
    ),
    # The LLM benchmark: fine-tune GPT-2-medium (355M) on WikiText-103 across the full 6-SAM x
    # 5-optimizer matrix (SAF excluded -- its per-example full-vocab memory is infeasible at LM
    # vocab size). "epochs" are passes over a capped training subset (max_train_blocks) so per-run
    # cost is bounded; perplexity is reported on the full val/test splits. epochs_search=2 (~5M
    # tokens) tunes; epochs_final=8 (~20M tokens) is the headline. Sized for one GPU: `plan`
    # estimates about 56 h on one H100 (an A100 is slower).
    "llm": Preset(
        name="llm",
        domain="lm",
        sams=("erm", "sam", "asam", "looksam", "msam", "mesa"),  # no saf at LM vocab size
        rho_variants=("sam", "asam", "looksam", "msam"),
        primary_model="gpt2-medium", primary_dataset="wikitext103", primary_optimizer="adamw",
        headline_models=("gpt2-medium",), headline_datasets=("wikitext103",),
        grid_lr=7, grid_rho=7, interaction_n=0, sobol_budget=8,
        seeds_search=(0, 1), seeds_final=(0, 1, 2), seeds_interaction=(0,),
        epochs_search=2, epochs_final=8,
        sharpness_on_headline=True, hessian_on_headline=False,  # Hessian probe on 355M is too costly
        common=dict(batch_size=8, val_batch_size=16, val_fraction=0.0, augment=False,
                    num_workers=2, device="cuda", data_root="./data", download=True,
                    block_size=1024, max_train_blocks=2400, max_eval_blocks=0, pretrained=True),
    ),
    # A tiny LM smoke preset: a random-init 2-layer GPT on the offline synthetic token stream, so
    # the whole LM search pipeline runs in seconds with no downloads (used by the tests / CI).
    "llm-smoke": Preset(
        name="llm-smoke",
        domain="lm",
        optimizers=("adamw", "soap"),
        sams=("erm", "sam", "mesa"),
        rho_variants=("sam",),
        primary_model="gpt2-test", primary_dataset="lm-synthetic", primary_optimizer="adamw",
        headline_models=("gpt2-test",), headline_datasets=("lm-synthetic",),
        grid_lr=3, grid_rho=3, interaction_n=0, sobol_budget=4,
        seeds_search=(0,), seeds_final=(0, 1), seeds_interaction=(0,),
        epochs_search=1, epochs_final=1,
        sharpness_on_headline=False, hessian_on_headline=False,
        common=dict(batch_size=4, val_batch_size=8, val_fraction=0.0, augment=False,
                    num_workers=0, device="cpu", data_root="./data", download=False,
                    block_size=64, max_train_blocks=16, max_eval_blocks=8, pretrained=False),
    ),
    # A short GPU trial run (about 10 min of H100 training by `plan`'s estimate, plus model and
    # data loading) on the real GPT-2-medium / WikiText-103 before committing the multi-day `llm`
    # run: confirms autocast, GPU memory (incl. SOAP/KL preconditioners at 355M) and the data
    # path on the actual hardware. Tiny budget, capped eval.
    "llm-quick": Preset(
        name="llm-quick",
        domain="lm",
        optimizers=("adamw", "soap"),
        sams=("erm", "sam", "mesa"),
        rho_variants=("sam",),
        primary_model="gpt2-medium", primary_dataset="wikitext103", primary_optimizer="adamw",
        headline_models=("gpt2-medium",), headline_datasets=("wikitext103",),
        grid_lr=3, grid_rho=3, interaction_n=0, sobol_budget=2,
        seeds_search=(0,), seeds_final=(0,), seeds_interaction=(0,),
        epochs_search=1, epochs_final=1,
        sharpness_on_headline=True, hessian_on_headline=False,
        common=dict(batch_size=8, val_batch_size=16, val_fraction=0.0, augment=False,
                    num_workers=2, device="cuda", data_root="./data", download=True,
                    block_size=1024, max_train_blocks=400, max_eval_blocks=64, pretrained=True),
    ),
    # The enhanced 4xH100 LLM study behind the published language results: about 800 GPU-hours
    # by the run records (850 with the seed supplement), eight to nine days on four H100s. Three
    # model scales (GPT-2 124M/355M/774M) for a scaling story; SAF excluded. CRUCIAL
    # methodological point: tuning and reporting use the SAME training horizon (epochs_search ==
    # epochs_final) in a deliberately overfitting-prone regime (a fixed ~15M-token WikiText-103
    # subset trained several epochs, val-selected, full held-out eval) -- so the search actually
    # sees the train->test gap the SAM variants exploit, rather than tuning on a too-short proxy.
    # `epochs_*` is set from the calibration (results_calib); length > scales > trials if the
    # budget forces a trade. Runs 4 concurrent fine-tunes (one per H100), resumable.
    "llm-h100": Preset(
        name="llm-h100",
        domain="lm",
        sams=("erm", "sam", "asam", "looksam", "msam", "mesa"),  # no saf at LM vocab size
        rho_variants=("sam", "asam", "looksam", "msam"),
        primary_model="gpt2-medium", primary_dataset="wikitext103", primary_optimizer="adamw",
        headline_models=("gpt2", "gpt2-medium", "gpt2-large"), headline_datasets=("wikitext103",),
        grid_lr=7, grid_rho=7, interaction_n=0, sobol_budget=6,
        seeds_search=(0,), seeds_final=(0, 1, 2), seeds_interaction=(0,),  # CIs where they matter: headline
        epochs_search=4, epochs_final=4,            # tune == report horizon (calibration: val min ~ep2)
        sharpness_on_headline=True, hessian_on_headline=False,
        common=dict(batch_size=40, val_batch_size=40, val_fraction=0.0, augment=False,
                    num_workers=4, device="cuda", data_root="./data", download=False,
                    block_size=1024, max_train_blocks=14650, max_eval_blocks=0,  # ~15M-token subset
                    pretrained=True, use_compile=False),  # compile off (0% gain, +mem); batch capped per scale
    ),
    # A ~50 min 4xH100 trial run (3.3 GPU-hours by `plan`'s estimate) for the llm-h100 run:
    # exercises all three scales (incl. 774M memory), torch.compile speedup, the 4-GPU scheduler
    # and resume, and yields the real per-scale per-run cost used to finalize the horizon. Tiny
    # budget, capped eval.
    "llm-h100-quick": Preset(
        name="llm-h100-quick",
        domain="lm",
        optimizers=("adamw", "soap"),
        sams=("erm", "sam"),
        rho_variants=("sam",),
        primary_model="gpt2-medium", primary_dataset="wikitext103", primary_optimizer="adamw",
        headline_models=("gpt2", "gpt2-medium", "gpt2-large"), headline_datasets=("wikitext103",),
        grid_lr=3, grid_rho=3, interaction_n=0, sobol_budget=2,
        seeds_search=(0,), seeds_final=(0,), seeds_interaction=(0,),
        epochs_search=2, epochs_final=2,
        sharpness_on_headline=True, hessian_on_headline=False,
        common=dict(batch_size=40, val_batch_size=40, val_fraction=0.0, augment=False,
                    num_workers=4, device="cuda", data_root="./data", download=False,
                    block_size=1024, max_train_blocks=2000, max_eval_blocks=64,
                    pretrained=True, use_compile=True),  # batch capped per scale (lm_max_batch)
    ),
}


@dataclass
class Study:
    name: str
    purpose: str
    configs: list
    out_dir: str = ""
    # figures: (plots-function-name, kwargs) pairs; the df is loaded from this study's index.
    figures: list = field(default_factory=list)
    needs: tuple = ()  # study names whose selected hyperparameters this study consumes


def study_dir(out_root: str, name: str) -> str:
    """A study's output directory, joined with forward slashes on every platform.

    The out_dir is part of every config, so it is hashed into every run id. The resume matches
    runs by experiment, which leaves the out_dir out, but the run ids name the files: joined with
    forward slashes ("./results_llm_h100/headline", as the committed records were written on
    Linux) rather than by Windows' os.path.join, a study's run ids are the same on every
    platform."""
    return posixpath.join(out_root.replace("\\", "/"), name)


# --------------------------------------------------------------------------------------------
# Study builders
# --------------------------------------------------------------------------------------------
def _cfg(target, *, out_dir, epochs, common, **kw):
    return to_config(target, epochs=epochs, out_dir=out_dir, **kw, **common)


def _diag_metric(p: "Preset") -> dict:
    """Test-metric + direction for the LM diagnostics so they report the *perplexity* the headline
    uses, instead of defaulting to vision's accuracy (lr/rho/interaction otherwise plot token
    accuracy on a perplexity benchmark -- a confusing metric split)."""
    if getattr(p, "domain", "vision") == "lm":
        return dict(metric="test_ppl_at_best_val", lower_is_better=True)
    return {}


def study_lr_sensitivity(p: Preset, out_dir: str) -> Study:
    """1-D learning-rate grid per optimizer (SAM=erm) on the primary model -- the optimizer
    robustness curve."""
    cfgs = []
    for opt in p.optimizers:
        for hp in lr_space(opt, domain=p.domain).grid(p.grid_lr):
            for seed in p.seeds_search:
                cfgs.append(_cfg("optimizer", sam="erm", optimizer=opt, model=p.primary_model,
                                 dataset=p.primary_dataset, seed=seed, hparams=hp,
                                 out_dir=out_dir, epochs=p.epochs_search, common=p.common))
    return Study("lr_sensitivity", "optimizer LR robustness", cfgs, out_dir=out_dir,
                 figures=[("lr_sensitivity",
                           dict(model=p.primary_model, dataset=p.primary_dataset,
                                **_diag_metric(p)))])


def study_rho_sensitivity(p: Preset, out_dir: str, base_opt_hp: dict) -> Study:
    """1-D rho grid per perturbation variant plus the ERM baseline, at the tuned primary
    optimizer -- the canonical SAM sensitivity figure."""
    cfgs = []
    for sam in p.rho_variants:
        for hp in axis_space("sam", sam, "rho", domain=p.domain).grid(p.grid_rho):
            for seed in p.seeds_search:
                cfgs.append(_cfg("sam", sam=sam, optimizer=p.primary_optimizer,
                                 model=p.primary_model, dataset=p.primary_dataset, seed=seed,
                                 hparams=hp, out_dir=out_dir, epochs=p.epochs_search,
                                 common=p.common, optimizer_hparams=dict(base_opt_hp)))
    for seed in p.seeds_search:  # ERM reference
        cfgs.append(_cfg("sam", sam="erm", optimizer=p.primary_optimizer, model=p.primary_model,
                         dataset=p.primary_dataset, seed=seed, hparams={}, out_dir=out_dir,
                         epochs=p.epochs_search, common=p.common,
                         optimizer_hparams=dict(base_opt_hp)))
    return Study("rho_sensitivity", "SAM rho sensitivity vs. ERM", cfgs, out_dir=out_dir,
                 figures=[("rho_sensitivity", dict(optimizer=p.primary_optimizer,
                           model=p.primary_model, dataset=p.primary_dataset,
                           variants=p.rho_variants, **_diag_metric(p)))],
                 needs=("lr_sensitivity",))


def study_interaction(p: Preset, out_dir: str) -> Study:
    """2-D (learning rate x rho) grid for SAM+primary-optimizer -- tests near-orthogonality of
    the optimizer and SAM axes."""
    sp = space_for("optimizer", p.primary_optimizer, p.domain)
    lr_param = next(q for q in sp.dims if q.name == "lr")
    rho_param = next(q for q in space_for("sam", "sam", p.domain).dims if q.name == "rho")
    cfgs = []
    for lr in lr_param.grid(p.interaction_n):
        for rho in rho_param.grid(p.interaction_n):
            for seed in p.seeds_interaction:
                cfgs.append(_cfg("sam", sam="sam", optimizer=p.primary_optimizer,
                                 model=p.primary_model, dataset=p.primary_dataset, seed=seed,
                                 hparams={"rho": rho}, out_dir=out_dir, epochs=p.epochs_search,
                                 common=p.common, optimizer_hparams={"lr": lr}))
    return Study("interaction", "LR x rho interaction", cfgs, out_dir=out_dir,
                 figures=[("interaction_heatmap", dict(sam="sam", optimizer=p.primary_optimizer,
                           model=p.primary_model, dataset=p.primary_dataset,
                           **_diag_metric(p)))])


def study_opt_search(p: Preset, out_dir: str) -> Study:
    """Equal-budget Sobol search of each optimizer's full space (SAM=erm) on the primary
    model -- the fair optimizer tuning, and the optimizer expected-performance/sensitivity data."""
    cfgs = []
    for opt in p.optimizers:
        for hp in space_for("optimizer", opt, p.domain).sobol(p.sobol_budget, seed=0):
            for seed in p.seeds_search:
                cfgs.append(_cfg("optimizer", sam="erm", optimizer=opt, model=p.primary_model,
                                 dataset=p.primary_dataset, seed=seed, hparams=hp,
                                 out_dir=out_dir, epochs=p.epochs_search, common=p.common))
    figs = [("expected_performance",
             dict(optimizer=None, by="optimizer", model=p.primary_model,
                  dataset=p.primary_dataset, methods=None, score_metric="best_val_acc"))]
    figs += [("partial_dependence",
              dict(target="optimizer", name=opt, model=p.primary_model,
                   dataset=p.primary_dataset)) for opt in p.optimizers
             if len(space_for("optimizer", opt, p.domain).dims) > 1]
    return Study("opt_search", "equal-budget optimizer tuning", cfgs, out_dir=out_dir, figures=figs)


def searched_space(p: Preset, target: str, name: str) -> SearchSpace:
    """The space a preset's search samples: the declared one, except that start epochs a run of
    ``epochs_search`` epochs never reaches are left out (SAF/MESA's ``kl_start_epoch`` and SAF's
    ``lookback``). A trial drawn there would never switch its KL term on, so a short search would
    spend it on a disguised ERM run. Every published preset searches the declared space
    unchanged; only the short ``llm``, ``llm-quick`` and ``llm-smoke`` searches are narrowed."""
    space = space_for(target, name, p.domain)
    params = []
    for q in space.params:
        if q.kind == "choice" and q.name in ("kl_start_epoch", "lookback"):
            keep = tuple(c for c in q.choices if c < p.epochs_search) or (min(q.choices),)
            if keep != q.choices:
                q = Param.choice(q.name, keep)
        params.append(q)
    return SearchSpace(space.target, params)


def study_sam_search(p: Preset, out_dir: str, base_opt_hp: dict) -> Study:
    """Equal-budget Sobol search of each SAM variant's full space at the tuned primary optimizer
    -- the fair SAM tuning, and the SAM expected-performance/sensitivity data."""
    cfgs = []
    for sam in p.sams:
        for hp in searched_space(p, "sam", sam).sobol(p.sobol_budget, seed=0):
            for seed in p.seeds_search:
                cfgs.append(_cfg("sam", sam=sam, optimizer=p.primary_optimizer,
                                 model=p.primary_model, dataset=p.primary_dataset, seed=seed,
                                 hparams=hp, out_dir=out_dir, epochs=p.epochs_search,
                                 common=p.common, optimizer_hparams=dict(base_opt_hp)))
    figs = [("expected_performance",
             dict(optimizer=p.primary_optimizer, model=p.primary_model,
                  dataset=p.primary_dataset, methods=list(p.sams), score_metric="best_val_acc"))]
    figs += [("partial_dependence",
              dict(target="sam", name=sam, optimizer=p.primary_optimizer,
                   model=p.primary_model, dataset=p.primary_dataset)) for sam in p.sams
             if len(space_for("sam", sam, p.domain).dims) > 1]
    return Study("sam_search", "equal-budget SAM tuning", cfgs, out_dir=out_dir, figures=figs,
                 needs=("lr_sensitivity",))


def study_headline(p: Preset, out_dir: str, opt_tuned: dict, sam_tuned: dict) -> Study:
    """The tuned optimizer x SAM matrix across models/datasets, at the validation-selected
    hyperparameters, with more seeds and the sharpness probes -- the headline results."""
    cfgs = []
    for dataset in p.headline_datasets:
        for model in p.headline_models:
            for opt in p.optimizers:
                for sam in p.sams:
                    for seed in p.seeds_final:
                        cfgs.append(to_config(
                            "sam", sam=sam, optimizer=opt, model=model, dataset=dataset,
                            seed=seed, hparams=dict(sam_tuned.get(sam, {})),
                            optimizer_hparams=dict(opt_tuned.get(opt, {})),
                            epochs=p.epochs_final, out_dir=out_dir,
                            log_sharpness=p.sharpness_on_headline,
                            hessian_sharpness=p.hessian_on_headline, **p.common))
    # Perplexity is lower-is-better for the LM headline (and uses the cheap grad-norm sharpness
    # probe, since the Hessian probe is disabled at 355M); the vision headline uses accuracy.
    if p.domain == "lm":
        hm = dict(metric="test_ppl_at_best_val", lower_is_better=True, as_percent=False)
        pk = dict(metric="test_ppl_at_best_val", lower_is_better=True)
        rk = dict(metric="test_ppl_at_best_val", lower_is_better=True)
        sk = dict(metric="test_ppl_at_best_val", sharp="final_grad_norm")
    else:
        hm, pk, rk, sk = {}, {}, {}, {}
    figs = []
    for dataset in p.headline_datasets:
        figs.append(("headline_heatmap", dict(dataset=dataset, **hm)))
        for model in p.headline_models:
            figs.append(("pareto", dict(model=model, dataset=dataset, **pk)))
            figs.append(("sharpness_generalization", dict(model=model, dataset=dataset, **sk)))
            figs.append(("seed_strip",
                         dict(model=model, dataset=dataset, optimizer=p.primary_optimizer, **pk)))
            if p.domain == "lm":
                figs.append(("generalization_dynamics",
                             dict(model=model, dataset=dataset, optimizer=p.primary_optimizer,
                                  metric="test_ppl", lower_is_better=True)))
    figs.append(("rank_summary", dict(by="sam", **rk)))
    figs.append(("rank_summary", dict(by="optimizer", **rk)))
    return Study("headline", "tuned optimizer x SAM matrix", cfgs, out_dir=out_dir, figures=figs,
                 needs=("opt_search", "sam_search"))


# --------------------------------------------------------------------------------------------
# Selection bridge: turn a completed search index into tuned hyperparameters
# --------------------------------------------------------------------------------------------
def select_tuned(index_path: str, target: str, names, cell_keys=("sam", "optimizer"),
                 domain: str = "vision", run_ids=None, where: dict | None = None,
                 select_metric: str = "best_val_acc", lower_is_better: bool = False) -> dict:
    """Best (validation-selected) hyperparameters per optimizer or SAM variant from a search.

    Returns ``{name: hparam_dict}`` where the dict holds exactly the searched columns for that
    method (so it can be fed straight back into a config). Uses the mean of ``select_metric``
    over seeds to pick the winner (validation accuracy by default; pass a validation metric and
    ``lower_is_better`` to select on a loss or a perplexity) -- never the test split.
    ``run_ids``, when given, restricts the choice to those runs, so trials of a superseded search
    space cannot win against the current ones (which would also hand that method more trials
    than the equal budget allows).

    A search index can hold a method on several tasks or under several base optimizers. ``where``
    (``{column: value}``, e.g. ``{"model": "resnet", "dataset": "cifar10"}`` or
    ``{"optimizer": "soap"}``) names the cell to select in. Without it a method found in more
    than one cell is an error: the cells are never pooled into one winner, and none is preferred
    by its test score.
    """
    from . import analysis as A

    df = A.load(index_path)
    if run_ids is not None:
        df = df[df["run_id"].isin(set(run_ids))] if "run_id" in df.columns else df.iloc[0:0]
    for col, value in (where or {}).items():
        df = df[df[col] == value] if col in df.columns else df.iloc[0:0]
    key = "sam" if target == "sam" else "optimizer"
    cells = [k for k in dict.fromkeys([*cell_keys, "model", "dataset"]) if k in df.columns]
    best = A.select_best(df, cell_keys=cells, select_metric=select_metric,
                         report_metric="test_acc_at_best_val", lower_is_better=lower_is_better)
    prefix = f"{target}."
    tuned: dict = {}
    for name in names:
        row = best[best[key] == name]
        if not len(row):
            continue
        if len(row) > 1:
            found = "; ".join(", ".join(f"{k}={r[k]}" for k in cells if k != key)
                              for _, r in row.iterrows())
            raise ValueError(
                f"{index_path} holds {target} '{name}' in {len(row)} cells ({found}); pass "
                f"where={{column: value}} to say which one to select in")
        r = row.iloc[0]
        hp = {c[len(prefix):]: r[c] for c in best.columns
              if c.startswith(prefix) and _present(r[c])}
        tuned[name] = _coerce_hp(target, name, hp, domain)
    return tuned


def _coerce_hp(target: str, name: str, hp: dict, domain: str = "vision") -> dict:
    """Restore each hyperparameter to its declared type after the JSON/pandas round-trip.

    Reading an ``index.jsonl`` back through pandas promotes integer columns to ``float`` (and
    list columns to tuples). A method that indexes a tensor by ``lookback`` or ranges over
    ``precondition_frequency`` needs a real ``int``, so coerce against the search-space type.
    """
    space = space_for(target, name, domain)
    types = {p.name: p for p in space.dims}
    out = {}
    for k2, v in hp.items():
        p = types.get(k2)
        if p is None:                                     # keep only the *searched* knobs; the
            continue                                      # rest resolve to the builder's defaults
        if isinstance(v, tuple):                          # e.g. betas -> list
            out[k2] = list(v)
        elif p.kind == "choice" and all(isinstance(c, int) for c in p.choices):
            out[k2] = int(round(float(v)))                # integer choice (lookback, k, ...)
        else:
            out[k2] = v
    # A value the space pins with Param.const was part of every trial, so it is part of the
    # winner too; left out, the headline would silently fall back to the builder's default.
    out.update(space.consts)
    return out


def _present(v) -> bool:
    try:
        return v is not None and not (isinstance(v, float) and math.isnan(v))
    except TypeError:
        return v is not None


# --------------------------------------------------------------------------------------------
# Planning / runtime estimate
# --------------------------------------------------------------------------------------------
def build_plan(preset: Preset, out_root: str) -> list[Study]:
    """All studies for a preset, each with its ``out_dir`` set (no hyperparameter selection yet --
    the headline/sam/rho studies are finalised at run time once the searches they consume have
    completed)."""
    placeholder_lr = {"lr": 1e-4 if preset.domain == "lm" else 3e-3}
    studies = [
        study_lr_sensitivity(preset, study_dir(out_root, "lr_sensitivity")),
        study_opt_search(preset, study_dir(out_root, "opt_search")),
    ]
    # The LR x rho interaction grid is a vision-study figure; it is skipped for the LM domain, where
    # a 2-D grid at fine-tuning cost is not worth it (near-orthogonality is taken from the literature).
    if preset.domain != "lm":
        studies.append(study_interaction(preset, study_dir(out_root, "interaction")))
    # rho_sensitivity / sam_search / headline are (re)built at run time with tuned inputs;
    # placeholders here let `plan` estimate their size.
    studies += [
        study_rho_sensitivity(preset, study_dir(out_root, "rho_sensitivity"), placeholder_lr),
        study_sam_search(preset, study_dir(out_root, "sam_search"), placeholder_lr),
        study_headline(preset, study_dir(out_root, "headline"), {}, {}),
    ]
    return studies


# Measured language-model cost on one H100, from the published llm-h100 study: seconds per million
# training tokens (evaluation included), fitted to all 415 runs in results_llm_h100 as a
# model x optimizer table times a factor per sharpness method. The fit reproduces the study's
# measured 854 GPU-hours to within 1% (each study to about 1%, the LR sweep, whose diverging
# trials end early, to within 45%). The real rate is printed live during `run`.
LM_SECONDS_PER_MTOKEN = {
    ("gpt2", "adamw"): 9.57, ("gpt2", "sgd"): 9.51, ("gpt2", "soap"): 28.62,
    ("gpt2", "kl-soap"): 27.16, ("gpt2", "kl-shampoo"): 14.13,
    ("gpt2-medium", "adamw"): 23.12, ("gpt2-medium", "sgd"): 22.82,
    ("gpt2-medium", "soap"): 90.62, ("gpt2-medium", "kl-soap"): 85.29,
    ("gpt2-medium", "kl-shampoo"): 50.89,
    ("gpt2-large", "adamw"): 48.81, ("gpt2-large", "sgd"): 43.53,
    ("gpt2-large", "soap"): 524.53, ("gpt2-large", "kl-soap"): 482.55,
    ("gpt2-large", "kl-shampoo"): 180.36,
}
LM_METHOD_COST = {"erm": 1.0, "sam": 1.86, "asam": 1.86, "looksam": 1.33, "msam": 1.19,
                  "mesa": 1.34, "saf": 1.34}
# Training tokens assumed for an uncapped WikiText-103 split (max_train_blocks=0) when the
# tokenised corpus is not on disk to measure (the GPT-2 BPE gives about 117M tokens).
LM_FULL_TRAIN_TOKENS = {"wikitext103": 117e6, "wikitext2": 2.4e6}


def _lm_train_tokens(c) -> float:
    if c.max_train_blocks:
        return float(c.epochs * c.max_train_blocks * c.block_size)
    path = os.path.join(c.data_root, c.dataset, "train.bin")
    n = os.path.getsize(path) / 2 if os.path.exists(path) else LM_FULL_TRAIN_TOKENS.get(
        c.dataset, 1e6)
    return float(c.epochs * n)


def lm_gpu_seconds(c) -> float:
    """Estimated single-GPU seconds of one language-model run (``LM_SECONDS_PER_MTOKEN``); a model
    outside the table is costed as GPT-2 (124M)."""
    rate = LM_SECONDS_PER_MTOKEN.get((c.model, c.optimizer)) or LM_SECONDS_PER_MTOKEN.get(
        ("gpt2", c.optimizer), LM_SECONDS_PER_MTOKEN[("gpt2", "adamw")])
    return _lm_train_tokens(c) / 1e6 * rate * LM_METHOD_COST.get(c.sam, 1.0)


def estimate_seconds(configs, workers: int) -> float:
    """Approximate wall-clock for a list of configs at ``workers`` concurrency.

    Vision studies: time = (method-weighted run-epochs) / (measured throughput), plus a small
    per-wave startup. Language studies are token-bound: the summed single-GPU time
    (:func:`lm_gpu_seconds`) divided by ``workers``, which for a language study is the number of
    GPUs (one run per GPU)."""
    if not configs:
        return 0.0
    from .text_data import is_lm_dataset
    if is_lm_dataset(configs[0].dataset):
        return sum(lm_gpu_seconds(c) for c in configs) / max(1, workers)
    weighted_epochs = sum(c.epochs * METHOD_COST.get(c.sam, 1.0) for c in configs)
    waves = math.ceil(len(configs) / max(1, workers))
    return weighted_epochs / throughput_runep_s(workers) + 2.0 * waves


def summarize_plan(studies, workers: int) -> dict:
    """A printable summary: per-study run counts, weighted run-epochs and estimated wall-clock
    at ``workers`` concurrency (for a language study, ``workers`` GPUs), plus each study's
    single-GPU time (``gpu_seconds``; ``None`` for vision, whose runs share GPUs)."""
    from .text_data import is_lm_dataset

    rows, total_runs, total_sec, total_gpu = [], 0, 0.0, 0.0
    for s in studies:
        sec = estimate_seconds(s.configs, workers)
        lm = bool(s.configs) and is_lm_dataset(s.configs[0].dataset)
        gpu = sum(lm_gpu_seconds(c) for c in s.configs) if lm else None
        rep = sum(c.epochs * METHOD_COST.get(c.sam, 1.0) for c in s.configs)
        rows.append(dict(study=s.name, runs=len(s.configs), run_epochs=int(rep),
                         est_seconds=sec, gpu_seconds=gpu, purpose=s.purpose))
        total_runs += len(s.configs)
        total_sec += sec
        total_gpu += gpu or 0.0
    return dict(rows=rows, total_runs=total_runs, total_seconds=total_sec,
                total_gpu_seconds=total_gpu, workers=workers)
