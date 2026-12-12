"""Tests for the supplementary vision study (``supplementary_runs.py``,
``optframework/supplementary.py``, ``optframework/timing.py``): its design and size, the
selections between its stages, the stage runner's handling of failures, the timing stage, the
tables, and the launcher from first launch to relaunch."""
import collections
import dataclasses
import json
import math
import os
import signal
import subprocess
import sys
import threading

import pytest

import supplementary_runs as SRUN
from optframework import cli
from optframework import search as SR
from optframework import studies as S
from optframework import supplementary as SP
from optframework import timing as T
from optframework.config import ExperimentConfig
from optframework.train import run_experiment

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMMON = dict(batch_size=32, val_batch_size=64, val_fraction=0.1, augment=False, num_workers=0,
              device="cpu", data_root="./data", download=False)


def _design(**kw):
    base = dict(name="smoke", optimizers=("adamw", "sgd"), sams=("erm", "sam", "saf"),
                models=("mlp", "cnn"), datasets=("synthetic",), reference=("cnn", "synthetic"),
                opt_trials=4, sam_trials=4, search_seeds=(10, 11), final_seeds=(0, 1),
                search_epochs=3, final_epochs=3, common=dict(COMMON))
    base.update(kw)
    return SP.Design(**base)


def _record(config, val=0.5, test=None, **extra):
    """Append the index row a finished run of ``config`` leaves."""
    os.makedirs(config.out_dir, exist_ok=True)
    row = {"run_id": config.run_id(), **config.flat_dict(), "best_val_acc": val,
           "test_acc_at_best_val": val if test is None else test, "diverged": False, **extra}
    with open(os.path.join(config.out_dir, "index.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")


def _trials(configs, **where):
    """The configs matching ``where``, grouped by trial in plan order: a list of seed lists."""
    out = {}
    for c in configs:
        if all(getattr(c, k) == v for k, v in where.items()):
            out.setdefault(SP._trial_key(c), []).append(c)
    return list(out.values())


def _opt_tuned(d, hp=None):
    return {SP.task_key(m, ds): {o: dict(hp or {"lr": 0.01}) for o in d.optimizers}
            for m, ds in d.tasks}


def _sam_tuned(d):
    return {o: {s: {} for s in d.sams} for o in d.optimizers}


@pytest.fixture(autouse=True)
def no_gpus_and_no_waiting(monkeypatch):
    """The launcher asks a child process which GPUs it can use; in these tests it has none. A
    stage waits half a minute before it tries failed runs again; in these tests it does not."""
    monkeypatch.setattr(SRUN, "_GPU_NAMES", [])
    monkeypatch.setattr(SP, "RETRY_PAUSE", 0.0)


# -- the design and its size -----------------------------------------------------------------------
def test_the_documented_study_has_the_documented_size(tmp_path):
    d = SP.DESIGNS["supplementary"]
    root = str(tmp_path)
    s1 = SP.opt_search_configs(d, root)
    assert len(s1) == 8 * 5 * 32 * 2 == 2560 and len({c.run_id() for c in s1}) == 2560
    assert {c.sam for c in s1} == {"erm"} and {c.epochs for c in s1} == {50}
    assert {c.seed for c in s1} == {10, 11}
    assert {(c.model, c.dataset) for c in s1} == set(d.tasks) and len(d.tasks) == 8

    s2 = SP.sam_search_configs(d, root, _opt_tuned(d))
    assert len(s2) == 5 * (6 * 16 + 1) * 2 == 970 and len({c.run_id() for c in s2}) == 970
    assert {(c.model, c.dataset) for c in s2} == {("resnet", "cifar10")}
    assert {c.epochs for c in s2} == {50} and {c.seed for c in s2} == {10, 11}

    s3 = SP.headline_configs(d, root, _opt_tuned(d), _sam_tuned(d))
    assert len(s3) == 8 * 5 * 7 * 5 == 1400 and {c.seed for c in s3} == {0, 1, 2, 3, 4}
    assert all(c.log_sharpness and c.hessian_sharpness and c.epochs == 50 for c in s3)

    s4 = SP.timing_configs(d, root, _opt_tuned(d), _sam_tuned(d))
    assert len(s4) == 280 and {c.seed for c in s4} == {0}
    assert not any(c.log_sharpness or c.hessian_sharpness or c.num_workers for c in s4)
    # No headline run repeats a run its settings were selected on.
    assert not set(d.search_seeds) & set(d.final_seeds)
    assert d.search_epochs == d.final_epochs


def test_search_trials_stay_inside_the_documented_ranges(tmp_path):
    d = SP.DESIGNS["supplementary"]
    s1 = SP.opt_search_configs(d, str(tmp_path))
    kl = [c.optimizer_hparams for c in s1 if c.optimizer.startswith("kl-")]
    assert kl and all(h["kernel_view"] == "matrix" and 1e-3 <= h["init_factor"] <= 1 for h in kl)
    assert min(h["init_factor"] for h in kl) < 1e-2       # below the published floor
    assert all("fallback_lr" not in h and "fallback_weight_decay" not in h for h in kl)
    assert all("kernel_view" not in c.optimizer_hparams for c in s1 if c.optimizer == "soap")
    for opt, lo, hi in (("adamw", 1e-4, 1e-1), ("sgd", 1e-3, 1.0), ("soap", 3e-4, 1e-1),
                        ("kl-soap", 3e-4, 1e-1), ("kl-shampoo", 3e-4, 1e-1)):
        lrs = [c.optimizer_hparams["lr"] for c in s1 if c.optimizer == opt]
        assert lo <= min(lrs) and max(lrs) <= hi and max(lrs) / min(lrs) > 50
    # The four optimizers with decoupled weight decay share one range; SGD keeps its own.
    for opt, hi in (("adamw", 0.1), ("soap", 0.1), ("kl-soap", 0.1), ("kl-shampoo", 0.1),
                    ("sgd", 1e-2)):
        wd = [c.optimizer_hparams["weight_decay"] for c in s1 if c.optimizer == opt]
        assert 1e-5 <= min(wd) and hi / 2 < max(wd) <= hi
    assert {tuple(c.optimizer_hparams["betas"]) for c in s1 if c.optimizer == "soap"} == {
        (0.95, 0.95)}
    # Every optimizer gets the same trials on every task (one Sobol sequence per optimizer).
    for opt in d.optimizers:
        per_task = {(c.model, c.dataset): [] for c in s1}
        for c in s1:
            if c.optimizer == opt and c.seed == 10:
                per_task[(c.model, c.dataset)].append(json.dumps(c.optimizer_hparams, sort_keys=True))
        assert len({tuple(v) for v in per_task.values()}) == 1

    s2 = SP.sam_search_configs(d, str(tmp_path), _opt_tuned(d))
    rho = {sam: [c.sam_hparams["rho"] for c in s2 if c.sam == sam]
           for sam in ("sam", "asam", "looksam", "msam")}
    assert 1e-3 <= min(rho["sam"]) and max(rho["sam"]) <= 1 and max(rho["asam"]) <= 5
    assert 1e-2 <= min(rho["msam"]) and max(rho["msam"]) <= 2
    # The start epochs lie inside the search's horizon, so no trial is ERM in disguise.
    assert all(c.sam_hparams["kl_start_epoch"] < d.search_epochs for c in s2
               if c.sam in ("saf", "mesa"))


def test_each_stage_is_built_on_the_selections_before_it(tmp_path):
    d = _design()
    opt = _opt_tuned(d)
    opt["cnn/synthetic"]["sgd"] = {"lr": 0.3, "momentum": 0.9}
    opt["mlp/synthetic"]["sgd"] = {"lr": 0.05, "momentum": 0.0}
    s2 = SP.sam_search_configs(d, str(tmp_path), opt)
    # The sharpness search runs each optimizer at the settings selected for the reference task.
    assert all(c.optimizer_hparams == {"lr": 0.3, "momentum": 0.9} for c in s2
               if c.optimizer == "sgd")
    assert {(c.model, c.dataset) for c in s2} == {d.reference}
    assert sum(1 for c in s2 if c.sam == "erm") == len(d.optimizers) * len(d.search_seeds)

    sam = _sam_tuned(d)
    sam["adamw"]["sam"], sam["sgd"]["sam"] = {"rho": 0.01}, {"rho": 0.4}
    s3 = SP.headline_configs(d, str(tmp_path), opt, sam)
    for c in s3:
        assert c.optimizer_hparams == opt[SP.task_key(c.model, c.dataset)][c.optimizer]
        assert c.sam_hparams == sam[c.optimizer][c.sam]
    assert len(s3) == 2 * 2 * 3 * 2


def test_design_survives_its_json_round_trip():
    d = _design(opt_trials=7)
    again = SP.Design.from_json(json.loads(json.dumps(d.to_json())))
    assert again == d and isinstance(again.optimizers, tuple) and again.tasks == d.tasks
    assert SP.Design.from_json({**d.to_json(), "a_field_of_a_later_version": 1}) == d


def test_plan_fingerprint_follows_the_plan_and_nothing_else(tmp_path, monkeypatch):
    d = _design()
    fp = SP.plan_fingerprint(d, str(tmp_path / "a"))
    moved = dataclasses.replace(d, common={**d.common, "data_root": "/elsewhere", "num_workers": 8,
                                           "download": True})
    assert SP.plan_fingerprint(moved, "/another/place") == fp           # where it runs
    assert SP.plan_fingerprint(dataclasses.replace(d, opt_trials=5), str(tmp_path)) != fp
    assert SP.plan_fingerprint(dataclasses.replace(d, final_seeds=(0, 1, 2)), str(tmp_path)) != fp
    assert SP.plan_fingerprint(
        dataclasses.replace(d, common={**d.common, "batch_size": 64}), str(tmp_path)) != fp
    # A changed search space is a changed plan, for a sharpness method as for an optimizer.
    spaces = dict(SR.SUPP_SAM_SPACES)
    spaces["sam"] = SR.SearchSpace("sam", [SR.Param.log("rho", 1e-3, 2.0)])
    monkeypatch.setattr(SR, "SUPP_SAM_SPACES", spaces)
    assert SP.plan_fingerprint(d, str(tmp_path)) != fp


def test_check_runs_cover_every_task_optimizer_and_method(tmp_path):
    for d in (SP.DESIGNS["supplementary"], _design()):
        cfgs = SP.canary_configs(d, str(tmp_path))
        assert {(c.model, c.dataset, c.optimizer) for c in cfgs} >= {
            (m, ds, o) for m, ds in d.tasks for o in d.optimizers}
        assert {(c.optimizer, c.sam) for c in cfgs} == {(o, s) for o in d.optimizers
                                                       for s in d.sams}
        assert all(c.epochs == 2 and c.out_dir.endswith("/preflight") for c in cfgs)
        assert len({c.run_id() for c in cfgs}) == len(cfgs)
    assert len(SP.canary_configs(SP.DESIGNS["supplementary"], str(tmp_path))) == 40
    probes = SP.probe_configs(_design(), str(tmp_path), 4)
    assert len({c.run_id() for c in probes}) == 4
    assert {(c.sam, c.optimizer, c.model, c.dataset) for c in probes} == {
        ("erm", "adamw", "cnn", "synthetic")}
    later = SP.probe_configs(_design(), str(tmp_path), 4, first_seed=1100)
    assert not {c.run_id() for c in later} & {c.run_id() for c in probes}


def test_time_estimate_is_the_documented_one(tmp_path):
    """SUPPLEMENTARY_RUNS.md quotes these figures; they come from this table and these counts."""
    d = SP.DESIGNS["supplementary"]
    opt = {SP.task_key(m, ds): {o: {"lr": 0.01} for o in d.optimizers} for m, ds in d.tasks}
    stages = [SP.opt_search_configs(d, str(tmp_path)),
              SP.sam_search_configs(d, str(tmp_path), opt),
              SP.headline_configs(d, str(tmp_path), opt, _sam_tuned(d))]
    hours = [SP.stage_hours(c) for c in stages]
    assert hours == pytest.approx([12.44, 9.25, 7.92], abs=0.02)
    assert SP.timing_hours(280) * 60 == pytest.approx(35)
    assert sum(hours) + SP.timing_hours(280) == pytest.approx(30.2, abs=0.05)
    # The upper estimate: the KL optimizers as slow as SOAP once they precondition the kernels.
    upper = [SP.stage_hours(c, kl_as_soap=True) for c in stages]
    assert sum(upper) + SP.timing_hours(280) == pytest.approx(40.5, abs=0.05)
    assert all(u >= h for u, h in zip(upper, hours))
    # A search run does not run the probes and is costed without them; the headline is.
    head = stages[2][0]
    plain = dataclasses.replace(head, log_sharpness=False, hessian_sharpness=False)
    assert SP.run_cost(head) - SP.run_cost(plain) == pytest.approx(
        head.epochs * SP.PROBE_SECONDS[head.model])
    assert not any(c.log_sharpness or c.hessian_sharpness for c in stages[0] + stages[1])
    # No planned run comes near the ceiling on one run.
    longest = max(SP.run_cost(c, kl_as_soap=True) for stage in stages for c in stage)
    assert 4 * longest < SRUN._parser().get_default("run_timeout_hours") * 3600
    assert SP.fmt_hours(0.5) == "30 min" and SP.fmt_hours(13.66) == "13.7 h"
    assert SP.fmt_hours(float("nan")) == "?"


# -- selection between the stages ------------------------------------------------------------------
def test_optimizers_are_selected_per_task_on_validation(tmp_path):
    d = _design()
    cfgs = SP.opt_search_configs(d, str(tmp_path))
    winner = {("mlp", "adamw"): 0, ("mlp", "sgd"): 1, ("cnn", "adamw"): 2, ("cnn", "sgd"): 3}
    for (model, opt), best in winner.items():
        for i, seeds in enumerate(_trials(cfgs, model=model, optimizer=opt)):
            for c in seeds:                      # the test score points the other way
                _record(c, val=0.9 if i == best else 0.5 + 0.01 * i,
                        test=0.1 if i == best else 0.99)
    tuned, notes = SP.select_optimizers(d, str(tmp_path), cfgs)
    assert notes == [] and set(tuned) == {"mlp/synthetic", "cnn/synthetic"}
    for (model, opt), best in winner.items():
        expected = _trials(cfgs, model=model, optimizer=opt)[best][0].optimizer_hparams
        assert tuned[f"{model}/synthetic"][opt] == expected
    assert tuned["mlp/synthetic"]["adamw"] != tuned["cnn/synthetic"]["adamw"]


def test_sharpness_settings_are_selected_per_optimizer(tmp_path):
    d = _design()
    cfgs = SP.sam_search_configs(d, str(tmp_path), _opt_tuned(d))
    winner = {("adamw", "sam"): 3, ("sgd", "sam"): 0, ("adamw", "saf"): 1, ("sgd", "saf"): 2}
    for c in cfgs:
        if c.sam == "erm":
            _record(c)
    for (opt, sam), best in winner.items():
        for i, seeds in enumerate(_trials(cfgs, optimizer=opt, sam=sam)):
            for c in seeds:
                _record(c, val=0.8 if i == best else 0.4)
    tuned, notes = SP.select_sams(d, str(tmp_path), cfgs)
    assert notes == [] and set(tuned) == {"adamw", "sgd"}
    for (opt, sam), best in winner.items():
        trial = _trials(cfgs, optimizer=opt, sam=sam)[best][0].sam_hparams
        assert tuned[opt][sam]["reinforce" if sam == "saf" else "rho"] == \
            trial["reinforce" if sam == "saf" else "rho"]
    assert tuned["adamw"]["sam"] != tuned["sgd"]["sam"]
    assert tuned["adamw"]["erm"] == {} == tuned["sgd"]["erm"]


def test_a_selection_is_the_winning_trials_own_settings(tmp_path):
    """Every searched setting of the winner is carried forward, also one that no other trial of
    the cell varies, and SAF's start epoch as the method applied it."""
    d = _design(sam_trials=1, search_seeds=(10,))
    cfgs = SP.sam_search_configs(d, str(tmp_path), _opt_tuned(d))
    for c in cfgs:
        _record(c)
    tuned, _ = SP.select_sams(d, str(tmp_path), cfgs)
    trial = _trials(cfgs, optimizer="adamw", sam="saf")[0][0].sam_hparams
    assert set(tuned["adamw"]["saf"]) == {"reinforce", "temperature", "lookback",
                                          "kl_start_epoch"}
    assert tuned["adamw"]["saf"]["lookback"] == trial["lookback"]
    assert tuned["adamw"]["saf"]["reinforce"] == trial["reinforce"]

    # A SAF trial that asks for its KL term before `lookback` epochs exist starts it at
    # `lookback`; the selection records the start epoch the method applied.
    d = _design(sam_trials=8, search_seeds=(10,), optimizers=("adamw",), search_epochs=50)
    root = str(tmp_path / "saf")
    cfgs = SP.sam_search_configs(d, root, _opt_tuned(d))
    early = next(seeds[0] for seeds in _trials(cfgs, sam="saf")
                 if seeds[0].sam_hparams["kl_start_epoch"] < seeds[0].sam_hparams["lookback"])
    for c in cfgs:
        _record(c, val=0.9 if c is early else 0.5)
    tuned, _ = SP.select_sams(d, root, cfgs)
    assert tuned["adamw"]["saf"] == {**early.sam_hparams,
                                     "kl_start_epoch": early.sam_hparams["lookback"]}
    # The constants of an optimizer's space are part of its selection too.
    kl = _design(optimizers=("adamw", "kl-soap"), opt_trials=1, search_seeds=(10,),
                 domain=SR.SUPPLEMENTARY_DOMAIN)
    cfgs = SP.opt_search_configs(kl, str(tmp_path / "kl"))
    for c in cfgs:
        _record(c)
    tuned, _ = SP.select_optimizers(kl, str(tmp_path / "kl"), cfgs)
    assert tuned["cnn/synthetic"]["kl-soap"]["kernel_view"] == "matrix"
    assert set(tuned["cnn/synthetic"]["kl-soap"]) == {"lr", "weight_decay",
                                                      "precondition_frequency", "init_factor",
                                                      "kernel_view"}


def test_a_trial_that_lost_a_seed_takes_no_part(tmp_path):
    d = _design(optimizers=("adamw",), models=("cnn",))
    cfgs = SP.opt_search_configs(d, str(tmp_path))
    trials = _trials(cfgs)
    _record(trials[0][0], val=0.99)                    # its other seed never finished
    for i, seeds in enumerate(trials[1:], start=1):
        for c in seeds:
            _record(c, val=0.5 + 0.1 * i)
    tuned, notes = SP.select_optimizers(d, str(tmp_path), cfgs)
    assert tuned["cnn/synthetic"]["adamw"] == trials[3][0].optimizer_hparams
    assert notes == ["cnn/synthetic / adamw: selected among the 3 of 4 trials that have every "
                     "seed"]


def test_too_few_complete_trials_stop_the_selection(tmp_path):
    d = _design(optimizers=("adamw",), models=("cnn",))
    cfgs = SP.opt_search_configs(d, str(tmp_path))
    for c in _trials(cfgs)[0]:
        _record(c, val=0.9)                            # one complete trial of four
    with pytest.raises(SP.SelectionError, match="only 1 of the 4 trials of optimizer 'adamw'"):
        SP.select_optimizers(d, str(tmp_path), cfgs)
    for c in _trials(cfgs)[1]:
        _record(c, val=0.7)                            # two of four: enough
    tuned, notes = SP.select_optimizers(d, str(tmp_path), cfgs)
    assert tuned["cnn/synthetic"]["adamw"] == _trials(cfgs)[0][0].optimizer_hparams and notes
    with pytest.raises(SP.SelectionError, match="only 0 of the 4"):
        SP.select_optimizers(d, str(tmp_path / "empty"),
                             SP.opt_search_configs(d, str(tmp_path / "empty")))


def test_a_diverged_seed_keeps_a_trial_from_winning(tmp_path):
    d = _design(optimizers=("adamw",), models=("cnn",))
    cfgs = SP.opt_search_configs(d, str(tmp_path))
    trials = _trials(cfgs)
    _record(trials[0][0], val=0.99)
    _record(trials[0][1], val=float("nan"), diverged=True)       # diverged in one seed
    for i, seeds in enumerate(trials[1:], start=1):
        for c in seeds:
            _record(c, val=0.5 + 0.1 * i)
    tuned, notes = SP.select_optimizers(d, str(tmp_path), cfgs)
    assert tuned["cnn/synthetic"]["adamw"] == trials[3][0].optimizer_hparams and notes == []

    # Every trial diverged in one seed: the best of them wins, and the selection says so.
    root = str(tmp_path / "all")
    cfgs = SP.opt_search_configs(d, root)
    for i, seeds in enumerate(_trials(cfgs)):
        _record(seeds[0], val=0.5 + 0.1 * i)
        _record(seeds[1], val=float("nan"), diverged=True)
    tuned, notes = SP.select_optimizers(d, root, cfgs)
    assert tuned["cnn/synthetic"]["adamw"] == _trials(cfgs)[3][0].optimizer_hparams
    assert "diverged in 1 of its seeds" in notes[0]

    root = str(tmp_path / "none")
    cfgs = SP.opt_search_configs(d, root)
    for c in cfgs:
        _record(c, val=float("nan"), diverged=True)
    tuned, notes = SP.select_optimizers(d, root, cfgs)
    assert tuned["cnn/synthetic"]["adamw"] == _trials(cfgs)[0][0].optimizer_hparams
    assert "every trial diverged in every seed" in notes[0]


def test_a_run_recorded_under_another_spelling_of_the_directory_is_found(tmp_path, monkeypatch):
    """Selection finds a trial's runs as the resume does: by the experiment, not the run id."""
    monkeypatch.chdir(tmp_path)
    d = _design(optimizers=("adamw",), models=("cnn",), opt_trials=2)
    first = SP.opt_search_configs(d, "./res")
    for i, seeds in enumerate(_trials(first)):
        for c in seeds:
            _record(c, val=0.5 + 0.2 * i)
            with open(os.path.join(c.out_dir, c.run_id() + ".json"), "w") as f:
                json.dump({"config": c.to_dict()}, f)
    again = SP.opt_search_configs(d, str(tmp_path / "res"))
    assert again[0].run_id() != first[0].run_id()
    tuned, notes = SP.select_optimizers(d, str(tmp_path / "res"), again)
    assert tuned["cnn/synthetic"]["adamw"] == _trials(first)[1][0].optimizer_hparams
    assert notes == []


# -- failures remembered across launches -----------------------------------------------------------
def test_attempts_are_counted_kept_and_forgotten(tmp_path):
    path = str(tmp_path / "attempts.json")
    a = SP.Attempts(path, limit=2)
    assert a.count("r") == 0 and not a.given_up("r") and not os.path.exists(path)
    a.record_failures([("r", "opt_search", 1), ("s", "opt_search", 124)])
    a.record_failures([("r", "opt_search", -9)])
    assert a.count("r") == 2 and a.given_up("r") and not a.given_up("s")
    again = SP.Attempts(path, limit=2)                      # a relaunch
    assert again.given_up("r") and json.load(open(path))["r"]["returncode"] == -9
    assert not SP.Attempts(path, limit=3).given_up("r")     # --max-attempts raised
    # --retry-failed forgets the failures, except those of a search whose selection is frozen.
    again.record_failures([("h", "headline", 1)])
    assert again.reset(keep_stages=["opt_search"]) == 1
    assert again.given_up("r") and again.count("h") == 0
    assert again.reset() == 2 and not again.given_up("r")
    assert json.load(open(path)) == {} and SP.Attempts(path).count("r") == 0


def test_a_runs_failures_are_counted_under_its_experiment(tmp_path, monkeypatch):
    """Not under its run id, which changes with the spelling of the results directory: a relaunch
    that spells it differently must not start every count again."""
    monkeypatch.chdir(tmp_path)
    d = _design()
    rel = SP.opt_search_configs(d, "./res")[0]
    full = SP.opt_search_configs(d, str(tmp_path / "res"))[0]
    workers = dataclasses.replace(rel, num_workers=7, data_root="/elsewhere")
    assert rel.run_id() != full.run_id()
    assert SP.attempt_key(rel) == SP.attempt_key(full) == SP.attempt_key(workers)
    assert SP.attempt_key(rel).startswith("opt_search/")
    a = SP.Attempts(str(tmp_path / "attempts.json"), limit=2)
    a.record_failures([(rel, "opt_search", 1)])
    a.record_failures([(full, "opt_search", 137)])
    assert a.given_up(rel) and a.given_up(full) and a.count(workers) == 2
    entry = json.load(open(tmp_path / "attempts.json"))[SP.attempt_key(rel)]
    assert (entry["run_id"], entry["stage"], entry["returncode"]) == (full.run_id(), "opt_search",
                                                                      137)
    # Another seed, and the same experiment in another stage, are counted apart.
    assert SP.attempt_key(dataclasses.replace(rel, seed=99)) != SP.attempt_key(rel)
    assert SP.attempt_key(dataclasses.replace(rel, out_dir="./res/headline")) != \
        SP.attempt_key(rel)


# -- the stage runner ------------------------------------------------------------------------------
def _stage_configs(tmp_path, n, name="stage"):
    return [ExperimentConfig(sam="erm", optimizer="adamw", model="mlp", dataset="synthetic",
                             seed=s, epochs=1, out_dir=str(tmp_path / name), **COMMON)
            for s in range(n)]


def _runner(code=lambda cfg, attempt: 0, record=True, dead=None):
    """A stand-in for run_configs: ``code(config, attempt)`` is each run's exit status; a run
    that exits 0 leaves its index row (unless ``record`` is off). While GPU ``dead`` is among the
    GPUs of a pass, the runs that would land on it fail. Like run_configs, it starts no run once
    ``stop`` is set."""
    tries = collections.Counter()
    passes = []

    def runner(configs, **kw):
        out, started = [], 0
        gpus, stop = kw.get("gpus") or [], kw.get("stop")
        for c in configs:
            if stop is not None and stop.is_set():
                out.append((c.run_id(), SR.NOT_STARTED))
                continue
            tries[c.run_id()] += 1
            rc = code(c, tries[c.run_id()])
            if dead in gpus and started % len(gpus) == gpus.index(dead):
                rc = 1
            started += 1
            if rc == 0 and record:
                _record(c)
            if kw.get("on_result"):
                kw["on_result"](c, rc, 0.0)
            out.append((c.run_id(), rc))
        passes.append(dict(n=len(configs), started=started, gpus=kw.get("gpus"),
                           runs_per_gpu=kw.get("runs_per_gpu"), workers=kw.get("workers"),
                           resume=kw.get("resume"), die=kw.get("die_with_parent")))
        return out

    runner.passes, runner.tries = passes, tries
    return runner


def _stage(tmp_path, configs, runner, gpus=None, limit=3, health=None, lines=None, workers=8,
           runs_per_gpu=None):
    attempts = SP.Attempts(str(tmp_path / "attempts.json"), limit=limit)
    lines = [] if lines is None else lines
    report = SP.run_stage("stage", configs, workers=workers, gpus=[] if gpus is None else gpus,
                          attempts=attempts, log=lines.append, pause=0, runner=runner,
                          health=health, runs_per_gpu=runs_per_gpu)
    return report, attempts


def test_stage_runs_everything_once_and_a_relaunch_runs_nothing(tmp_path):
    cfgs = _stage_configs(tmp_path, 6)
    runner = _runner()
    report, attempts = _stage(tmp_path, cfgs, runner, gpus=[0, 1, 2, 3])
    assert (report.total, report.complete, report.ran, report.given_up) == (6, 6, 6, [])
    # Runs go out pinned across the GPUs, without the runner's own resume, tied to the launcher.
    assert runner.passes == [dict(n=6, started=6, gpus=[0, 1, 2, 3], runs_per_gpu=2, workers=8,
                                  resume=False, die=True)]
    again = _runner()
    report, _ = _stage(tmp_path, cfgs, again)
    assert again.passes == [] and (report.complete, report.ran) == (6, 0)


def test_a_failing_run_is_retried_then_left_out(tmp_path):
    cfgs = _stage_configs(tmp_path, 5)
    flaky, broken = cfgs[1].run_id(), cfgs[3].run_id()

    def code(c, attempt):
        if c.run_id() == broken:
            return 1
        return 137 if c.run_id() == flaky and attempt < 3 else 0

    lines = []
    runner = _runner(code)
    report, attempts = _stage(tmp_path, cfgs, runner, lines=lines)
    assert [p["n"] for p in runner.passes] == [5, 2, 2]
    assert report.complete == 4 and report.given_up == [broken] and report.ran == 9
    assert attempts.count(cfgs[1]) == 2 and attempts.count(cfgs[3]) == 3
    assert any("finished without 1 run(s) that failed 3 times" in ln for ln in lines)
    # A relaunch leaves the run out without starting it; --retry-failed tries it again.
    again = _runner(code)
    report, attempts = _stage(tmp_path, cfgs, again)
    assert again.passes == [] and report.given_up == [broken]
    attempts.reset()
    report, _ = _stage(tmp_path, cfgs, _runner())
    assert report.complete == 5 and report.given_up == []


def test_a_stage_in_which_nothing_has_ever_run_stops_and_charges_nothing(tmp_path):
    cfgs = _stage_configs(tmp_path, SP.SYSTEMIC_MIN_RUNS)
    with pytest.raises(SP.StageFailed, match="no run of 'stage' has ever completed, and all 16 "
                                             "runs started in this pass failed"):
        _stage(tmp_path, cfgs, _runner(lambda c, a: 1))
    assert not os.path.exists(tmp_path / "attempts.json")
    # Fewer runs than that are each charged, so a small stage still reaches its end.
    few = _stage_configs(tmp_path, 3, name="few")
    report, attempts = _stage(tmp_path, few, _runner(lambda c, a: 1))
    assert report.complete == 0 and len(report.given_up) == 3


def test_runs_that_keep_failing_do_not_stop_a_stage_that_has_run(tmp_path):
    """Sixteen or more runs that fail every time are left out like any others: the stage stops
    for them only while nothing in it has ever completed. A pass of nothing but failing runs is
    what every retry pass is, and what a relaunch with --retry-failed starts."""
    cfgs = _stage_configs(tmp_path, 40)
    bad = {c.run_id() for c in cfgs[:20]}
    runner = _runner(lambda c, a: int(c.run_id() in bad))
    report, attempts = _stage(tmp_path, cfgs, runner)
    assert [p["n"] for p in runner.passes] == [40, 20, 20]
    assert report.complete == 20 and len(report.given_up) == 20
    attempts.reset()                                        # --retry-failed
    again = _runner(lambda c, a: int(c.run_id() in bad))
    report, attempts = _stage(tmp_path, cfgs, again)
    assert [p["n"] for p in again.passes] == [20, 20, 20] and len(report.given_up) == 20
    assert all(attempts.count(c) == 3 for c in cfgs[:20])


def test_a_run_that_recorded_its_result_is_complete_whatever_its_exit_status(tmp_path):
    """A process that wrote its record and then ended badly has done its work."""
    cfgs = _stage_configs(tmp_path, 3)

    def runner(configs, **kw):
        for c in configs:
            _record(c)
        return [(c.run_id(), -11) for c in configs]

    lines = []
    report, _ = _stage(tmp_path, cfgs, runner, lines=lines)
    assert (report.complete, report.ran, report.given_up) == (3, 3, [])
    assert not os.path.exists(tmp_path / "attempts.json")
    assert any("recorded their result and then ended with a non-zero exit status" in ln
               for ln in lines)


def test_a_pass_is_cut_short_so_that_a_failed_gpu_is_found_early(tmp_path):
    """Until the machine has been checked once: sixteen failures in a pass, or one run at its
    time limit, and no further run is started before the check."""
    cfgs = _stage_configs(tmp_path, 100)
    gpus = [0, 1, 2, 3]
    runner = _runner(dead=3)
    lines = []
    report, _ = _stage(tmp_path, cfgs, runner, gpus=gpus, lines=lines,
                       health=lambda g: [x for x in g if x != 3])
    assert gpus == [0, 1, 2] and report.complete == 100 and report.given_up == []
    assert [(p["n"], p["started"]) for p in runner.passes] == [(100, 64), (52, 52)]
    assert report.ran == 64 + 52 and not os.path.exists(tmp_path / "attempts.json")
    assert any("16 runs of this pass have failed: no further run is started" in ln
               for ln in lines)

    # One run at its time limit is enough. The machine is fine here, so the run is charged.
    more = _stage_configs(tmp_path, 10, name="more")
    runner = _runner(lambda c, attempt: SP.TIMEOUT_CODE if c.seed == 2 and attempt == 1 else 0)
    checks = []
    report, attempts = _stage(tmp_path, more, runner, gpus=[0, 1], lines=lines,
                              health=lambda g: checks.append(1) or list(g))
    assert [(p["n"], p["started"]) for p in runner.passes] == [(10, 3), (8, 8)]
    assert report.complete == 10 and attempts.count(more[2]) == 1 and checks == [1]
    assert any("a run reached its time limit" in ln for ln in lines)

    # After one clean check a pass runs to its end: what fails then is the runs' own.
    rest = _stage_configs(tmp_path, 100, name="rest")
    runner = _runner(lambda c, attempt: int(c.seed % 2 == 1 and c.seed < 80))
    report, _ = _stage(tmp_path, rest, runner, gpus=[0, 1], health=lambda g: list(g))
    assert [p["started"] for p in runner.passes] == [32, 84, 40, 24]
    assert report.complete == 60 and len(report.given_up) == 40

    # A run at its time limit still ends a pass then: no planned run comes near the limit.
    late = _stage_configs(tmp_path, 12, name="late")
    runner = _runner(lambda c, attempt: SP.TIMEOUT_CODE if c.seed in (1, 6) and attempt == 1
                     else 0)
    report, _ = _stage(tmp_path, late, runner, gpus=[0, 1], health=lambda g: list(g))
    assert [p["started"] for p in runner.passes] == [2, 6, 6] and report.complete == 12
    # Without a check of the machine to make, nothing is cut short.
    alone = _stage_configs(tmp_path, 12, name="alone")
    runner = _runner(lambda c, attempt: SP.TIMEOUT_CODE if c.seed == 1 and attempt == 1 else 0)
    _stage(tmp_path, alone, runner)
    assert [p["started"] for p in runner.passes] == [12, 1]


def test_runs_per_gpu_stay_what_they_were_when_a_gpu_is_dropped(tmp_path):
    cfgs = _stage_configs(tmp_path, 40)
    gpus = [0, 1, 2, 3]
    runner = _runner(dead=1)
    report, _ = _stage(tmp_path, cfgs, runner, gpus=gpus, workers=32, runs_per_gpu=8,
                       health=lambda g: [x for x in g if x != 1])
    assert report.complete == 40 and gpus == [0, 2, 3]
    assert [(p["gpus"], p["runs_per_gpu"], p["workers"]) for p in runner.passes] == [
        ([0, 1, 2, 3], 8, 32), ([0, 2, 3], 8, 24)]
    # Left to itself a stage spreads its workers over the GPUs it has (here 11 on each).
    more = _stage_configs(tmp_path, 4, name="more")
    runner = _runner()
    _stage(tmp_path, more, runner, gpus=[0, 2, 3], workers=32)
    assert (runner.passes[0]["runs_per_gpu"], runner.passes[0]["workers"]) == (11, 32)


def test_a_gpu_that_fails_its_check_run_is_dropped_and_its_failures_are_not_charged(tmp_path):
    cfgs = _stage_configs(tmp_path, 20)
    gpus = [0, 1, 2, 3]
    asked = []

    def health(g):
        asked.append(list(g))
        return [x for x in g if x != 2]                # GPU 2 is broken

    runner = _runner(dead=2)                           # while it is in use, its runs fail
    lines = []
    report, attempts = _stage(tmp_path, cfgs, runner, gpus=gpus, health=health, lines=lines)
    assert report.complete == 20 and report.given_up == []
    assert gpus == [0, 1, 3]                            # dropped for the stages that follow, too
    assert asked == [[0, 1, 2, 3]] and not os.path.exists(tmp_path / "attempts.json")
    assert [(p["n"], p["gpus"]) for p in runner.passes] == [(20, [0, 1, 2, 3]), (5, [0, 1, 3])]
    assert any("GPU(s) [2] failed a check run" in ln for ln in lines)


def test_failures_on_a_healthy_machine_are_charged_and_a_dead_one_stops_the_stage(tmp_path):
    cfgs = _stage_configs(tmp_path, 4)
    bad = cfgs[0].run_id()
    report, attempts = _stage(tmp_path, cfgs, _runner(lambda c, a: int(c.run_id() == bad)),
                              gpus=[0, 1], health=lambda g: list(g))
    assert report.given_up == [bad] and attempts.count(cfgs[0]) == 3

    more = _stage_configs(tmp_path, 4, name="more")
    with pytest.raises(SP.StageFailed, match="the check run made afterwards failed too on every "
                                             "GPU"):
        _stage(tmp_path, more, _runner(lambda c, a: int(c.seed == 0)), gpus=[0, 1],
               health=lambda g: None)
    cpu = _stage_configs(tmp_path, 4, name="cpu")
    report, _ = _stage(tmp_path, cpu, _runner(lambda c, a: int(c.seed == 0 and a == 1)),
                       health=lambda g: [])           # without GPUs: [] means the check passed
    assert report.complete == 4


def test_a_run_that_ends_without_a_record_counts_as_failed(tmp_path):
    """Otherwise the stage would start it again for ever."""
    cfgs = _stage_configs(tmp_path, 3)
    runner = _runner(record=False)
    report, attempts = _stage(tmp_path, cfgs, runner)
    assert len(runner.passes) == 3 and report.complete == 0 and len(report.given_up) == 3
    assert json.load(open(tmp_path / "attempts.json"))[SP.attempt_key(cfgs[0])]["returncode"] \
        == SP.NO_RECORD
    # A runner that reports nothing for a run is treated the same way.
    silent = _stage_configs(tmp_path, 2, name="silent")
    report, _ = _stage(tmp_path, silent, lambda configs, **kw: [])
    assert len(report.given_up) == 2


def test_repeated_experiments_in_a_stage_run_once(tmp_path):
    cfgs = _stage_configs(tmp_path, 3)
    runner = _runner()
    report, _ = _stage(tmp_path, cfgs + [dataclasses.replace(cfgs[0], num_workers=4)], runner)
    assert report.total == 3 and runner.passes[0]["n"] == 3


# -- the timing stage ------------------------------------------------------------------------------
def test_time_steps_measures_a_configuration(tmp_path):
    cfg = ExperimentConfig(sam="sam", optimizer="sgd", model="mlp", dataset="synthetic", seed=0,
                           epochs=2, out_dir=str(tmp_path), sam_hparams={"rho": 0.05},
                           optimizer_hparams={"lr": 0.05}, **COMMON)
    row = T.time_steps(cfg, blocks=3, block_steps=4, warmup_steps=2, batches=3)
    assert row["finite"] and row["error"] is None and row["seconds_per_step"] > 0
    assert len(row["block_seconds_per_step"]) == 3 and row["held_batches"] == 3
    assert row["seconds_per_step"] == sorted(row["block_seconds_per_step"])[1]      # the median
    assert (row["sam"], row["optimizer"], row["sam_hparams"]) == ("sam", "sgd", {"rho": 0.05})
    assert not os.listdir(tmp_path)                                     # it writes nothing
    assert SP.timing_key(row) == SP.timing_key(cfg)

    diverging = dataclasses.replace(cfg, sam="erm", sam_hparams={},
                                    optimizer_hparams={"lr": 1e12, "momentum": 0.0})
    lost = T.time_steps(diverging, blocks=1, block_steps=4, warmup_steps=4)
    assert lost["finite"] is False and math.isnan(lost["seconds_per_step"])   # no time to report


def test_timing_command_appends_its_row(tmp_path):
    cfg = ExperimentConfig(sam="erm", optimizer="adamw", model="mlp", dataset="synthetic", seed=0,
                           epochs=2, out_dir=str(tmp_path / "t"), **COMMON)
    path, out = tmp_path / "c.json", tmp_path / "t" / "timing.jsonl"
    path.write_text(json.dumps(cfg.to_dict()))
    os.makedirs(tmp_path / "t")
    for _ in range(2):
        assert T.main(["--config", str(path), "--out", str(out), "--blocks", "1",
                       "--block-steps", "2", "--warmup-steps", "1"]) == 0
    assert len(open(out).read().splitlines()) == 2
    rows = SP.timing_rows(str(out))
    assert list(rows) == [SP.timing_key(cfg)]                     # one measurement per cell
    assert T.BLOCK_STEPS % 20 == 0 and T.BLOCK_STEPS % 3 == 0     # whole periods of every kind


def test_timing_key_ignores_where_the_results_live(tmp_path):
    d = _design()
    a = SP.timing_configs(d, "./res", _opt_tuned(d), _sam_tuned(d))
    b = SP.timing_configs(d, str(tmp_path / "res"), _opt_tuned(d), _sam_tuned(d))
    assert [SP.timing_key(c) for c in a] == [SP.timing_key(c) for c in b]
    assert a[0].run_id() != b[0].run_id() and len({SP.timing_key(c) for c in a}) == len(a)
    other = SP.timing_configs(d, "./res", _opt_tuned(d, {"lr": 0.02}), _sam_tuned(d))
    assert SP.timing_key(other[0]) != SP.timing_key(a[0])
    # Settings read back from a file compare equal: tuples as lists, numbers to nine digits.
    assert SP._canonical({"betas": (0.95, 0.95), "k": 2, "lr": 0.1 * 3}) == {
        "betas": [0.95, 0.95], "k": 2.0, "lr": 0.3}


def _measure(code=lambda cfg, attempt: 0, record=True):
    tries = collections.Counter()
    busy, clash, lock = collections.Counter(), [], threading.Lock()

    def measure(cfg, gpu, out_path, timeout, log_dir):
        with lock:
            busy[gpu] += 1
            if busy[gpu] > 1:
                clash.append(gpu)
            tries[cfg.run_id()] += 1
            attempt = tries[cfg.run_id()]
        rc = code(cfg, attempt)
        if rc == 0 and record:
            with lock, open(out_path, "a") as f:
                f.write(json.dumps({**cfg.to_dict(), "run_id": cfg.run_id(), "gpu": gpu,
                                    "seconds_per_step": 0.01, "finite": True}) + "\n")
        with lock:
            busy[gpu] -= 1
        return rc

    measure.tries, measure.clash = tries, clash
    return measure


def test_timing_stage_measures_each_cell_once_and_alone_on_its_gpu(tmp_path):
    d = _design()
    cfgs = SP.timing_configs(d, str(tmp_path), _opt_tuned(d), _sam_tuned(d))
    out = str(tmp_path / "timing" / "timing.jsonl")
    attempts = SP.Attempts(str(tmp_path / "attempts.json"))
    measure = _measure()
    report = SP.run_timing(cfgs, out, [0, 1], attempts=attempts, log=lambda m: None,
                           measure=measure)
    assert (report.total, report.complete, report.ran) == (12, 12, 12) and not measure.clash
    rows = SP.timing_rows(out)
    assert len(rows) == 12 and {r["gpu"] for r in rows.values()} == {0, 1}
    again = _measure()
    report = SP.run_timing(cfgs, out, [0, 1], attempts=attempts, log=lambda m: None,
                           measure=again)
    assert not again.tries and (report.complete, report.ran) == (12, 0)


def test_timing_stage_retries_and_leaves_out_like_a_stage(tmp_path):
    d = _design()
    cfgs = SP.timing_configs(d, str(tmp_path), _opt_tuned(d), _sam_tuned(d))
    out = str(tmp_path / "timing" / "timing.jsonl")
    attempts = SP.Attempts(str(tmp_path / "attempts.json"))
    bad, flaky = cfgs[0].run_id(), cfgs[5].run_id()

    def code(cfg, attempt):
        return 1 if cfg.run_id() == bad else int(cfg.run_id() == flaky and attempt == 1)

    report = SP.run_timing(cfgs, out, [], attempts=attempts, log=lambda m: None,
                           measure=_measure(code))
    assert report.complete == 11 and report.given_up == [bad] and attempts.count(cfgs[5]) == 1
    # A measurement that leaves no row is a failure too.
    attempts.reset()
    report = SP.run_timing(cfgs[:1], str(tmp_path / "timing" / "other.jsonl"), [],
                           attempts=attempts, log=lambda m: None, measure=_measure(record=False))
    assert report.given_up == [bad] and attempts.count(cfgs[0]) == 3


def test_a_gpu_that_fails_twice_in_a_row_stops_measuring_until_the_machine_is_checked(tmp_path):
    d = _design()
    cfgs = SP.timing_configs(d, str(tmp_path), _opt_tuned(d), _sam_tuned(d))     # 12 cells
    out = str(tmp_path / "timing" / "timing.jsonl")
    attempts = SP.Attempts(str(tmp_path / "attempts.json"))
    gpus, used = [0, 1], []

    def measure(cfg, gpu, out_path, timeout, log_dir):
        used.append(gpu)
        if gpu == 1:                                   # GPU 1 is broken
            return 1
        with open(out_path, "a") as f:
            f.write(json.dumps({**cfg.to_dict(), "run_id": cfg.run_id(),
                                "seconds_per_step": 0.01, "finite": True}) + "\n")
        return 0

    report = SP.run_timing(cfgs, out, gpus, attempts=attempts, log=lambda m: None,
                           measure=measure, pause=0, health=lambda g: [x for x in g if x != 1])
    assert gpus == [0] and report.complete == 12 and report.given_up == []
    assert used.count(1) == SP.SLOT_FAILURE_STREAK       # not its whole share of six
    assert not os.path.exists(tmp_path / "attempts.json")

    # A measurement that reaches its time limit stops its GPU at once: every further one would
    # hold the stage for as long.
    hung, gpus = str(tmp_path / "timing" / "hung.jsonl"), [0, 1]
    del used[:]

    def hangs(cfg, gpu, out_path, timeout, log_dir):
        return SP.TIMEOUT_CODE if gpu == 1 and not used.append(gpu) else measure(
            cfg, gpu, out_path, timeout, log_dir)

    report = SP.run_timing(cfgs, hung, gpus, attempts=attempts, log=lambda m: None,
                           measure=hangs, pause=0, health=lambda g: [x for x in g if x != 1])
    assert gpus == [0] and report.complete == 12 and used.count(1) == 1

    # Nothing measures at all: the stage stops instead of charging every cell.
    other = str(tmp_path / "timing" / "other.jsonl")
    many = [dataclasses.replace(cfgs[0], seed=s) for s in range(SP.SYSTEMIC_MIN_RUNS)]
    many = [dataclasses.replace(c, optimizer_hparams={"lr": 0.01 + 0.001 * c.seed}) for c in many]
    with pytest.raises(SP.StageFailed, match="no timing measurement has ever completed"):
        SP.run_timing(many, other, [], attempts=attempts, log=lambda m: None,
                      measure=lambda *a: 1, pause=0)
    assert not os.path.exists(tmp_path / "attempts.json")


# -- the tables ------------------------------------------------------------------------------------
def test_tables_report_the_recorded_study(tmp_path):
    d = _design(models=("cnn",))
    root = str(tmp_path)
    opt = _opt_tuned(d, {"lr": 1e-4, "weight_decay": 1e-1})       # the two ends of the ranges
    sam = _sam_tuned(d)
    sam["adamw"]["sam"] = {"rho": 1.0}
    SP.write_json(os.path.join(root, "selection.json"), {"opt_tuned": opt, "sam_tuned": sam})
    acc = {"erm": (0.60, 0.62), "sam": (0.65, 0.63), "saf": (0.61, float("nan"))}
    for c in SP.headline_configs(d, root, opt, sam):
        value = acc[c.sam][c.seed] + (0.1 if c.optimizer == "sgd" else 0.0)
        _record(c, val=value, test=value, diverged=not math.isfinite(value))
    os.makedirs(os.path.join(root, "timing"))
    with open(os.path.join(root, "timing", "timing.jsonl"), "w") as f:
        for c in SP.timing_configs(d, root, opt, sam):
            f.write(json.dumps({**c.to_dict(), "run_id": c.run_id(), "finite": True,
                                "steps_per_epoch": 10, "gpu_name": None,
                                "seconds_per_step": 0.02 if c.sam == "sam" else 0.01}) + "\n")
    import pandas as pd

    made = SP.write_tables(d, root, log=lambda m: None)
    assert set(made) == {"selected_hyperparameters.csv", "headline.csv", "headline.md",
                         "gain_over_erm.csv", "rankings.csv", "timing.csv"}
    read = lambda name: pd.read_csv(os.path.join(root, "tables", name))  # noqa: E731

    sel = read("selected_hyperparameters.csv").set_index(["kind", "cell", "name", "hyperparameter"])
    assert sel.loc[("optimizer", "cnn/synthetic", "adamw", "lr"), "range_position"] == 0.0
    assert sel.loc[("optimizer", "cnn/synthetic", "adamw", "weight_decay"), "range_position"] == 1.0
    assert sel.loc[("sam", "adamw", "sam", "rho"), "value"] == 1.0
    assert sel.loc[("sam", "adamw", "sam", "rho"), "searched_value"] == 1.0
    assert sel.loc[("sam", "adamw", "sam", "rho"), "range_position"] == 1.0

    head = read("headline.csv").set_index(["optimizer", "sam"])
    assert head.loc[("adamw", "erm"), "test_acc_at_best_val_mean"] == pytest.approx(0.61)
    assert head.loc[("adamw", "saf"), "n_seeds"] == 1 and head.loc[("adamw", "saf"), "n_runs"] == 2
    assert head.loc[("adamw", "saf"), "n_diverged"] == 1 and head["n_missing"].sum() == 0
    assert head.loc[("adamw", "erm"), "n_diverged"] == 0
    text = open(os.path.join(root, "tables", "headline.md")).read()
    assert "| sam | adamw | sgd |" in text and "61.00†" in text and "diverged seed" in text

    gain = read("gain_over_erm.csv").set_index(["optimizer", "sam"])
    # Seed-paired: (0.65 - 0.60 + 0.63 - 0.62) / 2 = 3 points; SAF has one pair left.
    assert gain.loc[("adamw", "sam"), "gain_points"] == pytest.approx(3.0)
    assert gain.loc[("adamw", "sam"), "n_pairs"] == 2 and gain.loc[("sgd", "saf"), "n_pairs"] == 1
    assert gain.loc[("sgd", "saf"), "gain_points"] == pytest.approx(1.0)
    assert gain.loc[("sgd", "saf"), "n_diverged"] == 1 and gain["n_diverged_erm"].sum() == 0

    ranks = read("rankings.csv")
    assert ranks[ranks["kind"] == "optimizer"].iloc[0]["name"] == "sgd"
    assert ranks[ranks["kind"] == "sam"].iloc[0]["name"] == "sam"
    by_name = ranks.set_index(["kind", "name"])
    assert by_name.loc[("sam", "saf"), "diverged_seeds"] == 2          # one under each optimizer
    assert by_name.loc[("sam", "saf"), "cells_with_diverged_seeds"] == 2
    assert by_name.loc[("optimizer", "sgd"), "diverged_seeds"] == 1
    assert by_name["missing_seeds"].sum() == 0

    timing = read("timing.csv").set_index(["optimizer", "sam"])
    assert timing.loc[("adamw", "sam"), "relative_to_adamw_erm"] == pytest.approx(2.0)
    assert timing.loc[("sgd", "erm"), "relative_to_adamw_erm"] == pytest.approx(1.0)
    assert SP.write_tables(d, str(tmp_path / "nothing"), log=lambda m: None) == []


def test_tables_hold_the_planned_runs_only_and_count_the_missing_seeds(tmp_path):
    import pandas as pd

    d = _design(models=("cnn",), optimizers=("adamw",))
    root = str(tmp_path)
    opt, sam = _opt_tuned(d), _sam_tuned(d)
    SP.write_json(os.path.join(root, "selection.json"), {"opt_tuned": opt, "sam_tuned": sam})
    for c in SP.headline_configs(d, root, opt, sam):
        if (c.sam, c.seed) != ("sam", 1):                   # this run failed every attempt
            _record(c, val=0.6)
    # A run of another plan in the same index (a directory continued after a plan change).
    _record(SP.headline_configs(d, root, _opt_tuned(d, {"lr": 0.5}), sam)[0], val=0.99)
    SP.write_tables(d, root, log=lambda m: None)
    head = pd.read_csv(os.path.join(root, "tables", "headline.csv")).set_index("sam")
    assert head.loc["erm", "test_acc_at_best_val_mean"] == pytest.approx(0.6)    # not 0.99's
    assert head.loc["erm", "n_runs"] == 2 and head.loc["erm", "n_missing"] == 0
    assert head.loc["sam", "n_runs"] == 1 and head.loc["sam", "n_missing"] == 1
    assert head["n_diverged"].sum() == 0
    text = open(os.path.join(root, "tables", "headline.md")).read()
    assert "60.00‡" in text and "seed without a result" in text and "†" not in text
    ranks = pd.read_csv(os.path.join(root, "tables", "rankings.csv")).set_index(["kind", "name"])
    assert ranks.loc[("sam", "sam"), "missing_seeds"] == 1
    assert ranks.loc[("sam", "erm"), "missing_seeds"] == 0


def test_the_selected_settings_table_places_the_value_the_search_drew(tmp_path):
    """SAF starts its KL term no earlier than its look-back, so a selection can hold a start
    epoch that no trial drew. The table gives both, and the position in the range is that of
    the drawn value."""
    import pandas as pd

    from optframework.sam import effective_hparams

    d = _design(models=("cnn",), optimizers=("adamw",), sam_trials=8, search_epochs=50)
    root = str(tmp_path)
    trials = S.searched_space(d, "sam", "saf").sobol(d.sam_trials, seed=0)
    early = next(t for t in trials if t["kl_start_epoch"] < t["lookback"])
    selected = SP._jsonable(effective_hparams("saf", dict(early)))
    assert selected["kl_start_epoch"] == early["lookback"]
    assert SP._searched_trial(d, "saf", selected) == early
    assert SP._searched_trial(d, "saf", {**selected, "reinforce": 123.0}) is None
    sam = _sam_tuned(d)
    sam["adamw"]["saf"] = selected
    SP.write_json(os.path.join(root, "selection.json"),
                  {"opt_tuned": _opt_tuned(d), "sam_tuned": sam})
    SP.write_tables(d, root, log=lambda m: None)
    sel = pd.read_csv(os.path.join(root, "tables", "selected_hyperparameters.csv")).set_index(
        ["kind", "cell", "name", "hyperparameter"])
    row = sel.loc[("sam", "adamw", "saf", "kl_start_epoch")]
    assert float(row["value"]) == early["lookback"]
    assert float(row["searched_value"]) == early["kl_start_epoch"]
    assert row["range_position"] == pytest.approx(
        [1, 2, 5, 10].index(early["kl_start_epoch"]) / 3, abs=1e-3)
    same = sel.loc[("sam", "adamw", "saf", "reinforce")]
    assert float(same["value"]) == float(same["searched_value"]) == pytest.approx(
        early["reinforce"])


def test_a_configuration_that_diverged_while_it_was_timed_has_no_time(tmp_path):
    import pandas as pd

    d = _design(models=("cnn",), optimizers=("adamw",))
    root = str(tmp_path)
    os.makedirs(os.path.join(root, "timing"))
    with open(os.path.join(root, "timing", "timing.jsonl"), "w") as f:
        for c in SP.timing_configs(d, root, _opt_tuned(d), _sam_tuned(d)):
            f.write(json.dumps({**c.to_dict(), "run_id": c.run_id(), "finite": c.sam != "saf",
                                "steps_per_epoch": 10, "gpu_name": None,
                                "seconds_per_step": 0.03 if c.sam == "saf" else 0.01}) + "\n")
    assert SP.write_tables(d, root, log=lambda m: None) == ["timing.csv"]
    t = pd.read_csv(os.path.join(root, "tables", "timing.csv")).set_index("sam")
    assert math.isnan(t.loc["saf", "seconds_per_step"])
    assert math.isnan(t.loc["saf", "relative_to_adamw_erm"]) and not t.loc["saf", "finite"]
    assert t.loc["sam", "relative_to_adamw_erm"] == pytest.approx(1.0)

    # Once the selections are frozen, only their cells are listed: a measurement of settings
    # that are no longer planned stays in the file and out of the table.
    SP.write_json(os.path.join(root, "selection.json"),
                  {"opt_tuned": _opt_tuned(d, {"lr": 0.02}), "sam_tuned": _sam_tuned(d)})
    with open(os.path.join(root, "timing", "timing.jsonl"), "a") as f:
        c = SP.timing_configs(d, root, _opt_tuned(d, {"lr": 0.02}), _sam_tuned(d))[0]
        f.write(json.dumps({**c.to_dict(), "run_id": c.run_id(), "finite": True,
                            "steps_per_epoch": 10, "gpu_name": None,
                            "seconds_per_step": 0.05}) + "\n")
    SP.write_tables(d, root, log=lambda m: None)
    t = pd.read_csv(os.path.join(root, "tables", "timing.csv"))
    assert len(t) == 1 and t.loc[0, "seconds_per_step"] == 0.05


# -- the launcher ----------------------------------------------------------------------------------
def _args(*argv):
    return SRUN._parser().parse_args(list(argv))


def test_a_results_directory_keeps_the_design_of_its_first_launch(tmp_path, monkeypatch):
    from optframework import fetch_kl

    monkeypatch.setattr(fetch_kl, "kl_available", lambda: False)
    root = str(tmp_path / "res")
    design, stored = SRUN.resolve_design(_args("--smoke", "--opt-trials", "3"), root)
    assert stored is None and design.opt_trials == 3 and design.name == "smoke"
    assert design.common["device"] in ("cpu", "cuda")
    os.makedirs(root)
    SP.write_json(os.path.join(root, "design.json"), {
        "design": design.to_json(), "fingerprint": SP.plan_fingerprint(design, root)})

    again, stored = SRUN.resolve_design(_args("--smoke"), root)          # nothing passed again
    assert again == design and stored["fingerprint"] == SP.plan_fingerprint(again, root)
    moved, _ = SRUN.resolve_design(_args("--smoke", "--data-root", "/data"), root)
    assert moved.common["data_root"] == "/data"
    assert SP.plan_fingerprint(moved, root) == stored["fingerprint"]
    with pytest.raises(SystemExit, match="--opt-trials 5 contradicts the 3"):
        SRUN.resolve_design(_args("--smoke", "--opt-trials", "5"), root)
    with pytest.raises(SystemExit, match="holds the 'smoke' design, not 'supplementary'"):
        SRUN.resolve_design(_args(), root)
    other = "cuda" if design.common["device"] == "cpu" else "cpu"
    with pytest.raises(SystemExit, match=f"--device {other} contradicts"):
        SRUN.resolve_design(_args("--smoke", "--device", other), root)
    with pytest.raises(SystemExit, match="--search-seeds takes integers"):
        SRUN.resolve_design(_args("--smoke", "--search-seeds", "a,b"), str(tmp_path / "new"))


def test_options_that_cannot_be_right_are_refused_before_anything_is_written(tmp_path):
    root = tmp_path / "res"
    for argv, match in ((["--device", "cuda:1"], "invalid choice"),      # the GPUs are --gpus
                        (["--max-attempts", "0"], "--max-attempts must be at least 1"),
                        (["--run-timeout-hours", "0"], "--run-timeout-hours must be positive"),
                        (["--workers", "0"], "--workers must be at least 1"),
                        (["--opt-trials", "0"], "--opt-trials must be at least 1"),
                        (["--search-seeds", ","], "--search-seeds is empty"),
                        (["--no-such-option"], "unrecognized arguments")):
        with pytest.raises(SRUN.Refused, match=match):
            SRUN.main(["--smoke", "--out-dir", str(root), *argv])
    assert not root.exists()
    assert issubclass(SRUN.Refused, SystemExit)


def test_the_command_exits_with_status_3_when_it_is_refused(tmp_path):
    root = tmp_path / "res"
    out = subprocess.run([sys.executable, os.path.join(ROOT, "supplementary_runs.py"), "--smoke",
                          "--out-dir", str(root), "--max-attempts", "0"],
                         capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == SRUN.EXIT_REFUSED == 3
    assert "--max-attempts must be at least 1" in out.stderr and not root.exists()


def test_gpus_are_the_visible_ones_or_the_named_ones(monkeypatch):
    cuda = _design(common={**COMMON, "device": "cuda"})
    assert SRUN._gpus(_args("--gpus", "0,1"), _design()) == []           # a CPU design has none
    with pytest.raises(SRUN.Refused, match="CUDA is not available"):
        SRUN._gpus(_args(), cuda)
    monkeypatch.setattr(SRUN, "_GPU_NAMES", ["H100"] * 4)
    assert SRUN._gpus(_args(), cuda) == [0, 1, 2, 3]
    assert SRUN._gpus(_args("--gpus", "3,1"), cuda) == [3, 1]
    for bad in ("4", "0,0", "a", ",", "-1"):
        with pytest.raises(SRUN.Refused, match="this process sees 4 GPU"):
            SRUN._gpus(_args(f"--gpus={bad}"), cuda)
    # The launcher itself never initialises CUDA: it asks a child process, once.
    asked = []

    class Out:
        stdout = 'a warning line\nGPUS=["NVIDIA H100", "NVIDIA H100"]\n'

    monkeypatch.setattr(SRUN, "_GPU_NAMES", None)
    monkeypatch.setattr(SRUN.subprocess, "run", lambda *a, **k: asked.append(a) or Out())
    assert SRUN._visible_gpus() == ["NVIDIA H100"] * 2 == SRUN._visible_gpus()
    assert len(asked) == 1


def test_a_refused_relaunch_changes_nothing(tmp_path, in_process, monkeypatch):
    """The plan is checked before --retry-failed forgets anything, and before the launcher takes its
    lock or writes to its log: a refused relaunch changes no file of the directory."""
    root = str(tmp_path / "res")
    failed = _fails(monkeypatch, lambda c: c.out_dir.endswith("headline") and c.seed == 1
                    and c.sam == "saf")
    argv = ["--smoke", "--out-dir", root, "--workers", "1", "--no-preflight"]
    assert SRUN.main(argv) == 1 and len(failed) == 6

    def files():
        out = {}
        for d, _, names in os.walk(root):
            for f in names:
                with open(os.path.join(d, f), "rb") as fh:
                    out[os.path.relpath(os.path.join(d, f), root)] = fh.read()
        return out
    before = files()
    assert "attempts.json" in before and "launcher.log" in before
    monkeypatch.setattr(SP, "plan_fingerprint", lambda d, root: "another plan")
    with pytest.raises(SRUN.Refused, match="plans other runs"):
        SRUN.main(argv + ["--retry-failed"])
    assert files() == before


def test_code_that_plans_other_runs_is_refused(tmp_path):
    design = _design()
    lines = []
    stored = {"fingerprint": SP.plan_fingerprint(design, str(tmp_path)), "started": "then"}
    SRUN._check_plan(design, stored, str(tmp_path), _args("--smoke"), lines.append)
    changed = dataclasses.replace(design, sam_trials=5)
    with pytest.raises(SystemExit, match="plans other runs for the 'smoke' design"):
        SRUN._check_plan(changed, stored, str(tmp_path), _args("--smoke"), lines.append)
    SRUN._check_plan(changed, stored, str(tmp_path), _args("--smoke", "--accept-plan-change"),
                     lines.append)
    assert len(lines) == 1 and "WARNING" in lines[0]


def test_plan_lists_the_study_and_writes_nothing(tmp_path, capsys):
    root = tmp_path / "res"
    assert SRUN.main(["--plan", "--out-dir", str(root)]) == 0
    out = capsys.readouterr().out
    assert "(not started)" in out and not root.exists()
    for stage, runs in (("opt_search", 2560), ("sam_search", 970), ("headline", 1400),
                        ("timing", 280)):
        assert any(ln.split()[:2] == [stage, str(runs)] for ln in out.splitlines())
    assert "total about 30.2 h (1.3 days)" in out and "40.5 h (1.7 days)" in out
    assert any(ln.split()[:5] == ["timing", "280", "0", "35", "min"] for ln in out.splitlines())


def _fake_runs(outcome):
    """A stand-in for the launcher's run_configs: ``outcome(config, gpus)`` says how a run ends:
    ``"ok"`` (its record is written, exit status 0), ``"diverged"`` (the record of a diverged
    run, exit status 0) or an exit status (no record)."""
    seen = []

    def fake(configs, gpus=None, **kw):
        out = []
        for c in configs:
            what = outcome(c, gpus or [])
            seen.append((c.seed, tuple(gpus or ()), what))
            if what == "ok":
                _record(c)
            elif what == "diverged":
                _record(c, val=float("nan"), diverged=True, divergence="non-finite loss")
            out.append((c.run_id(), 0 if isinstance(what, str) else what))
        return out

    fake.seen = seen
    return fake


def test_health_check_reports_the_usable_gpus(tmp_path, monkeypatch):
    """One plain run on each GPU; a GPU that fails gets a second one before it counts as failed."""
    failed_once = set()

    def outcome(c, gpus):
        if gpus == [1]:                                # GPU 1 is broken
            return 1
        if gpus == [2] and 2 not in failed_once:       # GPU 2 fails its first check run only
            failed_once.add(2)
            return 1
        return "ok"

    fake = _fake_runs(outcome)
    monkeypatch.setattr(SRUN, "run_configs", fake)
    lines = []
    check = SRUN._health_check(_design(), str(tmp_path), lines.append)
    assert check([0, 1, 2, 3]) == [0, 2, 3]
    assert sorted(g for _, g, _ in fake.seen) == [(0,), (1,), (1,), (2,), (2,), (3,)]
    assert any("making it once more" in ln for ln in lines)
    assert check([1]) is None                           # nothing can run
    assert check([]) == []                              # without GPUs: the one check run passed
    seeds = [seed for seed, _, _ in fake.seen]
    assert len(set(seeds)) == len(seeds)                # every check run is a run of its own

    # The record decides, not the exit status: a check run that diverged has not passed, and
    # neither has one that could not be made.
    monkeypatch.setattr(SRUN, "run_configs", _fake_runs(lambda c, gpus: "diverged"))
    assert check([]) is None

    def cannot(configs, **kw):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(SRUN, "run_configs", cannot)
    assert check([0]) is None and any("check run not made" in ln for ln in lines)


def _check_runs(tmp_path, monkeypatch, outcome, gpus, health=None):
    """Make the launcher's check runs, ``outcome(config, gpus)`` deciding how each ends."""
    fake = _fake_runs(outcome)
    monkeypatch.setattr(SRUN, "run_configs", fake)
    lines = []
    SRUN._canary(_design(), str(tmp_path), gpus, 8, 2, health or (lambda g: list(g)),
                 lines.append)
    return fake, lines


def test_check_runs_pass_or_refuse_the_launch(tmp_path, monkeypatch):
    n = len(SP.canary_configs(_design(), str(tmp_path)))
    fake, lines = _check_runs(tmp_path / "ok", monkeypatch, lambda c, g: "ok", [0, 1])
    assert len(fake.seen) == n and any("all check runs passed" in ln for ln in lines)

    # A check run that fails is made once more; if it passes then, the launch goes on.
    once = set()

    def flaky(c, g):
        if c.sam == "saf" and c.run_id() not in once:
            once.add(c.run_id())
            return 1
        return "ok"

    fake, lines = _check_runs(tmp_path / "flaky", monkeypatch, flaky, [0, 1])
    assert once and len(fake.seen) == n + len(once)
    assert any(f"making the {len(once)} failed check run(s) once more" in ln for ln in lines)

    # One that fails twice refuses the launch, with its reason. A check run that diverges has
    # failed too: at the builders' defaults, after two epochs, something is wrong.
    with pytest.raises(SRUN.Refused, match=r"check run\(s\) failed twice .*exit status 1"):
        _check_runs(tmp_path / "bad", monkeypatch, lambda c, g: 1 if c.sam == "saf" else "ok",
                    [0, 1])
    with pytest.raises(SRUN.Refused, match=r"failed twice .*diverged \(non-finite loss\)"):
        _check_runs(tmp_path / "nan", monkeypatch,
                    lambda c, g: "diverged" if c.optimizer == "sgd" else "ok", [])
    # Nothing runs at all: the plain run made to check the machine fails as well.
    with pytest.raises(SRUN.Refused, match="so did a plain run on every GPU"):
        _check_runs(tmp_path / "dead", monkeypatch, lambda c, g: 1, [0, 1],
                    health=lambda g: None)


def test_check_runs_drop_a_gpu_that_fails_and_go_on_with_the_others(tmp_path, monkeypatch):
    """A node that has lost a GPU still starts: the check runs that GPU failed are made again
    on the others."""
    gpus = [0, 1, 2, 3]
    cfgs = SP.canary_configs(_design(), str(tmp_path))
    victims = {c.run_id() for c in cfgs[::3]}           # the runs GPU 2 takes

    def outcome(c, g):
        return 1 if 2 in g and c.run_id() in victims else "ok"

    fake, lines = _check_runs(tmp_path, monkeypatch, outcome, gpus,
                              health=lambda g: [x for x in g if x != 2])
    assert gpus == [0, 1, 3] and len(fake.seen) == len(cfgs) + len(victims)
    assert {g for _, g, _ in fake.seen} == {(0, 1, 2, 3), (0, 1, 3)}
    assert any("GPU(s) [2] failed a plain check run and are not used" in ln for ln in lines)
    assert any("all check runs passed" in ln for ln in lines)


@pytest.fixture
def in_process(monkeypatch):
    """Run the launcher's runs and measurements in this process instead of in subprocesses."""
    from optframework import fetch_kl

    started = []

    def run(config, gpu=None, threads=None, **kw):
        started.append(os.path.basename(config.out_dir))
        run_experiment(config)
        return config.run_id(), 0

    def measure(cfg, gpu, out_path, timeout, log_dir):
        started.append("timing")
        row = T.time_steps(cfg, blocks=1, block_steps=2, warmup_steps=1, batches=2)
        with open(out_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        return 0

    micro = SP.Design(
        name="smoke", optimizers=("adamw", "sgd"), sams=("erm", "sam", "saf"), models=("mlp",),
        datasets=("synthetic",), reference=("mlp", "synthetic"), opt_trials=2, sam_trials=2,
        search_seeds=(10,), final_seeds=(0, 1), search_epochs=2, final_epochs=2, probes=False,
        common=dict(COMMON))
    monkeypatch.setitem(SP.DESIGNS, "smoke", micro)
    monkeypatch.setattr(fetch_kl, "kl_available", lambda: False)
    monkeypatch.setattr(cli, "_run_subprocess", run)
    monkeypatch.setattr(SP, "_measure_in_subprocess", measure)
    return started


def test_the_study_runs_from_first_launch_to_its_tables_and_resumes(tmp_path, in_process, capsys,
                                                                   monkeypatch):
    root = str(tmp_path / "res")
    argv = ["--smoke", "--out-dir", root, "--workers", "1", "--device", "cpu"]
    assert SRUN.main(argv) == 0
    out = capsys.readouterr().out
    assert "study complete" in out and "opt_search 4/4, sam_search 10/10, headline 12/12" in out
    assert os.path.abspath(root) in out
    counts = collections.Counter(in_process)
    assert (counts["opt_search"], counts["sam_search"], counts["headline"], counts["timing"]) == (
        4, 10, 12, 6)
    assert counts["preflight"] == 6                       # every optimizer x method once

    sel = json.load(open(os.path.join(root, "selection.json")))
    assert set(sel["opt_tuned"]) == {"mlp/synthetic"}
    assert set(sel["opt_tuned"]["mlp/synthetic"]) == {"adamw", "sgd"}
    assert set(sel["sam_tuned"]["sgd"]) == {"erm", "sam", "saf"}
    assert sel["provenance"]["opt_tuned"]["complete"] == 4
    stage1 = SP.opt_search_configs(SP.DESIGNS["smoke"], root)
    assert sel["opt_tuned"]["mlp/synthetic"]["sgd"] in [c.optimizer_hparams for c in stage1]
    # The headline ran the frozen selections, and the sharpness search each optimizer's own.
    rows = SP.index_rows(os.path.join(root, "headline", "index.jsonl")).values()
    assert len(rows) == 12 and {r["seed"] for r in rows} == {0, 1}
    for r in rows:
        assert r["optimizer.lr"] == sel["opt_tuned"]["mlp/synthetic"][r["optimizer"]]["lr"]
        if r["sam"] == "sam":
            assert r["sam.rho"] == sel["sam_tuned"][r["optimizer"]]["sam"]["rho"]
    searched = SP.index_rows(os.path.join(root, "sam_search", "index.jsonl")).values()
    assert {(r["optimizer"], r["optimizer.lr"]) for r in searched} == {
        (o, hp["lr"]) for o, hp in sel["opt_tuned"]["mlp/synthetic"].items()}
    assert {r["seed"] for r in searched} == {10}
    for name in ("design.json", "launches.jsonl", "launcher.log", "tables/headline.md",
                 "tables/gain_over_erm.csv", "tables/timing.csv",
                 "tables/selected_hyperparameters.csv"):
        assert os.path.exists(os.path.join(root, name)), name
    assert not os.path.exists(os.path.join(root, "attempts.json"))

    # Run it again: nothing is started, not even the check runs, and the frozen selections
    # are reused.
    del in_process[:]
    assert SRUN.main(["--smoke", "--out-dir", root, "--workers", "1"]) == 0
    out = capsys.readouterr().out
    assert in_process == [] and "nothing is started, and the tables are rebuilt" in out
    assert "its selection (opt_tuned) is frozen" in out
    assert "its selection (sam_tuned) is frozen" in out
    assert json.load(open(os.path.join(root, "selection.json"))) == sel
    assert len(open(os.path.join(root, "launches.jsonl")).read().splitlines()) == 2

    assert SRUN.main(["--smoke", "--out-dir", root, "--plan"]) == 0
    plan = capsys.readouterr().out
    assert any(ln.split()[:3] == ["headline", "12", "12"] for ln in plan.splitlines())
    assert any(ln.split()[:3] == ["timing", "6", "6"] for ln in plan.splitlines())
    del in_process[:]
    assert SRUN.main(["--smoke", "--out-dir", root, "--tables"]) == 0 and in_process == []

    # Tables that cannot be written do not undo the study: the launch says so and exits with 1.
    def no_tables(*a, **k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(SP, "write_tables", no_tables)
    assert SRUN.main(["--smoke", "--out-dir", root, "--workers", "1"]) == SRUN.EXIT_LEFT_OUT == 1
    assert "the tables could not be written" in capsys.readouterr().out


def test_an_interrupted_study_continues_with_the_same_selections(tmp_path, in_process, monkeypatch,
                                                                 capsys):
    """Stop the first launch in the middle of the sharpness search; the relaunch reuses the
    frozen optimizer selection, runs only what is missing and builds the same study as an
    uninterrupted one."""
    whole = str(tmp_path / "whole")
    assert SRUN.main(["--smoke", "--out-dir", whole, "--workers", "1", "--no-preflight"]) == 0

    root = str(tmp_path / "res")
    run = cli._run_subprocess

    class Stop(BaseException):                      # as Ctrl-C is: no run's own failure
        pass

    def stops(config, **kw):
        if in_process.count("sam_search") == 3:
            raise Stop()
        return run(config, **kw)

    del in_process[:]
    monkeypatch.setattr(cli, "_run_subprocess", stops)
    with pytest.raises(Stop):
        SRUN.main(["--smoke", "--out-dir", root, "--workers", "1", "--no-preflight"])
    frozen = json.load(open(os.path.join(root, "selection.json")))
    assert "opt_tuned" in frozen and "sam_tuned" not in frozen

    del in_process[:]
    monkeypatch.setattr(cli, "_run_subprocess", run)
    assert SRUN.main(["--smoke", "--out-dir", root, "--workers", "1", "--no-preflight"]) == 0
    counts = collections.Counter(in_process)
    assert counts["opt_search"] == 0 and counts["sam_search"] == 7 and counts["headline"] == 12
    assert "its selection (opt_tuned) is frozen" in capsys.readouterr().out

    def study(path):
        sel = json.load(open(os.path.join(path, "selection.json")))
        rows = SP.index_rows(os.path.join(path, "headline", "index.jsonl")).values()
        return (sel["opt_tuned"], sel["sam_tuned"],
                sorted((r["optimizer"], r["sam"], r["seed"], r["test_acc_at_best_val"])
                       for r in rows))

    assert study(root) == study(whole)


def test_a_second_launcher_on_the_same_directory_is_refused(tmp_path, in_process):
    root = str(tmp_path / "res")
    os.makedirs(root)
    with SR.launcher_lock(root):
        with pytest.raises(SystemExit, match="another launcher is running"):
            SRUN.main(["--smoke", "--out-dir", root, "--workers", "1"])
        assert SRUN.main(["--smoke", "--out-dir", root, "--plan"]) == 0      # reading is allowed
    assert in_process == []


def test_failed_check_runs_stop_the_launch_before_any_stage(tmp_path, in_process, monkeypatch):
    def broken(config, **kw):
        in_process.append(os.path.basename(config.out_dir))
        return config.run_id(), 1

    monkeypatch.setattr(cli, "_run_subprocess", broken)
    root = str(tmp_path / "res")
    with pytest.raises(SRUN.Refused, match="the check runs failed, and so did a plain run"):
        SRUN.main(["--smoke", "--out-dir", root, "--workers", "1"])
    assert set(in_process) == {"preflight"}
    assert "refused: supplementary_runs: error: the check runs failed" in open(
        os.path.join(root, "launcher.log")).read()
    # A launch that could not start leaves no design behind for the next one to be held to.
    assert not os.path.exists(os.path.join(root, "design.json"))
    design, stored = SRUN.resolve_design(_args("--smoke", "--opt-trials", "5"), root)
    assert stored is None and design.opt_trials == 5


def test_a_stage_that_cannot_run_ends_the_launch_with_its_reason(tmp_path, in_process,
                                                                 monkeypatch, capsys):
    monkeypatch.setitem(SP.DESIGNS, "smoke",
                        dataclasses.replace(SP.DESIGNS["smoke"], opt_trials=8))   # 16 runs
    monkeypatch.setattr(cli, "_run_subprocess", lambda config, **kw: (config.run_id(), 1))
    root = str(tmp_path / "res")
    argv = ["--smoke", "--out-dir", root, "--workers", "1", "--no-preflight"]
    assert SRUN.main(argv) == SRUN.EXIT_STOPPED == 2
    out = capsys.readouterr().out
    assert ("stopped: no run of 'opt_search' has ever completed, and all 16 runs started in this "
            "pass failed") in out
    assert not os.path.exists(os.path.join(root, "selection.json"))
    assert not os.path.exists(os.path.join(root, "attempts.json"))
    # The same command, with --retry-failed too, stops the same way and charges nothing.
    assert SRUN.main(argv + ["--retry-failed"]) == 2
    assert not os.path.exists(os.path.join(root, "attempts.json"))


def test_an_error_of_the_launcher_itself_stops_the_launch_and_is_kept_in_the_log(
        tmp_path, in_process, monkeypatch, capsys):
    """An error that is no run's (here: while a selection is made) ends the launch with status 2,
    not with the status of a finished study, and the log keeps its traceback. The same command
    continues once the cause is gone."""
    select = SP.select_optimizers

    def broken(*a, **k):
        raise RuntimeError("the selection broke")

    monkeypatch.setattr(SP, "select_optimizers", broken)
    root = str(tmp_path / "res")
    argv = ["--smoke", "--out-dir", root, "--workers", "1", "--no-preflight"]
    assert SRUN.main(argv) == SRUN.EXIT_STOPPED == 2
    assert ("stopped by an error of the launcher itself (RuntimeError: the selection broke)"
            in capsys.readouterr().out)
    kept = open(os.path.join(root, "launcher.log")).read()
    assert "Traceback (most recent call last)" in kept and "the selection broke" in kept
    assert not os.path.exists(os.path.join(root, "selection.json"))

    del in_process[:]
    monkeypatch.setattr(SP, "select_optimizers", select)
    assert SRUN.main(argv) == 0
    assert in_process.count("opt_search") == 0       # its runs were recorded before the error
    assert "study complete" in capsys.readouterr().out


def _fails(monkeypatch, when):
    """Make every run for which ``when(config)`` holds end with exit status 1 and no record."""
    run = cli._run_subprocess
    failed = []

    def fails(config, **kw):
        if when(config):
            failed.append(config.run_id())
            return config.run_id(), 1
        return run(config, **kw)

    monkeypatch.setattr(cli, "_run_subprocess", fails)
    return failed


def test_a_search_run_that_keeps_failing_is_left_out_and_not_run_again(tmp_path, in_process,
                                                                       monkeypatch, capsys):
    """The stage finishes without it, the selection is made among the trials that have every
    seed and frozen, and no relaunch runs the search again, with --retry-failed or without."""
    root = str(tmp_path / "res")
    victim = SP.opt_search_configs(SP.DESIGNS["smoke"], root)[0]
    broken = {"is": True}
    failed = _fails(monkeypatch, lambda c: broken["is"] and c.run_id() == victim.run_id())
    argv = ["--smoke", "--out-dir", root, "--workers", "1", "--no-preflight"]
    assert SRUN.main(argv) == SRUN.EXIT_LEFT_OUT == 1
    out = capsys.readouterr().out
    assert len(failed) == 3                                  # tried three times, then left out
    assert in_process.count("preflight") == 3                # the machine checked after each
    assert "study finished with runs left out" in out and "opt_search 3/4" in out
    assert "1 run(s) of opt_search have no result" in out and "not tried again" in out
    sel = json.load(open(os.path.join(root, "selection.json")))
    assert sel["provenance"]["opt_tuned"]["left_out"] == [victim.run_id()]
    assert sel["provenance"]["opt_tuned"]["notes"] == [
        "mlp/synthetic / adamw: selected among the 1 of 2 trials that have every seed"]
    assert "selection note: mlp/synthetic / adamw" in out
    assert len(SP.index_rows(os.path.join(root, "headline", "index.jsonl"))) == 12

    for extra in ([], ["--retry-failed"]):
        del in_process[:], failed[:]
        assert SRUN.main(argv + extra) == 1
        out = capsys.readouterr().out
        assert in_process == [] and failed == []
        assert "1 run(s) of opt_search have no result" in out
        assert json.load(open(os.path.join(root, "selection.json"))) == sel
    assert "kept those of opt_search, sam_search, whose selection is frozen" in out
    assert SP.Attempts(os.path.join(root, "attempts.json")).given_up(victim)

    # The way back, once the cause is gone: without the frozen selections the searches are
    # completed and selected from again, and the tables hold the runs of the new selections.
    import pandas as pd

    broken["is"] = False
    os.remove(os.path.join(root, "selection.json"))
    del in_process[:]
    assert SRUN.main(argv + ["--retry-failed"]) == 0
    assert in_process.count("opt_search") == 1 and "study complete" in capsys.readouterr().out
    again = json.load(open(os.path.join(root, "selection.json")))
    assert again["provenance"]["opt_tuned"]["left_out"] == []
    assert again["provenance"]["opt_tuned"]["notes"] == []
    head = pd.read_csv(os.path.join(root, "tables", "headline.csv"))
    assert len(head) == 6 and set(head["n_runs"]) == {2} and head["n_missing"].sum() == 0
    assert len(pd.read_csv(os.path.join(root, "tables", "timing.csv"))) == 6


def test_retry_failed_tries_the_runs_that_were_left_out_again(tmp_path, in_process, monkeypatch,
                                                              capsys):
    root = str(tmp_path / "res")
    broken = {"is": True}
    failed = _fails(monkeypatch, lambda c: broken["is"] and c.out_dir.endswith("headline")
                    and (c.optimizer, c.sam, c.seed) == ("sgd", "sam", 1))
    argv = ["--smoke", "--out-dir", root, "--workers", "1", "--no-preflight"]
    assert SRUN.main(argv) == 1
    out = capsys.readouterr().out
    assert len(failed) == 3 and "headline 11/12" in out
    assert "1 run(s) failed 3 times and were left out" in out and "--retry-failed" in out
    assert "‡" in open(os.path.join(root, "tables", "headline.md")).read()

    del in_process[:]
    assert SRUN.main(argv) == 1 and in_process == []         # left out until asked for
    broken["is"] = False
    assert SRUN.main(argv + ["--retry-failed"]) == 0
    assert in_process.count("headline") == 1 and "opt_search" not in in_process
    assert "study complete" in capsys.readouterr().out
    assert "‡" not in open(os.path.join(root, "tables", "headline.md")).read()


def test_a_search_that_lost_too_many_trials_stops_the_study(tmp_path, in_process, monkeypatch,
                                                            capsys):
    root = str(tmp_path / "res")
    broken = {"is": True}
    failed = _fails(monkeypatch, lambda c: broken["is"] and c.out_dir.endswith("opt_search")
                    and c.optimizer == "sgd")
    argv = ["--smoke", "--out-dir", root, "--workers", "1", "--no-preflight"]
    assert SRUN.main(argv) == SRUN.EXIT_STOPPED
    out = capsys.readouterr().out
    assert len(failed) == 6 and "stopped: only 0 of the 2 trials of optimizer 'sgd'" in out
    assert "--retry-failed" in out and not os.path.exists(os.path.join(root, "selection.json"))
    broken["is"] = False
    del in_process[:]
    assert SRUN.main(argv + ["--retry-failed"]) == 0
    assert in_process.count("opt_search") == 2 and in_process.count("headline") == 12


def test_a_signal_ends_the_launcher_even_if_its_last_message_cannot_be_written(monkeypatch):
    handlers, exits = {}, []
    monkeypatch.setattr(SRUN.signal, "signal", lambda sig, fn: handlers.__setitem__(sig, fn))
    monkeypatch.setattr(SRUN.os, "_exit", exits.append)

    def no_log(msg):
        raise OSError(28, "No space left on device")

    SRUN._stop_on_signal(no_log)
    assert set(handlers) == {signal.SIGINT, signal.SIGTERM}
    with pytest.raises(OSError):                       # os._exit, as it really is, never returns
        handlers[signal.SIGTERM](signal.SIGTERM, None)
    assert exits == [128 + signal.SIGTERM]
