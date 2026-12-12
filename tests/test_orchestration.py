"""Tests for orchestration and the CLI: failure handling, selection guards,
GPU and thread scheduling, argument parsing and early validation."""
import json
import os
import sys

import pytest

import hpsearch
from optframework import cli
from optframework import search as SR
from optframework import studies as S
from optframework.config import ExperimentConfig


def _cfg(out_dir, **kw):
    base = dict(sam="erm", optimizer="adamw", model="mlp", dataset="synthetic", seed=0, epochs=1,
                batch_size=64, device="cpu", num_workers=0, augment=False, out_dir=str(out_dir),
                data_root=str(out_dir), optimizer_hparams={"lr": 0.05})
    base.update(kw)
    return ExperimentConfig(**base)


# -- hpsearch: failures stop the run; defaults are refused -------------------------------------
def _fake_runs(monkeypatch, fail_study=None):
    """run_configs stand-in: writes nothing, fails every run of ``fail_study``."""
    calls = []

    def fake(configs, workers=12, gpus=None, runs_per_gpu=1, **kw):
        study = os.path.basename(configs[0].out_dir) if configs else None
        calls.append(study)
        code = 1 if study == fail_study else 0
        return [(c.run_id(), code) for c in configs]

    monkeypatch.setattr(hpsearch, "run_configs", fake)
    return calls


def test_failed_study_stops_before_its_dependents(tmp_path, monkeypatch, capsys):
    calls = _fake_runs(monkeypatch, fail_study="opt_search")
    rc = hpsearch.main(["run", "--preset", "quick", "--device", "cpu", "--out-dir", str(tmp_path),
                        "--no-figures"])
    assert rc == 1
    assert calls == ["lr_sensitivity", "opt_search"]           # nothing built on the failure
    out = capsys.readouterr().out
    assert "stopped after study 'opt_search'" in out and "all studies complete" not in out


def test_keep_going_continues_but_still_reports_failure(tmp_path, monkeypatch, capsys):
    calls = _fake_runs(monkeypatch, fail_study="lr_sensitivity")
    rc = hpsearch.main(["run", "--preset", "quick", "--device", "cpu", "--out-dir", str(tmp_path),
                        "--no-figures", "--keep-going", "--allow-default-hparams"])
    assert rc == 1 and len(calls) == 6                           # every study still ran
    n_lr = len(S.study_lr_sensitivity(S.PRESETS["quick"], "x").configs)
    assert f"with {n_lr} failed run(s) (--keep-going)" in capsys.readouterr().out


def test_headline_refuses_default_hyperparameters(tmp_path, monkeypatch):
    _fake_runs(monkeypatch)
    with pytest.raises(SystemExit, match="no completed 'adamw' runs"):
        hpsearch.main(["run", "--preset", "quick", "--device", "cpu", "--out-dir", str(tmp_path),
                       "--only", "headline", "--no-figures"])


def _trial(study, target, name):
    attr = "optimizer_hparams" if target == "optimizer" else "sam_hparams"
    return next(getattr(c, attr) for c in study.configs if getattr(c, target) == name)


def test_missing_method_in_search_is_refused(tmp_path, monkeypatch):
    """A search index without rows for one method must not run that method at its defaults."""
    _fake_runs(monkeypatch)
    p = S.PRESETS["quick"]
    s_opt = S.study_opt_search(p, S.study_dir(str(tmp_path), "opt_search"))
    base = _trial(s_opt, "optimizer", "adamw")
    s_sam = S.study_sam_search(p, S.study_dir(str(tmp_path), "sam_search"), base)
    # Selections of current trials (a frozen selection that names none is re-selected instead).
    sel = {"preset": "quick", "base_opt_hp": base,
           "opt_tuned": {n: _trial(s_opt, "optimizer", n) for n in ("adamw", "sgd")},  # no soap
           "sam_tuned": {n: _trial(s_sam, "sam", n) for n in ("sam", "asam", "msam", "saf", "mesa")}}
    (tmp_path / "selection.json").write_text(json.dumps(sel))
    with pytest.raises(SystemExit, match="optimizer hyperparameters for soap"):
        hpsearch.main(["run", "--preset", "quick", "--device", "cpu", "--out-dir", str(tmp_path),
                       "--only", "headline", "--no-figures"])
    rc = hpsearch.main(["run", "--preset", "quick", "--device", "cpu", "--out-dir", str(tmp_path),
                        "--only", "headline", "--no-figures", "--allow-default-hparams"])
    assert rc == 0


# -- selections record their preset ------------------------------------------------------------
def test_selection_from_another_preset_is_refused(tmp_path):
    (tmp_path / "selection.json").write_text(json.dumps({"preset": "llm-smoke", "base_opt_hp": {}}))
    with pytest.raises(SystemExit, match="preset 'llm-smoke', not 'quick'"):
        hpsearch._load_selection(str(tmp_path), S.PRESETS["quick"])


def test_legacy_selection_is_accepted_with_a_note(tmp_path, capsys):
    (tmp_path / "selection.json").write_text(json.dumps({"base_opt_hp": {"lr": 1.0}}))
    assert hpsearch._load_selection(str(tmp_path), S.PRESETS["quick"]) == {"base_opt_hp": {"lr": 1.0}}
    assert "predates" in capsys.readouterr().out


def test_persisted_selection_records_preset_and_source(tmp_path, monkeypatch):
    study = S.Study("opt_search", "x", [_cfg(tmp_path / "opt_search")],
                    out_dir=str(tmp_path / "opt_search"))
    monkeypatch.setattr(hpsearch, "_study_complete", lambda s: True)
    hpsearch._persist_selection(str(tmp_path), "base_opt_hp", {"lr": 1e-3}, study,
                                S.PRESETS["quick"])
    sel = json.loads((tmp_path / "selection.json").read_text())
    assert sel["preset"] == "quick" and sel["provenance"]["base_opt_hp"]["study"] == "opt_search"


# -- dry runs write nothing; --only is checked; default out-dir ------------------------------------
def test_dry_run_creates_no_directory(tmp_path):
    out = tmp_path / "out"
    assert hpsearch.main(["run", "--preset", "quick", "--device", "cpu", "--out-dir", str(out),
                          "--dry-run"]) == 0
    assert not out.exists()


def test_only_rejects_unknown_studies(tmp_path):
    with pytest.raises(SystemExit, match="no such study"):
        hpsearch.main(["plan", "--preset", "quick", "--only", "headlines"])


def test_default_out_dir_is_not_the_committed_results(monkeypatch):
    seen = {}
    monkeypatch.setattr(hpsearch, "cmd_plan", lambda a: seen.setdefault("out", a.out_dir) and 0)
    hpsearch.main(["plan", "--preset", "llm-h100"])
    assert os.path.normpath(seen["out"]) == os.path.normpath("./runs/llm-h100")
    assert ExperimentConfig().out_dir == "./runs"


def test_figures_and_tables_take_only_preset_and_out_dir():
    with pytest.raises(SystemExit):
        hpsearch.main(["tables", "--workers", "4"])


# -- throughput counts only the runs executed now ------------------------------------------------
def test_throughput_ignores_resumed_runs(tmp_path, monkeypatch, capsys):
    configs = [_cfg(tmp_path, seed=s, epochs=10) for s in range(4)]
    study = S.Study("lr_sensitivity", "x", configs, out_dir=str(tmp_path))
    monkeypatch.setattr(hpsearch, "run_configs",
                        lambda cfgs, **kw: [(cfgs[0].run_id(), 0)])        # 3 of 4 resumed
    times = iter([100.0, 110.0])
    monkeypatch.setattr(hpsearch.time, "time", lambda: next(times))

    class A:
        workers, dry_run, keep_going = 1, False, False

    hpsearch._run_study(study, A, S.PRESETS["quick"], None)
    assert "1.00 run-epochs/s" in capsys.readouterr().out             # 10 epochs in 10 s, not 40


# -- GPU and thread scheduling -----------------------------------------------------------------
def test_language_runs_one_per_gpu_vision_shares(monkeypatch):
    assert hpsearch._runs_per_gpu(S.PRESETS["llm-h100"], 12, [0]) == 1        # single-GPU host
    assert hpsearch._concurrency(S.PRESETS["llm-h100"], 12, [0]) == 1
    assert hpsearch._runs_per_gpu(S.PRESETS["publication"], 12, [0, 1, 2, 3]) == 3
    assert hpsearch._concurrency(S.PRESETS["publication"], 12, [0, 1, 2, 3]) == 12


def test_run_configs_pins_runs_to_gpu_slots(tmp_path, monkeypatch):
    import threading
    import time

    seen, active, peak, lock = [], [0], [0], threading.Lock()

    def fake(cfg, gpu=None, threads=None):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
            seen.append(gpu)
        time.sleep(0.05)
        with lock:
            active[0] -= 1
        return cfg.run_id(), 0

    monkeypatch.setattr(cli, "_run_subprocess", fake)
    configs = [_cfg(tmp_path, seed=s) for s in range(12)]
    SR.run_configs(configs, workers=12, gpus=[0, 1], runs_per_gpu=2, resume=False, progress=False)
    assert peak[0] <= 4 and sorted(set(seen)) == [0, 1]
    assert seen.count(0) == seen.count(1) == 6


def test_cpu_runs_split_the_cores(monkeypatch, tmp_path):
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    cpu = [_cfg(tmp_path)]
    assert SR._threads_per_run(cpu, 4) == 4
    assert SR._threads_per_run(cpu, 1) is None
    assert SR._threads_per_run([_cfg(tmp_path, device="cuda")], 4) is None
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    assert SR._threads_per_run(cpu, 4) is None                       # the caller's setting wins


def test_child_sees_the_physical_gpu_of_an_inherited_allocation(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    assert cli._physical_gpu(0) == "2" and cli._physical_gpu(1) == "3"
    with pytest.raises(ValueError):
        cli._physical_gpu(2)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert cli._physical_gpu(1) == "1"


def test_subprocess_env_carries_pinning_and_threads(tmp_path, monkeypatch):
    seen = {}

    def fake_call(cmd, env, limit, stdout=None):
        seen.update(env)
        return 0

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,7")
    monkeypatch.setattr(cli, "_call", fake_call)
    rid, rc = cli._run_subprocess(_cfg(tmp_path), gpu=1, threads=3)
    assert rc == 0 and seen["CUDA_VISIBLE_DEVICES"] == "7" and seen["OMP_NUM_THREADS"] == "3"


# -- run_configs' failure path -------------------------------------------------------------------
def test_run_configs_reports_failures_and_timeouts(tmp_path, monkeypatch):
    real = cli._call
    monkeypatch.setattr(cli, "_call", lambda *a, **k: 3)
    out = SR.run_configs([_cfg(tmp_path)], workers=1, resume=False, progress=False)
    assert out[0][1] == 3

    # A run that reaches its time limit is killed and reported as 124.
    limits = []

    def never_ends(cmd, env, limit, stdout=None):
        limits.append(limit)
        return real([sys.executable, "-c", "import time; time.sleep(120)"], env, 0.5, stdout)

    monkeypatch.setattr(cli, "_call", never_ends)
    out = SR.run_configs([_cfg(tmp_path, seed=1)], workers=1, resume=False, progress=False)
    assert out[0][1] == 124 and limits == [cli._RUN_TIMEOUT_S]


def test_run_py_returns_nonzero_when_a_run_fails(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(SR, "run_configs", lambda configs, **kw: [(c.run_id(), 1) for c in configs])
    rc = cli.main(["--model", "mlp", "--dataset", "synthetic", "--seeds", "0,1", "--epochs", "1",
                   "--device", "cpu", "--out-dir", str(tmp_path)])
    assert rc == 1 and "FAILED" in capsys.readouterr().out


# -- run.py argument parsing and early validation ------------------------------------------------
@pytest.mark.parametrize("argv, msg", [
    (["--sam-hparam", "rho"], "expected key=value"),
    (["--sam-hparam", "rho=nan"], "not a finite number"),
    (["--opt-hparam", "lr=inf"], "not a finite number"),
    (["--sam", "gsam"], "invalid choice"),
    (["--opt-hparam", "momentum=0.9"], "does not take hyperparameter"),
    (["--sam", "erm", "--rho", "0.05"], "'erm' does not take"),
    (["--model", "gpt3"], "Unknown model"),
    (["--model", "gpt2", "--dataset", "cifar10"], "language model and cannot train"),
])
def test_bad_arguments_fail_before_anything_runs(argv, msg, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(SR, "run_configs", lambda *a, **k: pytest.fail("launched"))
    with pytest.raises(SystemExit) as e:
        cli.main(argv + ["--device", "cpu", "--out-dir", str(tmp_path)])
    assert e.value.code == 2 and msg in capsys.readouterr().err


def test_boolean_flags_have_both_forms():
    assert cli.parse_args([]).augment is True and cli.parse_args(["--no-augment"]).augment is False
    assert cli.parse_args(["--no-download"]).download is False
    assert cli.parse_args(["--no-sharpness"]).log_sharpness is False
    assert cli.parse_args(["--log-sharpness"]).log_sharpness is True
    assert cli.parse_args(["--opt-hparam", "betas=0.9,0.99"]).opt_hparam == [("betas", [0.9, 0.99])]


# -- short searches only sample start epochs they reach -------------------------------------------
def test_short_language_searches_drop_unreached_kl_start_epochs():
    p = S.PRESETS["llm"]                                        # 2 search epochs
    space = S.searched_space(p, "sam", "mesa")
    assert dict((q.name, q.choices) for q in space.params if q.kind == "choice")[
        "kl_start_epoch"] == (0, 1)
    assert all(c.sam_hparams["kl_start_epoch"] < p.epochs_search
               for c in S.study_sam_search(p, "x", {"lr": 1e-4}).configs if c.sam == "mesa")
    h100 = S.PRESETS["llm-h100"]                                # the published search: unchanged
    a = S.space_for("sam", "mesa", "lm").sobol(6)
    b = S.searched_space(h100, "sam", "mesa").sobol(6)
    assert a == b


# -- hpsearch end to end on a tiny preset --------------------------------------------------------
def test_hpsearch_runs_freezes_tabulates_and_resumes(tmp_path, monkeypatch, capsys):
    from optframework import analysis as A

    tiny = S.Preset(
        name="tiny-test", optimizers=("adamw", "sgd"), sams=("erm", "sam"), rho_variants=("sam",),
        primary_model="mlp", primary_dataset="synthetic", primary_optimizer="adamw",
        headline_models=("mlp",), headline_datasets=("synthetic",),
        grid_lr=2, grid_rho=2, interaction_n=2, sobol_budget=2,
        seeds_search=(0,), seeds_final=(0, 1), seeds_interaction=(0,),
        epochs_search=1, epochs_final=1, sharpness_on_headline=False, hessian_on_headline=False,
        common=dict(batch_size=64, val_batch_size=128, val_fraction=0.1, augment=False,
                    num_workers=0, device="cpu", data_root=str(tmp_path / "data"), download=False))
    monkeypatch.setitem(S.PRESETS, "tiny-test", tiny)
    out = tmp_path / "out"
    argv = ["run", "--preset", "tiny-test", "--device", "cpu", "--workers", "4", "--out-dir",
            str(out)]
    assert hpsearch.main(argv) == 0
    sel = json.loads((out / "selection.json").read_text())
    assert sel["preset"] == "tiny-test" and set(sel["opt_tuned"]) == {"adamw", "sgd"}
    assert set(sel["provenance"]) == {"base_opt_hp", "opt_tuned", "sam_tuned"}
    counts = {d: sum(1 for _ in open(out / d / "index.jsonl"))
              for d in ("lr_sensitivity", "opt_search", "interaction", "rho_sensitivity",
                        "sam_search", "headline")}
    assert counts == {"lr_sensitivity": 4, "opt_search": 4, "interaction": 4,
                      "rho_sensitivity": 3, "sam_search": 3, "headline": 8}
    # the tables are the analysis' numbers
    best = A.select_best(A.load(str(out / "headline" / "index.jsonl")))
    table = A.rank_table(best, "sam", ["model", "dataset", "optimizer"], "test_acc_at_best_val")
    ranks = {(r["kind"], r["name"]): r for r in
             __import__("csv").DictReader(open(out / "tables" / "rankings.csv"))}
    for name, (mr, lo, hi, n) in table.items():
        assert float(ranks[("sam", name)]["mean_rank"]) == round(mr, 3)
        assert float(ranks[("sam", name)]["rank_ci_lo"]) == round(lo, 3)
    assert "n_runs" in (out / "tables" / "headline_tuned.csv").read_text().splitlines()[0]
    assert list((out / "figures").glob("headline__headline_heatmap*.png"))
    capsys.readouterr()
    assert hpsearch.main(argv + ["--no-figures"]) == 0           # a second run trains nothing
    text = capsys.readouterr().out
    assert text.count("nothing to run") == 6
