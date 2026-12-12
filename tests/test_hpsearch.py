"""Tests for the hpsearch driver: preset narrowing, the seed-supplement shortcut, and the resume
and selection bookkeeping (re-selecting a method whose search space changed)."""
import argparse
import dataclasses
import json
import os

import pytest

import hpsearch
from optframework import studies as S

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _ns(**kw):
    base = dict(device=None, download=False, models=None, optimizers=None, sams=None, seeds=None)
    base.update(kw)
    return argparse.Namespace(**base)


def test_overrides_copy_the_preset():
    before = repr(S.PRESETS["llm-h100"])
    p = hpsearch._apply_overrides(S.PRESETS["llm-h100"],
                                  _ns(device="cpu", download=True, models="gpt2",
                                      optimizers="sgd", sams="erm,mesa", seeds="7,7,3"))
    assert repr(S.PRESETS["llm-h100"]) == before          # the shared preset is untouched
    assert p.headline_models == ("gpt2",)
    assert p.optimizers == ("sgd",)
    assert p.sams == ("erm", "mesa")
    assert p.rho_variants == ()                            # no rho variant left in --sams
    assert p.seeds_final == (7, 3)                         # de-duplicated, order kept
    assert p.common["device"] == "cpu" and p.common["download"] is True


def test_filters_keep_the_preset_order():
    p = hpsearch._apply_overrides(S.PRESETS["llm-h100"], _ns(sams="mesa,erm,sam"))
    assert p.sams == ("erm", "sam", "mesa")
    assert p.rho_variants == ("sam",)


@pytest.mark.parametrize("kw, msg", [
    (dict(models="gpt2-xl"), "--models gpt2-xl not in preset"),
    (dict(optimizers="adamw,lion"), "--optimizers lion not in preset"),
    (dict(sams="saf"), "--sams saf not in preset"),         # SAF is not in the language matrix
    (dict(seeds="a"), "--seeds expects comma-separated integers"),
    (dict(seeds="-1"), "--seeds must be non-negative"),
])
def test_filters_reject_values_outside_the_preset(kw, msg):
    with pytest.raises(SystemExit) as e:
        hpsearch._apply_overrides(S.PRESETS["llm-h100"], _ns(**kw))
    assert msg in str(e.value)


def test_narrowed_headline_is_a_subset_of_the_full_headline():
    sel = {"opt_tuned": {"adamw": {"lr": 1e-4}, "kl-shampoo": {"lr": 3e-4}},
           "sam_tuned": {"sam": {"rho": 0.01}}}
    full = S.PRESETS["llm-h100"]
    narrow = hpsearch._apply_overrides(full, _ns(models="gpt2-large",
                                                 optimizers="adamw,kl-shampoo",
                                                 sams="erm,sam", seeds="1,2"))
    a = S.study_headline(full, "out/headline", sel["opt_tuned"], sel["sam_tuned"])
    b = S.study_headline(narrow, "out/headline", sel["opt_tuned"], sel["sam_tuned"])
    assert len(b.configs) == 1 * 2 * 2 * 2
    assert {c.run_id() for c in b.configs} <= {c.run_id() for c in a.configs}


def test_seed_supplement_wrapper_runs_the_restricted_headline(monkeypatch):
    import run_seed_supplement

    seen = {}
    monkeypatch.setattr(hpsearch, "main", lambda argv: seen.setdefault("argv", argv) and 0)
    run_seed_supplement.main(["--dry", "--gpus", "0"])
    assert seen["argv"] == run_seed_supplement.SUPPLEMENT_ARGS + ["--dry-run", "--gpus", "0"]
    assert seen["argv"][:5] == ["run", "--preset", "llm-h100", "--out-dir", "./results_llm_h100"]


def test_seed_supplement_help_does_not_start_anything(monkeypatch, capsys):
    import run_seed_supplement

    monkeypatch.setattr(hpsearch, "main", lambda argv: pytest.fail("help started a run"))
    assert run_seed_supplement.main(["--help"]) == 0
    assert "seed supplement" in capsys.readouterr().out.lower()


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "results_llm_h100", "selection.json")),
                    reason="committed language results not present")
def test_committed_seed_supplement_is_recognised_as_complete(monkeypatch):
    """The restricted command builds exactly the 20 committed supplement runs."""
    monkeypatch.chdir(ROOT)
    with open(os.path.join("results_llm_h100", "selection.json")) as f:
        sel = json.load(f)
    preset = hpsearch._apply_overrides(
        S.PRESETS["llm-h100"],
        _ns(device="cuda", models="gpt2-large", optimizers="adamw,kl-shampoo",
            sams="erm,sam,asam,msam,mesa", seeds="3,4"))
    study = S.study_headline(preset, "./results_llm_h100/headline",
                             sel["opt_tuned"], sel["sam_tuned"])
    assert len(study.configs) == 20
    with open(os.path.join("results_llm_h100", "headline", "index.jsonl")) as f:
        done = {json.loads(line)["run_id"] for line in f}
    assert all(c.run_id() in done for c in study.configs)


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "results_rho_tuned", "index.jsonl")),
                    reason="committed larger-radius language runs not present")
def test_committed_larger_radius_runs_are_recognised_as_complete(monkeypatch):
    """run_rho_tuned.py plans the 18 committed larger-radius runs and would run none of them."""
    import run_rho_tuned
    from optframework.search import CompletedRuns

    monkeypatch.chdir(ROOT)
    cfgs, opt_hp = run_rho_tuned.plan()
    assert len(cfgs) == 18
    assert {(c.sam, c.sam_hparams["rho"]) for c in cfgs} == {("sam", 0.2), ("asam", 0.8)}
    assert {(c.model, c.seed) for c in cfgs} == {(m, s) for m in ("gpt2", "gpt2-medium", "gpt2-large")
                                                 for s in (0, 1, 2)}
    assert all(c.optimizer == "adamw" and c.optimizer_hparams == opt_hp for c in cfgs)
    # A directory of its own: an index under results_llm_h100/ would count into the study's totals.
    assert {c.out_dir for c in cfgs} == {"./results_rho_tuned"}
    done = CompletedRuns(cfgs)
    assert all(c in done for c in cfgs)


def _write_index(study_dir, rows):
    os.makedirs(study_dir, exist_ok=True)
    with open(os.path.join(study_dir, "index.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    for r in rows:                                         # the per-run files a real run leaves
        for ext in (".json", ".jsonl"):
            open(os.path.join(study_dir, r["run_id"] + ext), "w").close()


def _row(cfg, target, val_acc):
    hp = cfg.optimizer_hparams if target == "optimizer" else cfg.sam_hparams
    return dict(run_id=cfg.run_id(), sam=cfg.sam, optimizer=cfg.optimizer, model=cfg.model,
                dataset=cfg.dataset, seed=cfg.seed, best_val_acc=val_acc,
                test_acc_at_best_val=val_acc, **{f"{target}.{k}": v for k, v in hp.items()})


def _read(path):
    with open(path) as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def test_study_dir_joins_with_forward_slashes():
    # The out_dir is hashed into every run_id; a backslash would make finished runs look new.
    assert S.study_dir("./results_llm_h100", "headline") == "./results_llm_h100/headline"
    assert S.study_dir(".\\results_llm_h100", "headline") == "./results_llm_h100/headline"


def test_is_current_tolerates_round_trip_noise_but_not_a_new_space(tmp_path):
    study = S.study_opt_search(S.PRESETS["quick"], S.study_dir(str(tmp_path), "opt_search"))
    trial = next(c.optimizer_hparams for c in study.configs if c.optimizer == "sgd")
    noisy = {k: (v * (1 + 1e-13) if isinstance(v, float) else v) for k, v in trial.items()}
    assert hpsearch._is_current(noisy, study, "optimizer", "sgd", "vision")
    assert not hpsearch._is_current({**trial, "lr": trial["lr"] * 1.5}, study, "optimizer", "sgd",
                             "vision")
    assert not hpsearch._is_current(None, study, "optimizer", "sgd", "vision")


def test_reconcile_reselects_a_stale_method_from_its_current_trials_only(tmp_path):
    out = str(tmp_path)
    study = S.study_opt_search(S.PRESETS["quick"], S.study_dir(out, "opt_search"))
    sgd = [c for c in study.configs if c.optimizer == "sgd"]
    adamw = [c for c in study.configs if c.optimizer == "adamw"]
    # An old SGD trial from a superseded space, with a better validation score than any current
    # one: it must neither win nor stay in the index.
    old_hp = {"lr": 0.5, "momentum": 0.9, "weight_decay": 0.01}
    old = dict(_row(sgd[0], "optimizer", 0.99), run_id="old-sgd-trial",
               **{f"optimizer.{k}": v for k, v in old_hp.items()})
    rows = [old] + [_row(c, "optimizer", 0.50 + 0.01 * i) for i, c in enumerate(sgd)] \
        + [_row(c, "optimizer", 0.40) for c in adamw]
    _write_index(study.out_dir, rows)
    headline_dir = S.study_dir(out, "headline")
    _write_index(headline_dir, [
        dict(run_id="old-sgd-headline", sam="erm", optimizer="sgd",
             **{f"optimizer.{k}": v for k, v in old_hp.items()}),
        dict(run_id="adamw-headline", sam="erm", optimizer="adamw", **{"optimizer.lr": 1e-3})])
    adamw_hp = adamw[0].optimizer_hparams
    sel = {"opt_tuned": {"sgd": old_hp, "adamw": adamw_hp}}
    with open(os.path.join(out, "selection.json"), "w") as f:
        json.dump(sel, f)

    # A dry run shows the selection a real run would make, and moves and writes nothing.
    best = max(range(len(sgd)), key=lambda i: 0.50 + 0.01 * i)
    dry = hpsearch._reconcile(out, sel, "opt_tuned", study, "optimizer", ["sgd", "adamw"],
                              "vision", dry=True)
    assert hpsearch._same_value(dry["sgd"], sgd[best].optimizer_hparams)
    assert dry["adamw"] == adamw_hp
    assert len(_read(os.path.join(study.out_dir, "index.jsonl"))) == len(rows)
    assert "superseded" not in json.load(open(os.path.join(out, "selection.json")))

    # A narrowed run never freezes a selection, so it refuses to re-select one.
    with pytest.raises(SystemExit, match="narrowed"):
        hpsearch._reconcile(out, sel, "opt_tuned", study, "optimizer", ["sgd"], "vision",
                            dry=False, persist=False)

    tuned = hpsearch._reconcile(out, sel, "opt_tuned", study, "optimizer", ["sgd", "adamw"],
                                "vision", dry=False)
    assert hpsearch._same_value(tuned["sgd"], sgd[best].optimizer_hparams)  # a current trial won
    assert tuned["adamw"] == adamw_hp                                # still current: untouched
    kept = {r["run_id"] for r in _read(os.path.join(study.out_dir, "index.jsonl"))}
    assert "old-sgd-trial" not in kept and len(kept) == len(rows) - 1
    assert {r["run_id"] for r in _read(os.path.join(headline_dir, "index.jsonl"))} \
        == {"adamw-headline"}
    sup = S.study_dir(S.study_dir(out, "superseded"), "opt_search")
    assert [r["run_id"] for r in _read(os.path.join(sup, "index.jsonl"))] == ["old-sgd-trial"]
    assert os.path.exists(os.path.join(sup, "old-sgd-trial.json"))
    assert not os.path.exists(os.path.join(study.out_dir, "old-sgd-trial.json"))
    saved = json.load(open(os.path.join(out, "selection.json")))
    assert saved["opt_tuned"]["sgd"] == tuned["sgd"]
    assert saved["superseded"][0]["superseded"] == old_hp
    assert saved["superseded"][0]["moved"] == {"opt_search": 1, "headline": 1}


def test_supersede_can_be_repeated_after_an_interruption(tmp_path):
    out = str(tmp_path)
    d = S.study_dir(out, "headline")
    _write_index(d, [dict(run_id="a", optimizer="sgd"), dict(run_id="b", optimizer="adamw")])
    match = lambda r: r["optimizer"] == "sgd"  # noqa: E731
    assert hpsearch._supersede(out, d, match, dry=True) == 1
    assert hpsearch._supersede(out, d, match) == 1
    assert hpsearch._supersede(out, d, match) == 0               # nothing left to move
    sup = os.path.join(S.study_dir(S.study_dir(out, "superseded"), "headline"), "index.jsonl")
    assert [r["run_id"] for r in _read(sup)] == ["a"]


def test_reconcile_keeps_a_current_trial_recorded_under_another_run_id(tmp_path):
    """Current trials are matched by experiment, as the resume matches them: one recorded under
    another run id (another --out-dir spelling) is neither superseded nor left out."""
    out = str(tmp_path)
    study = S.study_opt_search(S.PRESETS["quick"], S.study_dir(out, "opt_search"))
    sgd = [c for c in study.configs if c.optimizer == "sgd"]
    respelled = dataclasses.replace(sgd[0], out_dir=sgd[0].out_dir + "/")
    assert respelled.run_id() != sgd[0].run_id()
    rows = [dict(_row(c, "optimizer", 0.5), run_id=respelled.run_id()) if c is sgd[0]
            else _row(c, "optimizer", 0.4) for c in sgd]
    rows.append(dict(_row(sgd[0], "optimizer", 0.3), run_id="old-sgd-trial", **{
        "optimizer.lr": 0.5, "optimizer.momentum": 0.9, "optimizer.weight_decay": 0.01}))
    _write_index(study.out_dir, rows)
    with open(os.path.join(study.out_dir, respelled.run_id() + ".json"), "w") as f:
        json.dump({"config": respelled.to_dict()}, f)       # the record the identity is read from
    sel = {"opt_tuned": {"sgd": {"lr": 0.5, "momentum": 0.9, "weight_decay": 0.01}}}
    tuned = hpsearch._reconcile(out, sel, "opt_tuned", study, "optimizer", ["sgd"], "vision",
                                dry=False)
    assert hpsearch._same_value(tuned["sgd"], sgd[0].optimizer_hparams)    # the best current trial
    kept = {r["run_id"] for r in _read(os.path.join(study.out_dir, "index.jsonl"))}
    assert respelled.run_id() in kept and "old-sgd-trial" not in kept


def _study_args(**kw):
    base = dict(workers=1, dry_run=False, keep_going=False, allow_recompute=False, models=None,
                optimizers=None, sams=None, seeds=None)
    base.update(kw)
    return argparse.Namespace(**base)


def test_a_study_whose_runs_match_none_of_the_plan_is_refused(tmp_path, monkeypatch, capsys):
    """Recorded runs of which not one is planned were made with other settings; adding a second
    experiment to their index needs --allow-recompute. A narrowed run may plan only new runs."""
    study = S.study_lr_sensitivity(S.PRESETS["quick"], S.study_dir(str(tmp_path), "lr_sensitivity"))
    _write_index(study.out_dir, [dict(run_id="made-with-other-settings", sam="erm",
                                      optimizer="adamw")])
    ran = []
    monkeypatch.setattr(hpsearch, "run_configs", lambda cfgs, **kw: ran.append(len(cfgs)) or [])
    with pytest.raises(SystemExit, match="allow-recompute"):
        hpsearch._run_study(study, _study_args(), S.PRESETS["quick"], None)
    assert hpsearch._run_study(study, _study_args(dry_run=True), S.PRESETS["quick"], None) == []
    assert "none of them planned here" in capsys.readouterr().out and not ran
    hpsearch._run_study(study, _study_args(allow_recompute=True), S.PRESETS["quick"], None)
    hpsearch._run_study(study, _study_args(seeds="3"), S.PRESETS["quick"], None)
    assert ran == [len(study.configs)] * 2


def test_dry_run_lists_what_would_run(tmp_path, capsys):
    study = S.study_opt_search(S.PRESETS["quick"], S.study_dir(str(tmp_path), "opt_search"))
    done = study.configs[0]
    _write_index(study.out_dir, [_row(done, "optimizer", 0.5)])
    hpsearch._run_study(study, _study_args(dry_run=True), S.PRESETS["quick"], None)
    out = capsys.readouterr().out
    assert f"{len(study.configs)} runs, 1 already complete, {len(study.configs) - 1} to run" in out
    assert "to run: adamw x erm:" in out
