"""Tests for the study driver's resume and selection bookkeeping (hpsearch.py)."""
import json
import os

import hpsearch as H
from optframework import studies as S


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
    assert H._is_current(noisy, study, "optimizer", "sgd", "vision")
    assert not H._is_current({**trial, "lr": trial["lr"] * 1.5}, study, "optimizer", "sgd",
                             "vision")
    assert not H._is_current(None, study, "optimizer", "sgd", "vision")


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

    # A dry run reports and touches nothing; the stale method is left out of the selection.
    dry = H._reconcile(out, sel, "opt_tuned", study, "optimizer", ["sgd", "adamw"], "vision",
                       dry=True)
    assert "sgd" not in dry and dry["adamw"] == adamw_hp
    assert len(_read(os.path.join(study.out_dir, "index.jsonl"))) == len(rows)

    tuned = H._reconcile(out, sel, "opt_tuned", study, "optimizer", ["sgd", "adamw"], "vision",
                         dry=False)
    best = max(range(len(sgd)), key=lambda i: 0.50 + 0.01 * i)
    assert H._same_value(tuned["sgd"], sgd[best].optimizer_hparams)  # a current trial won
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
    assert H._supersede(out, d, match, dry=True) == 1
    assert H._supersede(out, d, match) == 1
    assert H._supersede(out, d, match) == 0               # nothing left to move
    sup = os.path.join(S.study_dir(S.study_dir(out, "superseded"), "headline"), "index.jsonl")
    assert [r["run_id"] for r in _read(sup)] == ["a"]
