"""Tests for the experimental plan: study construction, the selection bridge and estimates."""
import json

from optframework import studies as S


def test_presets_exist_and_cover_methods():
    assert {"quick", "medium", "publication"} <= set(S.PRESETS)
    pub = S.PRESETS["publication"]
    assert set(pub.sams) == {"erm", "sam", "asam", "looksam", "msam", "saf", "mesa"}
    assert set(pub.optimizers) == {"adamw", "sgd", "soap", "kl-soap", "kl-shampoo"}


def test_build_plan_has_all_studies_with_configs(tmp_path):
    plan = S.build_plan(S.PRESETS["quick"], str(tmp_path))
    names = [s.name for s in plan]
    assert names == ["lr_sensitivity", "opt_search", "interaction",
                     "rho_sensitivity", "sam_search", "headline"]
    for s in plan:
        assert len(s.configs) > 0
        assert s.out_dir.endswith(s.name)
        assert s.figures                                  # every study maps to >=1 figure


def test_lr_sensitivity_configs_are_erm_with_lr_grid(tmp_path):
    p = S.PRESETS["quick"]
    study = S.study_lr_sensitivity(p, str(tmp_path))
    assert all(c.sam == "erm" for c in study.configs)
    assert all("lr" in c.optimizer_hparams for c in study.configs)
    # grid_lr points per optimizer x seeds
    per_opt = len(p.optimizers) * p.grid_lr * len(p.seeds_search)
    assert len(study.configs) == per_opt


def test_sam_search_uses_primary_optimizer_and_routes_hparams(tmp_path):
    p = S.PRESETS["quick"]
    study = S.study_sam_search(p, str(tmp_path), base_opt_hp={"lr": 0.003})
    assert all(c.optimizer == p.primary_optimizer for c in study.configs)
    assert all(c.optimizer_hparams.get("lr") == 0.003 for c in study.configs)
    sam_cfgs = [c for c in study.configs if c.sam == "sam"]
    assert sam_cfgs and all("rho" in c.sam_hparams for c in sam_cfgs)


def test_headline_applies_tuned_hparams(tmp_path):
    p = S.PRESETS["quick"]
    opt_tuned = {"adamw": {"lr": 0.005}, "soap": {"lr": 0.01}}
    sam_tuned = {"sam": {"rho": 0.123}, "mesa": {"reinforce": 0.4}}
    study = S.study_headline(p, str(tmp_path), opt_tuned, sam_tuned)
    sam_adamw = [c for c in study.configs if c.sam == "sam" and c.optimizer == "adamw"]
    assert sam_adamw
    c = sam_adamw[0]
    assert c.sam_hparams.get("rho") == 0.123 and c.optimizer_hparams.get("lr") == 0.005
    assert c.log_sharpness == p.sharpness_on_headline


def test_select_tuned_picks_validation_winner(tmp_path):
    p = tmp_path / "index.jsonl"
    rows = []
    # adamw: lr=0.01 has the best validation; lr=0.1 has a higher *test* (must be ignored).
    for seed in (0, 1):
        rows.append(dict(sam="erm", optimizer="adamw", model="cnn", dataset="cifar10", seed=seed,
                         **{"optimizer.lr": 0.01}, best_val_acc=0.85, test_acc_at_best_val=0.60))
        rows.append(dict(sam="erm", optimizer="adamw", model="cnn", dataset="cifar10", seed=seed,
                         **{"optimizer.lr": 0.1}, best_val_acc=0.70, test_acc_at_best_val=0.80))
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tuned = S.select_tuned(str(p), "optimizer", ["adamw"])
    assert tuned["adamw"]["lr"] == 0.01                   # selected on validation, not test


def test_select_tuned_coerces_integer_hparams(tmp_path):
    """Reading the index back through pandas promotes int columns to float; SAF's lookback must
    come back a real int (it indexes a tensor by lookback+1). Regression guard."""
    from optframework.search import SAM_SPACES

    p = tmp_path / "index.jsonl"
    rows = []
    # A real Sobol sample varies every SAF dimension, exactly as the search does.
    for i, hp in enumerate(SAM_SPACES["saf"].sobol(8, seed=0)):
        for seed in (0, 1):
            rows.append(dict(sam="saf", optimizer="adamw", model="cnn", dataset="cifar10",
                             seed=seed, best_val_acc=0.6 + 0.01 * i, test_acc_at_best_val=0.6,
                             **{f"sam.{k}": float(v) if isinstance(v, int) else v
                                for k, v in hp.items()}))
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tuned = S.select_tuned(str(p), "sam", ["saf"])
    assert isinstance(tuned["saf"]["lookback"], int)       # integer choice, restored to int
    assert isinstance(tuned["saf"]["kl_start_epoch"], int)
    assert isinstance(tuned["saf"]["reinforce"], float)    # genuinely continuous, stays float


def test_estimate_and_summary_are_positive(tmp_path):
    plan = S.build_plan(S.PRESETS["quick"], str(tmp_path))
    summary = S.summarize_plan(plan, workers=12)
    assert summary["total_runs"] > 0 and summary["total_seconds"] > 0
    assert len(summary["rows"]) == len(plan)
    assert all(r["est_seconds"] >= 0 for r in summary["rows"])
