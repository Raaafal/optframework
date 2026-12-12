"""Tests for the language-model (GPT-2 fine-tuning) path: model, data, training, search, studies.

Everything here uses the tiny ``gpt2-test`` config (a random-init 2-layer GPT, no download) and the
offline synthetic token stream, so the whole LM stack is exercised on CPU in seconds with no
network access -- exactly as the vision tests run on the synthetic image dataset.
"""
import json
import math
import os

import pytest
import torch

torch.set_num_threads(1)  # tiny CPU ops: avoid thread oversubscription (and contention in CI)

from optframework import studies as S
from optframework import text_data as TD
from optframework.config import ExperimentConfig
from optframework.data import build_dataloaders
from optframework.gpt import build_lm_model, list_lm_models
from optframework.search import LM_OPT_SPACES, LM_SAM_SPACES, space_for
from optframework.train import _LMLoss, run_experiment


def _tiny_cfg(out_dir, sam="erm", optimizer="adamw", epochs=1, **kw):
    base = dict(sam=sam, optimizer=optimizer, model="gpt2-test", dataset="lm-synthetic",
                seed=0, epochs=epochs, batch_size=4, val_batch_size=8, val_fraction=0.0,
                num_workers=0, device="cpu", download=False, augment=False,
                block_size=32, max_train_blocks=24, max_eval_blocks=8, pretrained=False,
                out_dir=str(out_dir))
    base.update(kw)
    return ExperimentConfig(**base)


# -- model ---------------------------------------------------------------------------------------
def test_gpt_returns_flattened_logits():
    m = build_lm_model("gpt2-test", vocab_size=256, block_size=32, pretrained=False)
    out = m(torch.randint(0, 256, (3, 32)))
    assert out.shape == (3 * 32, 256)  # (B*T, vocab): each token position is one "sample"


def test_lm_models_registry():
    names = list_lm_models()
    assert "gpt2-medium" in names and "gpt2" in names and "gpt2-test" in names


# -- data ----------------------------------------------------------------------------------------
def test_synthetic_lm_loader_shapes_and_shift():
    tr, va, te, spec = build_dataloaders("lm-synthetic", batch_size=4, block_size=16,
                                         max_train_blocks=10, max_eval_blocks=4)
    assert spec.task == "lm" and spec.num_classes == 256 and spec.block_size == 16
    idx, x, y = next(iter(tr))
    assert x.shape[1] == 16 and y.shape[1] == 16
    assert torch.equal(x[:, 1:], y[:, :-1])  # y is x shifted by one (next-token targets)


def test_is_lm_dataset():
    assert TD.is_lm_dataset("wikitext103") and TD.is_lm_dataset("lm-synthetic")
    assert not TD.is_lm_dataset("cifar10")


# -- loss / perplexity ---------------------------------------------------------------------------
def test_lm_loss_matches_flattened_cross_entropy():
    loss_fn = _LMLoss()
    logits = torch.randn(2 * 8, 17)
    y = torch.randint(0, 17, (2, 8))
    expected = torch.nn.functional.cross_entropy(logits, y.reshape(-1))
    assert torch.allclose(loss_fn(logits, y), expected)


# -- training ------------------------------------------------------------------------------------
def test_lm_training_reports_finite_perplexity(tmp_path):
    s = run_experiment(_tiny_cfg(tmp_path, epochs=2))["summary"]
    assert math.isfinite(s["test_ppl_at_best_val"])
    assert s["test_ppl_at_best_val"] < 256.0      # beats the uniform baseline => it learned
    assert "val_ppl_at_best_val" in s and "final_test_ppl" in s


@pytest.mark.parametrize("sam", ["erm", "sam", "asam", "looksam", "msam", "mesa"])
def test_sam_methods_compose_on_lm(sam, tmp_path):
    s = run_experiment(_tiny_cfg(tmp_path, sam=sam))["summary"]
    assert math.isfinite(s["test_ppl_at_best_val"])


@pytest.mark.parametrize("opt", ["adamw", "sgd", "soap", "kl-soap", "kl-shampoo"])
def test_optimizers_compose_on_lm(opt, tmp_path):
    s = run_experiment(_tiny_cfg(tmp_path, optimizer=opt))["summary"]
    assert math.isfinite(s["test_ppl_at_best_val"])


def test_saf_on_lm_raises(tmp_path):
    with pytest.raises(ValueError, match="SAF"):
        run_experiment(_tiny_cfg(tmp_path, sam="saf"))


def test_index_has_perplexity_columns(tmp_path):
    run_experiment(_tiny_cfg(tmp_path))
    rows = [json.loads(l) for l in open(os.path.join(str(tmp_path), "index.jsonl"))]
    assert rows and any("test_ppl_at_best_val" in r for r in rows)


# -- search spaces / studies ---------------------------------------------------------------------
def test_lm_spaces_exclude_saf_and_use_small_lr():
    assert "saf" not in LM_SAM_SPACES
    assert set(LM_OPT_SPACES) == {"adamw", "sgd", "soap", "kl-soap", "kl-shampoo"}
    assert space_for("optimizer", "adamw", "lm").dims[0].hi <= 1e-3   # LM fine-tuning LR range
    assert space_for("optimizer", "adamw").dims[0].hi > 1e-3          # vision range unchanged


def test_llm_plan_excludes_interaction_and_saf():
    plan = S.build_plan(S.PRESETS["llm"], "/tmp/llm_plan_test")
    names = [s.name for s in plan]
    assert "interaction" not in names
    hl = next(s for s in plan if s.name == "headline")
    sams = {c.sam for c in hl.configs}
    opts = {c.optimizer for c in hl.configs}
    assert "saf" not in sams and len(sams) == 6 and len(opts) == 5
    assert all(c.model == "gpt2-medium" and c.dataset == "wikitext103" for c in hl.configs)
    assert all(c.hessian_sharpness is False for c in hl.configs)  # Hessian disabled for 355M


def test_llm_smoke_preset_is_cpu_offline():
    p = S.PRESETS["llm-smoke"]
    assert p.domain == "lm" and p.common["device"] == "cpu" and p.common["download"] is False


# -- resume / multi-GPU scheduling ---------------------------------------------------------------
def test_resume_skips_completed_runs(tmp_path):
    """A re-run recomputes nothing already in index.jsonl -- the crash/preemption safety net."""
    import transformers  # noqa: F401 -- the child processes need it; missing, it skips (conftest)
    from optframework.search import _completed_run_ids, run_configs
    cfgs = [_tiny_cfg(tmp_path, seed=s) for s in (0, 1)]
    out1 = run_configs(cfgs, workers=1, progress=False, resume=True)
    assert len(out1) == 2 and all(code == 0 for _, code in out1)
    done = _completed_run_ids(cfgs)
    assert all(c.run_id() in done for c in cfgs)
    out2 = run_configs(cfgs, workers=1, progress=False, resume=True)  # all done -> nothing re-run
    assert out2 == []


def test_gpu_scheduler_runs_all_and_caps_workers(tmp_path):
    """gpus= exercises the per-GPU queue + worker cap; every run still completes (the cpu configs
    ignore the pinned CUDA_VISIBLE_DEVICES, so this validates the scheduling plumbing offline)."""
    import transformers  # noqa: F401 -- the child processes need it; missing, it skips (conftest)
    from optframework.search import run_configs
    cfgs = [_tiny_cfg(tmp_path, seed=s) for s in range(4)]
    out = run_configs(cfgs, workers=12, progress=False, gpus=[0, 1, 2, 3], resume=False)
    assert len(out) == 4 and all(code == 0 for _, code in out)
