"""Tests for the supply-chain checks, provenance and packaging."""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# -- the language data path --------------------------------------------------------------------
def test_missing_corpus_without_download_is_a_clear_error(tmp_path):
    from optframework.text_data import build_lm_dataloaders

    with pytest.raises(FileNotFoundError, match="pass --download.*huggingface.co"):
        build_lm_dataloaders("wikitext103", data_root=str(tmp_path), download=False)


def _fake_corpus(root, name="wikitext103"):
    import numpy as np

    d = os.path.join(root, name)
    os.makedirs(d)
    for i, sp in enumerate(("train", "validation", "test")):
        np.arange(100 + i, dtype=np.uint16).tofile(os.path.join(d, f"{sp}.bin"))
    return d


def test_corpus_manifest_identifies_the_tokens(tmp_path):
    import numpy as np

    from optframework.text_data import corpus_manifest

    d = _fake_corpus(str(tmp_path))
    man = corpus_manifest("wikitext103", str(tmp_path))
    assert man["splits"]["train"]["tokens"] == 100 and len(man["splits"]["test"]["sha256"]) == 64
    assert "unknown" in man["source"]["note"]                    # prepared before manifests
    assert json.load(open(os.path.join(d, "manifest.json"))) == man
    np.arange(7, dtype=np.uint16).tofile(os.path.join(d, "train.bin"))      # tokens changed
    assert corpus_manifest("wikitext103", str(tmp_path))["splits"]["train"]["tokens"] == 7


def test_language_runs_record_model_provenance_and_versions(tmp_path):
    pytest.importorskip("transformers")
    from optframework.config import ExperimentConfig
    from optframework.train import run_experiment

    cfg = ExperimentConfig(sam="erm", optimizer="adamw", model="gpt2-test", dataset="lm-synthetic",
                           epochs=1, batch_size=4, val_batch_size=8, device="cpu", num_workers=0,
                           augment=False, val_fraction=0.0, block_size=16, max_train_blocks=8,
                           max_eval_blocks=4, pretrained=False, out_dir=str(tmp_path),
                           data_root=str(tmp_path), optimizer_hparams={"lr": 1e-3})
    md = run_experiment(cfg)["metadata"]
    assert md["model_provenance"] == {"hf_model": None, "random_init": True,
                                      "activation_checkpointing": False}
    assert md["data_provenance"] is None                         # offline synthetic stream
    assert "numpy" in md["library_versions"]


def test_tiny_test_model_keeps_special_tokens_inside_its_vocabulary():
    pytest.importorskip("transformers")
    from optframework.gpt import build_lm_model

    m = build_lm_model("gpt2-test", vocab_size=256, block_size=16, pretrained=False)
    assert m.core.config.bos_token_id == m.core.config.eos_token_id == 255


# -- packaging and imports --------------------------------------------------------------------------
def test_package_and_fetch_kl_import_without_torch():
    code = ("import sys; sys.modules['torch'] = None; import optframework, optframework.fetch_kl; "
            "print(optframework.__version__, optframework.ExperimentConfig().sam)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["1.0.0", "erm"]


def test_builds_never_package_the_kl_file():
    from setuptools import Distribution

    src = open(os.path.join(ROOT, "setup.py")).read().replace("setup(cmdclass", "dict(cmdclass")
    ns: dict = {}
    exec(compile(src, "setup.py", "exec"), ns)              # BuildPy, without running setup()
    cwd = os.getcwd()
    try:
        os.chdir(ROOT)
        dist = Distribution({"packages": ["optframework"]})
        dist.script_name = "setup.py"
        cmd = ns["BuildPy"](dist)
        cmd.ensure_finalized()
        modules = {m[1] for m in cmd.find_package_modules("optframework", "optframework")}
    finally:
        os.chdir(cwd)
    assert "fetch_kl" in modules and "_kl" not in modules
    assert "exclude optframework/_kl.py" in open(os.path.join(ROOT, "MANIFEST.in")).read()
