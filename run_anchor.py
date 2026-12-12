"""Anchor check before adding runs to a committed study: repeat a few committed runs, compare.

New runs are only comparable with the committed ones if the environment still reproduces them,
and library versions, the tokenised data files and the GPT-2 weights were not recorded with the
runs. This script repeats committed language runs with their exact recorded configuration into a
scratch directory (resume would skip them in place) and compares the results with the records.

The committed runs are not bit-reproducible even among themselves: one 355M AdamW/ERM seed-0
configuration was run four times inside the original campaign and its best validation accuracy
spans 0.46621-0.46657, while its test perplexity stays at 14.398 (bf16 evaluation steps are
~0.07%). The tolerances below sit just outside that spread.

    python run_anchor.py --dry        # list the anchor runs
    python run_anchor.py              # GPT-2 355M AdamW/ERM, seeds 0-2 (~1.2 GPU-h on H100)
    python run_anchor.py --old-sgd    # also the superseded SGD/ERM seed 0 (~0.4 GPU-h)
"""
import json
import os
import sys

from optframework.config import ExperimentConfig
from optframework.search import run_configs

STUDY = "./results_llm_h100"
OUT = "./results_anchor"                  # outside results_llm_h100/, so no index there sees it
VAL_ACC_TOL = 5e-4                        # absolute, best validation (next-token) accuracy
TEST_PPL_TOL = 0.002                      # relative, test perplexity at the selected epoch


def _anchors(old_sgd):
    """(committed summary, config to rerun) for each anchor run."""
    wanted = [("adamw", s, "headline") for s in (0, 1, 2)]
    if old_sgd:
        wanted.append(("sgd", 0, "superseded/headline"))
    out = []
    for opt, seed, study in wanted:
        index = os.path.join(STUDY, study, "index.jsonl")
        if not os.path.exists(index):
            print(f"  [skip] {opt} seed {seed}: no {index}")
            continue
        with open(index) as f:
            rows = [json.loads(ln) for ln in f if ln.strip()]
        hit = [r for r in rows if r["sam"] == "erm" and r["optimizer"] == opt
               and r["model"] == "gpt2-medium" and r["seed"] == seed]
        if not hit:
            print(f"  [skip] {opt} seed {seed}: not in {index}")
            continue
        with open(os.path.join(STUDY, study, hit[0]["run_id"] + ".json")) as f:
            record = json.load(f)
        cfg = ExperimentConfig.from_dict({**record["config"],
                                          "out_dir": f"{OUT}/{opt}"})
        out.append((record["summary"], cfg))
    return out


def _result(cfg):
    path = os.path.join(cfg.out_dir, cfg.run_id() + ".json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)["summary"]


if __name__ == "__main__":
    anchors = _anchors("--old-sgd" in sys.argv)
    print(f"{len(anchors)} anchor runs -> {OUT}", flush=True)
    for _, cfg in anchors:
        print("  ", cfg.run_id(), flush=True)
    if "--dry" in sys.argv or not anchors:
        sys.exit(0)
    import torch

    gpus = list(range(torch.cuda.device_count())) or [0]   # one run per visible GPU
    run_configs([cfg for _, cfg in anchors], workers=len(gpus), gpus=gpus)
    ok = True
    for committed, cfg in anchors:
        got = _result(cfg)
        if got is None:
            print(f"  [FAIL] {cfg.run_name()}: no result")
            ok = False
            continue
        dv = abs(got["best_val_acc"] - committed["best_val_acc"])
        dp = abs(got["test_ppl_at_best_val"] / committed["test_ppl_at_best_val"] - 1)
        good = dv <= VAL_ACC_TOL and dp <= TEST_PPL_TOL
        ok &= good
        print(f"  [{'PASS' if good else 'FAIL'}] {cfg.run_name()}: best val acc "
              f"{got['best_val_acc']:.5f} vs {committed['best_val_acc']:.5f}, test ppl "
              f"{got['test_ppl_at_best_val']:.3f} vs {committed['test_ppl_at_best_val']:.3f}, "
              f"best epoch {got['best_epoch']} vs {committed['best_epoch']}")
    print("anchors reproduce the committed runs" if ok else
          "anchors DO NOT reproduce the committed runs: find the environment difference first")
    sys.exit(0 if ok else 1)
