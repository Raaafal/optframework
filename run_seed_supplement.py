"""gpt2-large seed supplement: +2 seeds (3, 4) on the high-variance gpt2-large headline cells.

Round-4 of the standing analysis found the apparent "SAM beats ERM at scale (adamw)" is an
artifact of ONE bad ERM seed: erm/adamw/gpt2-large seeds=[14.37,14.42,15.34]; drop-worst -> 14.39
~= sam 14.36 ~= asam 14.38. The widest CIs in the whole LM set are all gpt2-large (erm/adamw +-9.2%,
msam/adamw +-10.5%, kl-shampoo-large group +-5%); gpt2 & gpt2-medium are +-<2%. So n=3 is adequate
everywhere EXCEPT the gpt2-large {adamw,kl-shampoo} cells, where a single seed swings the mean.

This supplement lifts those cells to n=5 by adding seeds 3 and 4 for:
    {adamw, kl-shampoo} x {erm, sam, asam, msam, mesa} x gpt2-large x {seed 3, 4} = 20 runs.

It reuses the FROZEN tuned hyperparameters (results_llm_h100/selection.json) and the exact headline
protocol (same data subset, epochs, batch, sharpness probe), so the new rows are directly
comparable to the existing headline rows. It writes INTO results_llm_h100/headline so the
tables/figures naturally aggregate n=5 at these cells (n=3 elsewhere).

Resume-safe: rerunning skips completed runs (idempotent by run_id; the existing 270 recompute
nothing -- different seeds => new run_ids only).
"""
import json
import os

os.environ.setdefault("HF_HOME", "/workspace/src_opt_fram/data/.hf_cache")

from optframework import studies as S
from optframework.search import run_configs, to_config

OUT = "./results_llm_h100/headline"        # merge into the existing 270-row headline index
MODEL = "gpt2-large"
OPTS = ["adamw", "kl-shampoo"]
SAMS = ["erm", "sam", "asam", "msam", "mesa"]
SEEDS = [3, 4]

p = S.PRESETS["llm-h100"]
sel = json.load(open("./results_llm_h100/selection.json"))
opt_tuned = sel["opt_tuned"]
sam_tuned = sel["sam_tuned"]
common = {**p.common, "device": "cuda"}

cfgs = []
for opt in OPTS:
    for sam in SAMS:
        for seed in SEEDS:
            cfgs.append(to_config(
                "sam", sam=sam, optimizer=opt, model=MODEL, dataset="wikitext103",
                seed=seed, hparams=dict(sam_tuned.get(sam, {})),
                optimizer_hparams=dict(opt_tuned[opt]),
                epochs=p.epochs_final, out_dir=OUT,
                log_sharpness=p.sharpness_on_headline,
                hessian_sharpness=p.hessian_on_headline, **common))

if __name__ == "__main__":
    import sys
    print(f"{len(cfgs)} configs -> {OUT}", flush=True)
    print(f"  cells: {OPTS} x {SAMS} x {MODEL} x seeds {SEEDS}", flush=True)
    if "--dry" in sys.argv:
        for c in cfgs:
            print("  ", c.run_id())
        sys.exit(0)
    os.makedirs(OUT, exist_ok=True)
    outcomes = run_configs(cfgs, workers=4, gpus=[0, 1, 2, 3])
    ok = sum(1 for _, c in outcomes if c == 0)
    print(f"seed supplement done: {ok}/{len(outcomes)} ok", flush=True)
