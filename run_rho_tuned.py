"""Larger-radius language runs: SAM and ASAM at the radius scan's validation-perplexity optima.

The language study selects every sharpness method on validation next-token accuracy from six
Sobol trials (GPT-2 355M, AdamW, seed 0). For SAM and ASAM that picked radii at which the two
methods barely differ from ERM (rho 0.0078 and 0.0130; ``study_limitations.md`` section 2.22).
This script runs them at the optima of the radius scan ``results_llm_h100/rho_sensitivity`` by
validation perplexity, rounded: rho 0.2 for SAM (scan optimum 0.177) and 0.8 for ASAM (0.827),
26 and 62 times the selected radii. The plan is

    {sam, asam} x {gpt2, gpt2-medium, gpt2-large} x seeds {0, 1, 2} = 18 runs

with AdamW at its frozen tuned hyperparameters (``results_llm_h100/selection.json``) and the
headline protocol of the ``llm-h100`` preset (same data subset, epochs, batch and sharpness
probe), so every run pairs with the committed ERM, SAM and ASAM headline runs of its model and
seed.

The radii were picked after the scan's results had been seen, its test perplexities included
(the scan's validation- and test-perplexity optima coincide for both methods; one seed per
radius), at one model size, and were rounded by hand. They are outside the study's protocol, and
the 18 runs are outside its totals (``study_limitations.md`` sections 2.22 and 2.28).

The committed records are in ``results_rho_tuned/``. They were made on H100s into
``results_llm_h100/headline_rho_tuned`` (the ``out_dir`` their configurations still name) and are
kept in a directory of their own, so that no index under ``results_llm_h100/`` sees them.
Completed runs are skipped, so on the committed records this script runs nothing.

    python run_rho_tuned.py --dry     # list the plan
    python run_rho_tuned.py           # the 18 runs, four at a time on GPUs 0-3 (about 18 run-hours)
"""
import json
import sys

from optframework import studies as S
from optframework.search import run_configs, to_config

OUT = "./results_rho_tuned"               # outside results_llm_h100/, so no index there sees it
# rho_sensitivity scan optima by validation perplexity, rounded (0.177 -> 0.2, 0.827 -> 0.8).
RHO = {"sam": 0.2, "asam": 0.8}


def plan(out_dir=OUT, selection="./results_llm_h100/selection.json"):
    """The 18 configurations, in the order sam/asam, model, seed."""
    p = S.PRESETS["llm-h100"]
    with open(selection, encoding="utf-8") as f:
        opt_hp = json.load(f)["opt_tuned"]["adamw"]
    common = {**p.common, "device": "cuda"}
    cfgs = []
    for sam, rho in RHO.items():
        for dataset in p.headline_datasets:
            for model in p.headline_models:
                for seed in p.seeds_final:
                    cfgs.append(to_config(
                        "sam", sam=sam, optimizer="adamw", model=model, dataset=dataset,
                        seed=seed, hparams={"rho": rho}, optimizer_hparams=dict(opt_hp),
                        epochs=p.epochs_final, out_dir=out_dir,
                        log_sharpness=p.sharpness_on_headline,
                        hessian_sharpness=p.hessian_on_headline, **common))
    return cfgs, opt_hp


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if any(a in ("-h", "--help") for a in argv):
        print(__doc__)
        return 0
    cfgs, opt_hp = plan()
    print(f"{len(cfgs)} configs -> {OUT} (adamw hp: {opt_hp})", flush=True)
    if "--dry" in argv:
        for c in cfgs:
            print(" ", c.run_id())
        return 0
    outcomes = run_configs(cfgs, workers=4, gpus=[0, 1, 2, 3])
    ok = sum(1 for _, code in outcomes if code == 0)
    print(f"larger-radius runs done: {ok}/{len(outcomes)} ok", flush=True)
    return 0 if ok == len(outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
