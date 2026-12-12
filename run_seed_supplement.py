"""Language seed supplement: seeds 3 and 4 for the GPT-2 Large AdamW and KL-Shampoo cells.

A thin wrapper around the regular driver. It runs exactly

    python hpsearch.py run --preset llm-h100 --out-dir ./results_llm_h100 --only headline \
        --models gpt2-large --optimizers adamw,kl-shampoo \
        --sams erm,sam,asam,msam,mesa --seeds 3,4

that is, {adamw, kl-shampoo} x {erm, sam, asam, msam, mesa} x gpt2-large x seeds {3, 4} = 20
runs, with the frozen tuned hyperparameters of ``results_llm_h100/selection.json`` and the
headline protocol of the ``llm-h100`` preset (same data subset, epochs, batch and sharpness
probe), written into ``results_llm_h100/headline``. Completed runs are skipped, so on the
committed results it runs nothing. Extra arguments are passed through to ``hpsearch.py run``
(for example ``--dry-run`` to list the plan, or ``--gpus 0,1``).

Why these cells: after the first three seeds, the widest confidence intervals of the language
headline (SGD aside: its first search left no working trial, and its rerun came later) were all
at GPT-2 Large, in the AdamW and KL-Shampoo cells (ERM/AdamW +-9.2%, Momentum-SAM/AdamW +-10.5%,
the KL-Shampoo cells about +-5%; Student-t intervals), against about +-2% or less at 124M and
355M. In the ERM/AdamW cell a single seed (15.34 against 14.37 and 14.42) decided whether SAM
appeared to beat ERM. The supplement therefore lifts those two rows to five seeds; LookSAM's
cells were not supplemented. The cells were chosen after inspecting the
three-seed results (see the manuscript and ``study_limitations.md`` section 2.17, which also give
the results without the extra seeds).
"""
import sys

SUPPLEMENT_ARGS = [
    "run", "--preset", "llm-h100", "--out-dir", "./results_llm_h100", "--only", "headline",
    "--models", "gpt2-large", "--optimizers", "adamw,kl-shampoo",
    "--sams", "erm,sam,asam,msam,mesa", "--seeds", "3,4",
]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if any(a in ("-h", "--help") for a in argv):
        print(__doc__)
        return 0
    # The original script's --dry printed the run ids; the driver's --dry-run lists the plan.
    argv = ["--dry-run" if a == "--dry" else a for a in argv]
    import hpsearch

    return hpsearch.main(SUPPLEMENT_ARGS + argv)


if __name__ == "__main__":
    raise SystemExit(main())
