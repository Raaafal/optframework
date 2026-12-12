"""Time per training step of one configuration, measured alone.

The training time a run records (``total_train_seconds``) includes data loading and depends on
what else the machine was doing: the published vision runs shared a node sixteen to thirty-two at
a time, and their times are not comparable across optimizers (``study_limitations.md`` section
6.7). This module measures the cost of a configuration's own arithmetic instead:

* the model, optimizer and sharpness method are built exactly as a run builds them
  (:class:`~optframework.train.Trainer`);
* a few real training batches are placed on the device once and cycled, so data loading is not
  timed;
* after a warm-up the steps are timed in blocks, and the result is the median of the blocks'
  mean step time. A block is a whole number of every periodic cost in the search spaces
  (preconditioner refreshes every 1, 2, 5, 10 or 20 steps, LookSAM's exact step every 2, 3, 5 or
  10), so each block holds its share of the expensive steps, and the median over blocks drops a
  disturbed one.

Run one configuration per GPU and nothing else on that GPU::

    python -m optframework.timing --config config.json --out timing.jsonl

``supplementary_runs.py`` does this for every cell of its headline matrix as its last stage.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time

# 60 is a multiple of every preconditioning frequency (1, 2, 5, 10, 20) and of every LookSAM
# period (2, 3, 5, 10) that the search spaces hold.
BLOCK_STEPS = 60
BLOCKS = 5
WARMUP_STEPS = 60
BATCHES = 16
# An epoch far past every start epoch in the search spaces, so SAF's and MESA's KL term, and with
# it MESA's second forward pass, is active in the timed steps as it is for most of a run.
STEADY_EPOCH = 1000


def time_steps(config, blocks: int = BLOCKS, block_steps: int = BLOCK_STEPS,
               warmup_steps: int = WARMUP_STEPS, batches: int = BATCHES) -> dict:
    """Seconds per training step of ``config`` on its device: a result row (see the module
    docstring for the procedure). Trains for ``warmup_steps + blocks * block_steps`` steps on
    ``batches`` cycled training batches and writes nothing."""
    import torch

    from .hardware import hardware_info
    from .optimizers import set_lr
    from .train import Trainer

    trainer = Trainer(config)
    device = trainer.device
    held = []
    for idx, x, y in trainer.train_loader:
        held.append((idx.to(device), x.to(device), y.to(device)))
        if len(held) >= batches:
            break

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    method, loss_fn = trainer.method, trainer.loss_fn
    set_lr(trainer.optimizer, trainer._lr_at(0))
    method.set_epoch(STEADY_EPOCH)
    trainer.model.train()
    step = 0
    finite = True

    def run(n):
        nonlocal step, finite
        for _ in range(n):
            idx, x, y = held[step % len(held)]
            loss, _ = method.step(x, y, loss_fn, idx)
            finite = finite and math.isfinite(loss)
            step += 1

    error = None
    block_means = []
    try:
        run(warmup_steps)
        for _ in range(blocks):
            sync()
            t0 = time.perf_counter()
            run(block_steps)
            sync()
            block_means.append((time.perf_counter() - t0) / block_steps)
    except Exception as e:
        try:
            what = trainer._numerical_failure(e)
        except Exception:             # the state cannot be read (a failed device): ``e`` stands
            what = None
        if what is None:
            raise
        # The configuration diverged, as Trainer._step would find: kept as a row, not timed.
        error, finite = f"{what} ({type(e).__name__}: {e})", False

    gpu = (hardware_info().get("gpu") or [{}])[0].get("name") if device.type == "cuda" else None
    return {
        "run_id": config.run_id(), "sam": config.sam, "optimizer": config.optimizer,
        "model": config.model, "dataset": config.dataset, "seed": config.seed,
        "batch_size": config.batch_size,
        "sam_hparams": dict(config.sam_hparams), "optimizer_hparams": dict(config.optimizer_hparams),
        # Only a measurement that ran every block of a working configuration is a time.
        "seconds_per_step": (statistics.median(block_means)
                             if finite and len(block_means) == blocks else float("nan")),
        "block_seconds_per_step": block_means,
        "blocks": blocks, "block_steps": block_steps, "warmup_steps": warmup_steps,
        "held_batches": len(held), "steps_per_epoch": len(trainer.train_loader),
        # False when a loss was not finite or a step failed numerically: the configuration
        # diverged during the measurement, so the time is not that of a working configuration.
        "finite": finite, "error": error,
        "device": str(device), "gpu_name": gpu, "torch_version": torch.__version__,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def main(argv=None) -> int:
    from .cli import _die_with_parent
    from .config import ExperimentConfig
    from .train import _append_line_atomically

    _die_with_parent()
    ap = argparse.ArgumentParser(
        description="Time the training step of one configuration, alone on its device.")
    ap.add_argument("--config", required=True,
                    help="JSON file holding the configuration (ExperimentConfig.to_dict())")
    ap.add_argument("--out", required=True, help="JSON-lines file the result row is appended to")
    ap.add_argument("--blocks", type=int, default=BLOCKS)
    ap.add_argument("--block-steps", type=int, default=BLOCK_STEPS)
    ap.add_argument("--warmup-steps", type=int, default=WARMUP_STEPS)
    args = ap.parse_args(argv)
    with open(args.config) as f:
        config = ExperimentConfig.from_dict(json.load(f))
    row = time_steps(config, blocks=args.blocks, block_steps=args.block_steps,
                     warmup_steps=args.warmup_steps)
    _append_line_atomically(args.out, json.dumps(row, default=str) + "\n")
    print(f"[timing] {row['run_id']}: " + (f"{row['seconds_per_step'] * 1e3:.2f} ms/step"
                                            if row["finite"] else "diverged, no time recorded"),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
