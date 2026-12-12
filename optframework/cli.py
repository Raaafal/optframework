"""Command-line interface.

One command runs a SAM variant / optimizer across many models, datasets and seeds::

    python run.py --sam mesa --optimizer kl-soap --models mlp,cnn,resnet,vit \
                  --datasets cifar10 --epochs 50 --workers 4

The cartesian product of ``--models`` x ``--datasets`` x ``--seeds`` is executed, optionally
in parallel. Each run is launched as an isolated subprocess (clean RNG and CUDA context),
managed by a thread pool, which is robust on every platform.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import torch

from .config import ExperimentConfig
from .train import run_experiment

_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Hard ceiling on one run subprocess. MEASURED 2026-06-13: a 2-pass SAM variant + second-order
# optimizer (soap/kl-soap, precondition_frequency=1 -> eigendecomp every step) on gpt2-large runs
# ~3h/epoch => ~12-15h for the 4-epoch run (mesa+soap is the worst). The old 12h ceiling clipped
# these legitimate runs ~30min before completion -> killed -> retried -> never finished. 24h gives
# comfortable margin over the slowest real run while still bounding a truly hung child.
_RUN_TIMEOUT_S = 24 * 3600


def _parse_value(s: str):
    if "," in s:  # list-valued hyperparameter, e.g. betas=0.9,0.999
        return [_parse_value(part) for part in s.split(",")]
    low = s.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("none", "null"):
        return None
    try:
        return int(s)
    except ValueError:
        try:
            return float(s)
        except ValueError:
            return s


def _csv(value):
    return [v for v in value.split(",") if v] if value else None


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark optimizers and SAM variants.")
    p.add_argument("--sam", default="erm")
    p.add_argument("--optimizer", "--opt", dest="optimizer", default="adamw")
    p.add_argument("--models", default=None, help="comma-separated model names")
    p.add_argument("--model", default=None, help="single model (alias)")
    p.add_argument("--datasets", default=None, help="comma-separated dataset names")
    p.add_argument("--dataset", default=None, help="single dataset (alias)")
    p.add_argument("--seeds", default=None, help="comma-separated seeds")
    p.add_argument("--seed", default=None, help="single seed (alias)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--val-batch-size", type=int, default=256)
    p.add_argument("--val-fraction", type=float, default=0.1,
                   help="fraction of the training split held out for validation (0 disables)")
    p.add_argument("--log-sharpness", dest="log_sharpness", action="store_true", default=False,
                   help="log a per-epoch gradient-norm / loss-rise sharpness probe (opt-in)")
    p.add_argument("--no-sharpness", dest="log_sharpness", action="store_false")
    p.add_argument("--hessian-sharpness", dest="hessian_sharpness", action="store_true",
                   default=False, help="log a per-epoch Hessian lambda_max + trace probe (opt-in)")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--rho", type=float, default=None)
    p.add_argument("--warmup-epochs", type=int, default=0)
    p.add_argument("--min-lr", type=float, default=0.0)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--augment", dest="augment", action="store_true", default=True)
    p.add_argument("--no-augment", dest="augment", action="store_false")
    p.add_argument("--download", dest="download", action="store_true", default=True)
    p.add_argument("--no-download", dest="download", action="store_false")
    p.add_argument("--device", default=None)
    p.add_argument("--workers", type=int, default=1, help="concurrent runs")
    p.add_argument("--num-workers", type=int, default=2, help="dataloader workers per run")
    p.add_argument("--out-dir", default="./results")
    p.add_argument("--data-root", default="./data")
    # Language-modeling knobs (used when --dataset is an LM corpus, e.g. wikitext103).
    p.add_argument("--block-size", type=int, default=1024, help="LM token window per example")
    p.add_argument("--max-train-blocks", type=int, default=0, help="cap LM train blocks (0=all)")
    p.add_argument("--max-eval-blocks", type=int, default=0, help="cap LM val/test blocks (0=all)")
    p.add_argument("--pretrained", dest="pretrained", action="store_true", default=True,
                   help="fine-tune from pretrained GPT-2 weights (LM; default)")
    p.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    p.add_argument("--opt-hparam", action="append", default=[], help="key=value (repeatable)")
    p.add_argument("--sam-hparam", action="append", default=[], help="key=value (repeatable)")
    p.add_argument("--run-single", default=None, help=argparse.SUPPRESS)  # internal worker mode
    return p.parse_args(argv)


def build_configs(args: argparse.Namespace):
    models = _csv(args.models) or ([args.model] if args.model else ["cnn"])
    datasets = _csv(args.datasets) or ([args.dataset] if args.dataset else ["cifar10"])
    seed_strs = _csv(args.seeds) or ([str(args.seed)] if args.seed is not None else ["0"])
    seeds = [int(s) for s in seed_strs]

    opt_hp = {}
    if args.lr is not None:
        opt_hp["lr"] = args.lr
    if args.weight_decay is not None:
        opt_hp["weight_decay"] = args.weight_decay
    for kv in args.opt_hparam:
        k, v = kv.split("=", 1)
        opt_hp[k] = _parse_value(v)

    sam_hp = {}
    if args.rho is not None:
        sam_hp["rho"] = args.rho
    for kv in args.sam_hparam:
        k, v = kv.split("=", 1)
        sam_hp[k] = _parse_value(v)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    configs = []
    for model in models:
        for dataset in datasets:
            for seed in seeds:
                configs.append(ExperimentConfig(
                    sam=args.sam, optimizer=args.optimizer, model=model, dataset=dataset,
                    seed=seed, epochs=args.epochs, batch_size=args.batch_size,
                    val_batch_size=args.val_batch_size, val_fraction=args.val_fraction,
                    warmup_epochs=args.warmup_epochs,
                    min_lr=args.min_lr, label_smoothing=args.label_smoothing,
                    log_sharpness=args.log_sharpness, hessian_sharpness=args.hessian_sharpness,
                    augment=args.augment, download=args.download, device=device,
                    num_workers=args.num_workers, data_root=args.data_root,
                    out_dir=args.out_dir, sam_hparams=dict(sam_hp),
                    optimizer_hparams=dict(opt_hp),
                    block_size=args.block_size, max_train_blocks=args.max_train_blocks,
                    max_eval_blocks=args.max_eval_blocks, pretrained=args.pretrained,
                ))
    return configs


def _run_subprocess(config: ExperimentConfig, gpu=None):
    """Launch one run as an isolated child process; return (run_id, return_code).

    If ``gpu`` is given, the child is pinned to that single device via ``CUDA_VISIBLE_DEVICES`` so a
    multi-GPU search can run one independent fine-tune per GPU.
    """
    fd, path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump(config.to_dict(), f)
    # Inherit the caller's working directory so a relative --out-dir / --data-root resolves to the
    # same place as an in-process single run; put the package root on PYTHONPATH so `-m
    # optframework.cli` still imports regardless of where the user launched run.py from.
    env = dict(os.environ)
    env["PYTHONPATH"] = _PKG_ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)  # pin this run to one device
    try:
        # The timeout is far above any legitimate run; it exists so one child wedged in a
        # driver/NFS/dataloader hang cannot silently hold its GPU and stall a multi-day search
        # forever (the scheduler only reuses the device once this call returns).
        try:
            proc = subprocess.run([sys.executable, "-m", "optframework.cli", "--run-single", path],
                                  env=env, timeout=_RUN_TIMEOUT_S)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            print(f"[run] TIMEOUT after {_RUN_TIMEOUT_S}s -- killed {config.run_id()}", flush=True)
            rc = 124
        return config.run_id(), rc
    finally:
        os.remove(path)


def main(argv=None) -> int:
    args = parse_args(argv)

    if args.run_single:  # internal worker: run exactly one config from a JSON file
        with open(args.run_single) as f:
            config = ExperimentConfig.from_dict(json.load(f))
        run_experiment(config)
        return 0

    configs = build_configs(args)
    print(f"Launching {len(configs)} run(s) "
          f"[sam={args.sam}, optimizer={args.optimizer}] with workers={args.workers}")

    # A single run executes in-process -- simplest, and any error surfaces as a clean traceback.
    if len(configs) == 1:
        res = run_experiment(configs[0])
        print(f"  done {configs[0].run_id()}  best_val_acc={res['summary']['best_val_acc']:.4f}")
        return 0

    # Every run of a multi-run sweep is isolated in its own subprocess -- robust on all platforms
    # (clean RNG/CUDA state, and it sidesteps a Windows torchvision crash that can hit many
    # real-dataset trainings sharing one long-lived process) -- with up to `workers` concurrent.
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        outcomes = list(pool.map(_run_subprocess, configs))
    failed = [rid for rid, code in outcomes if code != 0]
    print(f"  completed {len(configs) - len(failed)}/{len(configs)} runs -> "
          f"{os.path.join(args.out_dir, 'index.jsonl')}")
    if failed:
        print(f"  {len(failed)} run(s) FAILED: " + ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
