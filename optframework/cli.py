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
    low = s.strip().lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("none", "null"):
        return None
    try:
        return int(s)
    except ValueError:
        pass
    try:
        v = float(s)
    except ValueError:
        return s
    if v != v or v in (float("inf"), float("-inf")):
        raise argparse.ArgumentTypeError(f"'{s}' is not a finite number")
    return v


def _hparam(kv: str):
    """``key=value`` -> ``(key, parsed value)`` for --opt-hparam/--sam-hparam."""
    if "=" not in kv:
        raise argparse.ArgumentTypeError(f"expected key=value, got '{kv}'")
    k, v = kv.split("=", 1)
    if not k.strip():
        raise argparse.ArgumentTypeError(f"expected key=value, got '{kv}'")
    return k.strip(), _parse_value(v)


def _csv(value):
    return [v for v in value.split(",") if v] if value else None


def validate_config(cfg: ExperimentConfig) -> None:
    """Check names and hyperparameters before anything is launched: an unknown method, model or
    dataset, a language model on an image dataset (or the reverse), or a hyperparameter the
    optimizer or sharpness method does not take raises ``ValueError`` with a clear message."""
    from .data import DATASETS
    from .gpt import LM_MODELS
    from .models import MODELS
    from .optimizers import check_hparams as check_opt
    from .sam import check_hparams as check_sam
    from .text_data import LM_DATASETS

    try:
        check_opt(cfg.optimizer, cfg.optimizer_hparams)
        check_sam(cfg.sam, cfg.sam_hparams)
    except KeyError as e:
        raise ValueError(e.args[0]) from None
    if cfg.model not in MODELS and cfg.model not in LM_MODELS:
        raise ValueError(f"Unknown model '{cfg.model}'. Available: "
                         f"{sorted(MODELS) + sorted(LM_MODELS)}")
    if cfg.dataset not in DATASETS and cfg.dataset not in LM_DATASETS:
        raise ValueError(f"Unknown dataset '{cfg.dataset}'. Available: "
                         f"{sorted(DATASETS) + sorted(LM_DATASETS)}")
    if (cfg.model in LM_MODELS) != (cfg.dataset in LM_DATASETS):
        kind = "language model" if cfg.model in LM_MODELS else "image model"
        raise ValueError(f"model '{cfg.model}' is a {kind} and cannot train on dataset "
                         f"'{cfg.dataset}'")


def _parser() -> argparse.ArgumentParser:
    from .optimizers import OPTIMIZERS
    from .sam import SAM_METHODS

    p = argparse.ArgumentParser(description="Benchmark optimizers and SAM variants.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--sam", default="erm", choices=sorted(SAM_METHODS),
                   help="sharpness method")
    p.add_argument("--optimizer", "--opt", dest="optimizer", default="adamw",
                   choices=sorted(OPTIMIZERS), help="base optimizer")
    p.add_argument("--models", default=None, help="comma-separated model names")
    p.add_argument("--model", default=None, help="single model (alias; default cnn)")
    p.add_argument("--datasets", default=None, help="comma-separated dataset names")
    p.add_argument("--dataset", default=None, help="single dataset (alias; default cifar10)")
    p.add_argument("--seeds", default=None, help="comma-separated seeds")
    p.add_argument("--seed", default=None, help="single seed (alias; default 0)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--val-batch-size", type=int, default=256)
    p.add_argument("--val-fraction", type=float, default=0.1,
                   help="fraction of the training split held out for validation (0 selects "
                        "epochs on the test split)")
    p.add_argument("--log-sharpness", dest="log_sharpness", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="log a per-epoch gradient-norm / loss-rise sharpness probe")
    p.add_argument("--no-sharpness", dest="log_sharpness", action="store_false",
                   help=argparse.SUPPRESS)
    p.add_argument("--hessian-sharpness", dest="hessian_sharpness",
                   action=argparse.BooleanOptionalAction, default=False,
                   help="log a per-epoch Hessian lambda_max + trace probe")
    p.add_argument("--lr", type=float, default=None, help="learning rate (default: the optimizer's)")
    p.add_argument("--weight-decay", type=float, default=None,
                   help="weight decay (default: the optimizer's)")
    p.add_argument("--rho", type=float, default=None,
                   help="perturbation radius (default: the method's)")
    p.add_argument("--warmup-epochs", type=int, default=0)
    p.add_argument("--min-lr", type=float, default=0.0)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--augment", dest="augment", action=argparse.BooleanOptionalAction,
                   default=True, help="random-crop/flip augmentation of the training images")
    p.add_argument("--download", dest="download", action=argparse.BooleanOptionalAction,
                   default=True, help="download a missing dataset")
    p.add_argument("--device", default=None,
                   help="device (default: cuda when available, else cpu)")
    p.add_argument("--workers", type=int, default=1, help="concurrent runs")
    p.add_argument("--num-workers", type=int, default=2, help="dataloader workers per run")
    p.add_argument("--out-dir", default="./runs",
                   help="results directory (the committed results live in ./results*)")
    p.add_argument("--data-root", default="./data")
    # Language-modeling knobs (used when --dataset is an LM corpus, e.g. wikitext103).
    p.add_argument("--block-size", type=int, default=1024, help="LM token window per example")
    p.add_argument("--max-train-blocks", type=int, default=0, help="cap LM train blocks (0=all)")
    p.add_argument("--max-eval-blocks", type=int, default=0, help="cap LM val/test blocks (0=all)")
    p.add_argument("--pretrained", dest="pretrained", action=argparse.BooleanOptionalAction,
                   default=True, help="fine-tune from pretrained GPT-2 weights (LM)")
    p.add_argument("--deterministic", action="store_true", default=False,
                   help="deterministic algorithms and cuDNN flags (slower; same-seed reruns "
                        "repeat bit for bit where the kernels allow)")
    p.add_argument("--fp32-lm-loss", dest="fp32_lm_loss", action="store_true", default=False,
                   help="language models: compute the loss, MESA's KL term and the probes from "
                        "float32 logits instead of the bfloat16 autocast logits (the published "
                        "runs used bfloat16)")
    p.add_argument("--opt-hparam", action="append", default=[], type=_hparam,
                   help="optimizer hyperparameter key=value (repeatable; lists as 0.9,0.99)")
    p.add_argument("--sam-hparam", action="append", default=[], type=_hparam,
                   help="sharpness-method hyperparameter key=value (repeatable)")
    p.add_argument("--rerun", action="store_true", default=False,
                   help="run every config even if the out-dir already holds a completed run of "
                        "the same experiment (by default those are skipped, so repeating a "
                        "command adds no duplicate rows)")
    p.add_argument("--run-single", default=None, help=argparse.SUPPRESS)  # internal worker mode
    return p


def parse_args(argv=None) -> argparse.Namespace:
    return _parser().parse_args(argv)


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
    for k, v in args.opt_hparam:
        opt_hp[k] = v

    sam_hp = {}
    if args.rho is not None:
        sam_hp["rho"] = args.rho
    for k, v in args.sam_hparam:
        sam_hp[k] = v

    device = args.device
    if not device:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu" and not args.run_single:
            print("[device] CUDA is not available: running on the CPU (pass --device to choose)")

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
                    deterministic=args.deterministic, fp32_lm_loss=args.fp32_lm_loss,
                ))
    return configs


def _physical_gpu(gpu) -> str:
    """The ``CUDA_VISIBLE_DEVICES`` value pinning a child to this process's visible GPU ``gpu``.
    GPU ids count the devices visible here, so under an inherited ``CUDA_VISIBLE_DEVICES`` (a
    scheduler's allocation, say ``2,3``) id 1 is that list's second entry, not physical GPU 1."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return str(gpu)
    ids = [v.strip() for v in visible.split(",") if v.strip()]
    if not 0 <= int(gpu) < len(ids):
        raise ValueError(f"GPU {gpu} is not among the {len(ids)} device(s) visible through "
                         f"CUDA_VISIBLE_DEVICES={visible!r}")
    return ids[int(gpu)]


# Set (to the launcher's process id) in the environment of a run that must not outlive its
# launcher; see _die_with_parent.
_PARENT_ENV = "OPTFRAMEWORK_PARENT_PID"


def _die_with_parent() -> None:
    """In a run started with ``die_with_parent``: ask the kernel to end this process when the
    launcher that started it dies, and leave at once if it already has. Without this a killed
    launcher leaves its runs behind, and a relaunch, which cannot see them, starts the same runs
    again beside them. Linux only (``prctl``); elsewhere, and on any error, it does nothing."""
    parent = os.environ.get(_PARENT_ENV)
    if not parent or not sys.platform.startswith("linux"):
        return
    try:
        import ctypes
        import signal

        ctypes.CDLL(None, use_errno=True).prctl(1, int(signal.SIGTERM))   # PR_SET_PDEATHSIG
        if os.getppid() != int(parent):          # the launcher died before the request was made
            raise SystemExit(f"[run] launcher {parent} is gone; not starting")
    except SystemExit:
        raise
    except Exception:
        return


# How long a child that was killed at its time limit is waited for. A process stuck in a driver
# call cannot be killed; waiting for it without a limit would hold its launcher for ever.
_REAP_SECONDS = 60.0


def _call(cmd, env, limit, stdout=None) -> int:
    """Run ``cmd`` to its end and return its exit status, or 124 if it had to be killed after
    ``limit`` seconds. ``stdout`` (an open file) takes the child's output and errors. A child
    that does not end within :data:`_REAP_SECONDS` of being killed is left behind, with a line
    saying so: the launcher goes on."""
    proc = subprocess.Popen(cmd, env=env, stdout=stdout,
                            stderr=subprocess.STDOUT if stdout is not None else None)
    try:
        return proc.wait(timeout=limit)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=_REAP_SECONDS)
        except subprocess.TimeoutExpired:
            print(f"[run] process {proc.pid} did not end {_REAP_SECONDS:.0f}s after it was "
                  f"killed; it is left behind", flush=True)
        return 124
    except BaseException:
        proc.kill()
        raise


def _keep_earlier_log(log_path: str) -> None:
    """A log still at ``log_path`` is the output of an earlier attempt that failed (a run that
    succeeds removes its log): move it to ``<name>.attempt<N>.log`` so that the attempt about
    to start does not overwrite it."""
    if not os.path.exists(log_path):
        return
    base = log_path[:-len(".log")] if log_path.endswith(".log") else log_path
    n = 1
    while os.path.exists(f"{base}.attempt{n}.log"):
        n += 1
    try:
        os.replace(log_path, f"{base}.attempt{n}.log")
    except OSError:
        pass


def _run_subprocess(config: ExperimentConfig, gpu=None, threads=None, timeout=None, log_dir=None,
                    die_with_parent=False):
    """Launch one run as an isolated child process; return (run_id, return_code).

    If ``gpu`` is given, the child is pinned to that single device via ``CUDA_VISIBLE_DEVICES`` so a
    multi-GPU search can run one independent fine-tune per GPU (:func:`_physical_gpu`). With
    ``threads``, the child's intra-op thread pools are limited to that many threads, so concurrent
    CPU runs share the cores instead of oversubscribing them. ``timeout`` (seconds) replaces the
    default ceiling on one run; a run that reaches it is killed and returns 124. With ``log_dir``
    the child's output goes to ``<log_dir>/<run_id>.log`` instead of this process's, and the file
    is kept only if the run fails (the output of an earlier failed attempt is kept beside it,
    :func:`_keep_earlier_log`). With ``die_with_parent`` the child stops when this process dies
    (:func:`_die_with_parent`).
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
        env["CUDA_VISIBLE_DEVICES"] = _physical_gpu(gpu)  # pin this run to one device
    if threads:
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            env[var] = str(threads)
    if die_with_parent:
        env[_PARENT_ENV] = str(os.getpid())
    else:
        env.pop(_PARENT_ENV, None)
    limit = timeout or _RUN_TIMEOUT_S
    cmd = [sys.executable, "-m", "optframework.cli", "--run-single", path]
    try:
        log_path = None
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            log_path = os.path.join(log_dir, config.run_id() + ".log")
            _keep_earlier_log(log_path)
        # The timeout is far above any legitimate run; it exists so one child wedged in a
        # driver/NFS/dataloader hang cannot silently hold its GPU and stall a multi-day search
        # forever (the scheduler only reuses the device once this call returns).
        if log_path:
            with open(log_path, "w") as log:
                rc = _call(cmd, env, limit, stdout=log)
        else:
            rc = _call(cmd, env, limit)
        if rc == 124:
            print(f"[run] TIMEOUT after {limit}s -- killed {config.run_id()}", flush=True)
        if log_path and rc == 0:
            try:
                os.remove(log_path)
            except OSError:
                pass
        return config.run_id(), rc
    finally:
        os.remove(path)


def main(argv=None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)

    if args.run_single:  # internal worker: run exactly one config from a JSON file
        _die_with_parent()
        with open(args.run_single) as f:
            config = ExperimentConfig.from_dict(json.load(f))
        run_experiment(config)
        return 0

    try:
        configs = build_configs(args)
        for cfg in configs:
            validate_config(cfg)
    except ValueError as e:
        parser.error(str(e))
    if not args.rerun:
        # Resume: a run already completed in the out-dir (same experiment, see
        # search.CompletedRuns) is not recomputed, so repeating a command appends no duplicate
        # row that the analysis would count as another seed.
        from .search import CompletedRuns, _unique_experiments

        configs = _unique_experiments(configs)
        done = CompletedRuns(configs)
        todo = [c for c in configs if c not in done]
        if len(todo) < len(configs):
            print(f"[resume] {len(configs) - len(todo)}/{len(configs)} run(s) already complete in "
                  f"{args.out_dir} -> skipping them (pass --rerun to run them again)")
        configs = todo
        if not configs:
            return 0
    print(f"Launching {len(configs)} run(s) "
          f"[sam={args.sam}, optimizer={args.optimizer}] with workers={args.workers}")

    # A single run executes in-process -- simplest, and any error surfaces as a clean traceback.
    if len(configs) == 1:
        res = run_experiment(configs[0])
        print(f"  done {configs[0].run_id()}  best_val_acc={res['summary']['best_val_acc']:.4f}")
        return 0

    # Every run of a multi-run sweep is isolated in its own subprocess -- robust on all platforms
    # (clean RNG/CUDA state, and it sidesteps a Windows torchvision crash that can hit many
    # real-dataset trainings sharing one long-lived process) -- with up to `workers` concurrent
    # (concurrent CPU runs split the cores between them).
    from .search import run_configs

    outcomes = run_configs(configs, workers=args.workers, resume=False, progress=False)
    failed = [rid for rid, code in outcomes if code != 0]
    print(f"  completed {len(configs) - len(failed)}/{len(configs)} runs -> "
          f"{os.path.join(args.out_dir, 'index.jsonl')}")
    if failed:
        print(f"  {len(failed)} run(s) FAILED: " + ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
