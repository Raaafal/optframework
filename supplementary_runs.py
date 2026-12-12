"""The supplementary vision study, start to finish, in one command.

    python supplementary_runs.py --out-dir DIR   # run everything into DIR; run it again to continue
    python supplementary_runs.py --plan          # list the stages, run counts and estimated time
    python supplementary_runs.py --smoke         # the whole pipeline in minutes on synthetic data

It runs four stages in order and needs nothing between them (design and reasons:
``SUPPLEMENTARY_RUNS.md``):

1. ``opt_search``  every optimizer searched on every task (8 tasks x 5 optimizers x 32 Sobol
   trials x 2 seeds, ERM, 50 epochs);
2. ``sam_search``  every sharpness method searched under every optimizer on the reference task
   (ResNet/CIFAR-10; 5 optimizers x (6 methods x 16 trials + ERM) x 2 seeds, 50 epochs);
3. ``headline``    8 tasks x 5 optimizers x 7 methods x 5 seeds (not the search seeds) at the
   selected settings, 50 epochs, with the sharpness probes;
4. ``timing``      the time per training step of each of the 280 headline cells, measured alone
   on a GPU.

Results go to ``--out-dir``, never into the published ``results`` directories. Its default,
``./results_supplementary``, holds the published run, which this code does not continue
(``SUPPLEMENTARY_RUNS.md``, Section 1.3), so start a new run in a fresh directory. Sized for one
node with four H100 GPUs: about a day and a quarter at 32 concurrent runs, up to a day and three
quarters if the KL optimizers turn out as slow as SOAP (``--plan`` prints the estimate).

**Stopping and continuing.** Stop it any way you like (Ctrl-C, a closed terminal, a reboot) and
run the same command again. Recorded runs are skipped, interrupted runs start over (a vision run
takes minutes), and the selections already frozen in ``selection.json`` are reused, so the study
continues where it stopped and builds the same runs as an uninterrupted one. Nothing has to be
passed again: the design of a results directory is read from its ``design.json``.

**Failures.** A run that fails is tried again in the next pass, three times in all
(``--max-attempts``); a run that still fails is listed in ``attempts.json`` and left out, and its
output is kept under ``logs/``. A trial that lost a seed that way takes no part in a selection. A
run whose training diverges is not a failure: it is recorded as diverged, counts as complete, and
is not selected while a trial that kept all its seeds exists. So runs that fail do not stop the
study; the last lines say what, if anything, is missing, and ``--retry-failed`` tries the runs of
the unfinished stages again.

Failures of the machine are told apart from failures of a run. After a pass with failures a check
run is made on every GPU (twice, where the first fails): a GPU that fails it is dropped for the
rest of the launch and the study continues on the others, and the failures of that pass are not
counted. The check runs made before the first stage do the same, so the command also starts on a
node that has lost a GPU. The launcher stops, with the reason, only if nothing can run (no run of
a stage has ever completed and all fail, or the check runs fail on every GPU) or if a search lost
more than half the trials of a cell; nothing recorded is lost, and the same command continues
once the cause is fixed.

**Exit status.** 0: the study is complete. 1: it finished, but runs were left out (or the tables
could not be written). 2: it stopped part-way (see above, or on an error of the launcher itself,
whose traceback is then in the log). 3: it was refused before anything was started (an option,
another launcher in the directory, a changed plan, failed check runs).

Keep it running in ``tmux``, ``screen`` or under ``nohup``; everything it prints is also in
``<out-dir>/launcher.log``.
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import math
import os
import platform
import signal
import subprocess
import sys
import time
import traceback

from optframework import studies as S
from optframework import supplementary as SP
from optframework.search import CompletedRuns, LauncherBusy, launcher_lock, run_configs

DEFAULT_OUT = "./results_supplementary"
SMOKE_OUT = "./runs/supplementary_smoke"

# Exit statuses (the module docstring says what each means).
EXIT_COMPLETE, EXIT_LEFT_OUT, EXIT_STOPPED, EXIT_REFUSED = 0, 1, 2, 3


class Refused(SystemExit):
    """The launch is refused before anything is started; the command exits with status 3."""


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        raise Refused(f"supplementary_runs: error: {message}")


class Log:
    """Print, and append the same line with a timestamp to ``<out-dir>/launcher.log``."""

    def __init__(self, path=None):
        self.path = path

    def __call__(self, msg: str = "") -> None:
        try:
            print(msg, flush=True)
        except (OSError, ValueError):      # the terminal is gone; the file below still gets it
            pass
        self.record(msg)

    def record(self, msg: str = "") -> None:
        """Append to the file only (for a message the caller prints itself)."""
        if self.path:
            try:
                with open(self.path, "a") as f:
                    for line in str(msg).splitlines() or [""]:
                        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {line}\n")
            except OSError:
                pass


def _parser() -> argparse.ArgumentParser:
    p = _Parser(
        description="Run the supplementary vision study (resumable: run the same command again "
                    "to continue).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--out-dir", default=None,
                   help=f"results directory (default: {DEFAULT_OUT}, or {SMOKE_OUT} with --smoke)")
    p.add_argument("--plan", action="store_true", default=False,
                   help="list the stages, their run counts, what is already complete and the "
                        "estimated time; run nothing, write nothing")
    p.add_argument("--smoke", action="store_true", default=False,
                   help="run the pipeline at toy size on the offline synthetic problem (minutes; "
                        "a CPU is enough) to check the installation")
    p.add_argument("--tables", action="store_true", default=False,
                   help="only rebuild <out-dir>/tables from the recorded runs")
    p.add_argument("--workers", type=int, default=None,
                   help="concurrent runs (default: a third of the CPU threads this process may "
                        "use, at most 32; the published H100 runs used 32)")
    p.add_argument("--gpus", default=None,
                   help="comma-separated GPU ids to use (default: every visible GPU)")
    p.add_argument("--device", default=None, choices=("cuda", "cpu"),
                   help="device type of every run (default: cuda; --smoke falls back to cpu). "
                        "Which GPUs are used is --gpus")
    p.add_argument("--data-root", default=None, help="dataset directory (default: ./data)")
    p.add_argument("--max-attempts", type=int, default=3,
                   help="how often a failing run is tried before it is left out")
    p.add_argument("--retry-failed", action="store_true", default=False,
                   help="forget earlier failures, so runs that were left out are tried again "
                        "(not those of a search whose selection is already frozen)")
    p.add_argument("--run-timeout-hours", type=float, default=4.0,
                   help="ceiling on one run; a run that exceeds it is stopped and counts as "
                        "failed. The longest planned run is estimated at under an hour")
    p.add_argument("--no-preflight", action="store_true", default=False,
                   help="skip the two-epoch check runs made before the first stage (a few "
                        "minutes)")
    p.add_argument("--accept-plan-change", action="store_true", default=False,
                   help="continue in a results directory although this code plans other runs "
                        "than the directory was started with (see SUPPLEMENTARY_RUNS.md)")
    g = p.add_argument_group(
        "design (fixed by the first launch into a results directory; the defaults are the "
        "documented study)")
    g.add_argument("--opt-trials", type=int, default=None,
                   help="Sobol trials per optimizer per task (default 32)")
    g.add_argument("--sam-trials", type=int, default=None,
                   help="Sobol trials per sharpness method per optimizer (default 16)")
    g.add_argument("--search-epochs", type=int, default=None,
                   help="epochs of a search run (default 50, the headline's)")
    g.add_argument("--search-seeds", default=None,
                   help="comma-separated seeds of the search runs (default 10,11)")
    return p


def _overrides(args) -> dict:
    out = {}
    for k in ("opt_trials", "sam_trials", "search_epochs"):
        v = getattr(args, k)
        if v is not None:
            if v < 1:
                raise Refused(f"supplementary_runs: error: --{k.replace('_', '-')} must be "
                                 f"at least 1")
            out[k] = int(v)
    if args.search_seeds:
        try:
            out["search_seeds"] = tuple(int(s) for s in args.search_seeds.split(",") if s.strip())
        except ValueError:
            raise Refused("supplementary_runs: error: --search-seeds takes integers, "
                             "e.g. 10,11") from None
        if not out["search_seeds"]:
            raise Refused("supplementary_runs: error: --search-seeds is empty")
    return out


def _design_path(out_root: str) -> str:
    return os.path.join(out_root, "design.json")


def resolve_design(args, out_root: str) -> tuple[SP.Design, dict | None]:
    """The design to run and the stored ``design.json`` (``None`` at a first launch).

    A results directory keeps the design of its first launch: later launches read it from
    ``design.json``, and a design option that contradicts it is an error. Where the runs
    execute (device type aside) is not part of the design and follows the command line."""
    base = SP.DESIGNS["smoke" if args.smoke else "supplementary"]
    over = _overrides(args)
    stored = SP.read_json(_design_path(out_root))
    if stored:
        design = SP.Design.from_json(stored["design"])
        if design.name != base.name:
            raise Refused(
                f"supplementary_runs: error: {out_root} holds the '{design.name}' design, not "
                f"'{base.name}'; use another --out-dir")
        clash = {k: (getattr(design, k), v) for k, v in over.items() if getattr(design, k) != v}
        if clash:
            raise Refused(
                "supplementary_runs: error: " + "; ".join(
                    f"--{k.replace('_', '-')} {new} contradicts the {old} that {out_root} was "
                    f"started with" for k, (old, new) in clash.items())
                + ". A results directory keeps the design of its first launch; use another "
                  "--out-dir for a different one.")
    else:
        design = dataclasses.replace(base, **over)
        if args.smoke and "kl-soap" not in design.optimizers:
            from optframework import fetch_kl

            if fetch_kl.kl_available():      # exercise the KL routing too where the file exists
                design = dataclasses.replace(design,
                                             optimizers=(*design.optimizers, "kl-soap"))
    common = dict(design.common)
    if args.data_root:
        common["data_root"] = args.data_root
    if not stored:
        if args.device:
            common["device"] = args.device
        elif args.smoke:
            common["device"] = "cuda" if _visible_gpus() else "cpu"
    elif args.device and args.device.split(":")[0] != str(common["device"]).split(":")[0]:
        raise Refused(
            f"supplementary_runs: error: --device {args.device} contradicts the "
            f"'{common['device']}' runs that {out_root} holds (a CPU run and a GPU run are "
            f"different experiments); use another --out-dir")
    return dataclasses.replace(design, common=common), stored


def _check_plan(design: SP.Design, stored: dict, out_root: str, args, log) -> None:
    """Refuse to continue a directory with code that plans other runs than it was started with."""
    now = SP.plan_fingerprint(design, out_root)
    if now == stored.get("fingerprint"):
        return
    msg = (f"this code plans other runs for the '{design.name}' design than {out_root} was "
           f"started with, or computes the plan's fingerprint differently (a search space or a "
           f"default changed since {stored.get('started', 'its first launch')}, a library "
           f"produces other trial values, or older code started the directory; `--plan` lists "
           f"what this code would run)")
    if args.accept_plan_change:
        log(f"[design] WARNING: {msg}; continuing (--accept-plan-change): recorded runs that "
            f"the current plan still holds are reused, the others stay in the indexes beside "
            f"the new ones")
        return
    raise Refused(
        f"supplementary_runs: error: {msg}. Continuing would put a second study into the same "
        f"indexes. Use a fresh --out-dir, or check out the code the directory was started with "
        f"({stored.get('code_version', 'unknown')}); --accept-plan-change continues anyway.")


_GPU_NAMES = None


def _visible_gpus() -> list:
    """The names of the GPUs this process can use, asked for once, in a process of its own. The
    launcher itself never initialises CUDA: it holds no memory on a GPU through a study of more
    than a day, and a GPU that fails cannot take the launcher with it."""
    global _GPU_NAMES
    if _GPU_NAMES is None:
        code = ("import json, torch\n"
                "n = torch.cuda.device_count() if torch.cuda.is_available() else 0\n"
                "print('GPUS=' + json.dumps([torch.cuda.get_device_name(i) for i in range(n)]))")
        names = []
        try:
            out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                 timeout=600).stdout
            for line in out.splitlines():
                if line.startswith("GPUS="):
                    names = [str(n) for n in json.loads(line[5:])]
        except Exception:
            names = []
        _GPU_NAMES = names
    return list(_GPU_NAMES)


def _gpus(args, design) -> list:
    if not str(design.common["device"]).startswith("cuda"):
        return []
    n = len(_visible_gpus())
    if not n:
        raise Refused(
            "supplementary_runs: error: CUDA is not available, and the study runs on GPUs. "
            "(`python supplementary_runs.py --smoke` checks the pipeline on a CPU.)")
    if args.gpus:
        try:
            ids = [int(g) for g in args.gpus.split(",") if g.strip() != ""]
        except ValueError:
            ids = []
        bad = [g for g in ids if not 0 <= g < n]
        if bad or not ids or len(set(ids)) != len(ids):
            raise Refused(f"supplementary_runs: error: --gpus {args.gpus}: this process sees "
                          f"{n} GPU(s), numbered from 0; name each at most once")
        return ids
    return list(range(n))


def _cpu_threads() -> int:
    """The CPU threads this process may use (its affinity, where the system has one)."""
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def _workers(args, gpus) -> int:
    if args.workers is not None:
        return args.workers
    return max(1, min(32, _cpu_threads() // 3))


def _stage_configs(design, out_root):
    """Each stage's configs as far as the frozen selections allow them to be built; a stage whose
    inputs are not selected yet is planned with placeholder settings (``exact`` False)."""
    sel = SP.read_json(os.path.join(out_root, "selection.json"), {}) or {}
    stages = [("opt_search", SP.opt_search_configs(design, out_root), True)]
    opt = sel.get("opt_tuned")
    opt_ph = opt or {SP.task_key(m, ds): {o: {} for o in design.optimizers}
                     for m, ds in design.tasks}
    stages.append(("sam_search", SP.sam_search_configs(design, out_root, opt_ph), bool(opt)))
    sam = sel.get("sam_tuned")
    sam_ph = sam or {o: {} for o in design.optimizers}
    exact = bool(opt and sam)
    stages.append(("headline", SP.headline_configs(design, out_root, opt_ph, sam_ph), exact))
    stages.append(("timing", SP.timing_configs(design, out_root, opt_ph, sam_ph), exact))
    return stages


def cmd_plan(design, out_root, args) -> int:
    workers = args.workers or SP.COST_MODEL_WORKERS
    print(f"design '{design.name}' -> {out_root}"
          + ("" if os.path.exists(_design_path(out_root)) else "   (not started)"))
    print(f"  tasks: {len(design.tasks)} ({', '.join(design.models)} x "
          f"{', '.join(design.datasets)}); reference task {'/'.join(design.reference)}")
    print(f"  searches: {design.search_epochs} epochs, seeds {list(design.search_seeds)}, "
          f"{design.opt_trials} trials per optimizer and task, {design.sam_trials} per sharpness "
          f"method and optimizer")
    print(f"  headline: {design.final_epochs} epochs, seeds {list(design.final_seeds)}\n")
    print(f"  {'stage':<12}{'runs':>7}{'complete':>10}   estimated at {workers} concurrent runs")
    total = left = upper = 0.0
    for name, configs, exact in _stage_configs(design, out_root):
        if name == "timing":
            have = SP.timing_rows(os.path.join(S.study_dir(out_root, "timing"), "timing.jsonl"))
            done_n = sum(1 for c in configs if SP.timing_key(c) in have) if exact else 0
            hours = SP.timing_hours(len(configs))           # one per GPU at a time, four GPUs
            rest = SP.timing_hours(len(configs) - done_n)
        else:
            done = CompletedRuns(configs) if exact else None
            todo = [c for c in configs if c not in done] if exact else configs
            done_n = len(configs) - len(todo)
            hours, rest = SP.stage_hours(configs, workers), SP.stage_hours(todo, workers)
            upper += SP.stage_hours(configs, workers, kl_as_soap=True) - hours
        total += hours
        left += rest
        note = "" if exact else "   (built once the stage before it is selected)"
        print(f"  {name:<12}{len(configs):>7}{done_n:>10}   {SP.fmt_hours(hours):>8}"
              f"   left {SP.fmt_hours(rest)}{note}")
    print(f"\n  total about {SP.fmt_hours(total)} ({total / 24:.1f} days); left about "
          f"{SP.fmt_hours(left)}")
    print("  The estimate is fitted to the run times recorded on the four-H100 node of the "
          "published study at 32\n  concurrent runs. It is rough: expect three quarters to one "
          "and a quarter of it there, and more on a\n  slower node. Runs made again after a "
          "failure are not in it.")
    if upper > 0.05:
        print(f"  The KL optimizers are costed at their recorded speed. Here they also "
              f"precondition the convolution\n  kernels, which the estimate leaves out: if that "
              f"makes them as slow as SOAP, the total is about\n  {SP.fmt_hours(total + upper)} "
              f"({(total + upper) / 24:.1f} days).")
    return 0


# --------------------------------------------------------------------------------------------
def _prepare_data(design, log) -> None:
    """Make sure every dataset is on disk before any run starts, downloading a missing one here,
    in one process (runs that download the same archive at once can corrupt it)."""
    from optframework.data import DATASETS, _torchvision_dataset

    root = design.common["data_root"]
    for name in design.datasets:
        if name == "synthetic":
            continue
        spec = DATASETS[name]
        try:
            for train in (True, False):
                _torchvision_dataset(name, spec, root, train, False, False)
            continue
        except Exception:
            log(f"[preflight] {name} is not in {root}; downloading it")
        try:
            for train in (True, False):
                _torchvision_dataset(name, spec, root, train, False, True)
        except Exception as e:
            raise Refused(
                f"supplementary_runs: error: dataset '{name}' is not in {root} and could not be "
                f"downloaded ({type(e).__name__}: {e}). Put it there (torchvision layout) or "
                f"pass --data-root.") from None


def _prepare_kl(design, log) -> None:
    """The KL optimizers' file is not in the repository (unlicensed upstream): fetch it if it is
    missing, and check that it is the file this framework verifies."""
    if not any(o.startswith("kl-") for o in design.optimizers):
        return
    from optframework import fetch_kl
    from optframework.optimizers import _import_kl

    if not fetch_kl.kl_available():
        log("[preflight] optframework/_kl.py is missing; fetching it "
            "(python -m optframework.fetch_kl)")
        try:
            fetch_kl.fetch()
        except BaseException as e:      # fetch reports through SystemExit as well
            log(f"[preflight] fetch failed: {type(e).__name__}: {e}")
    try:
        _import_kl()
    except Exception as e:
        raise Refused(
            f"supplementary_runs: error: the KL optimizers are not usable ({type(e).__name__}: "
            f"{e}). Run `python -m optframework.fetch_kl` on a machine with internet access and "
            f"copy optframework/_kl.py here.") from None


def _tail(path: str, lines: int = 25) -> str:
    try:
        with open(path, errors="replace") as f:
            return "".join(f.readlines()[-lines:])
    except OSError:
        return "(no output recorded)"


def _health_check(design, out_root, log):
    """The machine check that follows failed runs (``supplementary.run_stage``): one plain
    two-epoch run on each GPU at the same time. A GPU whose run fails gets a second one, and only
    a GPU that fails both counts as failed. Returns the GPUs that passed; without GPUs, ``[]`` if
    the run passed; ``None`` if nothing passed."""
    from concurrent.futures import ThreadPoolExecutor

    log_dir = os.path.join(out_root, "logs", "preflight")
    index = os.path.join(S.study_dir(out_root, "preflight"), "index.jsonl")
    rounds = itertools.count()

    def passes(job):
        cfg, gpu = job
        try:
            before = SP.row_counts(index)
            outcome = run_configs([cfg], workers=1, gpus=None if gpu is None else [gpu],
                                  runs_per_gpu=1, resume=False, progress=False, timeout=900,
                                  log_dir=log_dir, die_with_parent=True, catch_errors=True)
            return not SP.check_failures([cfg], dict(outcome), index, before)
        except Exception as e:                 # the check itself could not be made
            log(f"[health] check run not made: {type(e).__name__}: {e}")
            return False

    def probe(devices):
        # Fresh seeds every time, so each check run has a record of its own.
        cfgs = SP.probe_configs(design, out_root, len(devices),
                                first_seed=1000 + 100 * next(rounds))
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            return list(pool.map(passes, zip(cfgs, devices)))

    def check(gpus):
        devices = list(gpus) if gpus else [None]
        log(f"[health] checking the machine after failed runs: {len(devices)} check run(s)")
        ok = dict(zip(devices, probe(devices)))
        again = [dev for dev in devices if not ok[dev]]
        if again:
            log("[health] the check run failed" + (f" on GPU(s) {again}" if gpus else "")
                + "; making it once more before deciding")
            ok.update(zip(again, probe(again)))
        usable = [dev for dev in devices if ok[dev]]
        if not usable:
            return None
        return [] if not gpus else usable

    return check


def _canary(design, out_root, gpus, workers, per_gpu, health, log) -> None:
    """Two-epoch check runs: every optimizer on every task, and every sharpness method under
    every optimizer. A broken environment, or a combination that cannot run or that diverges at
    the builders' defaults, fails here, in the first minutes, with the failing run's own output.

    Check runs that fail are made once more, after a check of the machine: a GPU that fails
    that check is taken out of ``gpus`` (in place), so the launch goes on with the others. Only
    check runs that fail both times refuse the launch."""
    configs = SP.canary_configs(design, out_root)
    log_dir = os.path.join(out_root, "logs", "preflight")
    index = os.path.join(S.study_dir(out_root, "preflight"), "index.jsonl")

    def attempt(cfgs):
        before = SP.row_counts(index)
        n = max(1, min(len(cfgs), per_gpu * len(gpus) if gpus else workers))
        outcomes = run_configs(cfgs, workers=n, gpus=list(gpus) or None,
                               runs_per_gpu=per_gpu if gpus else 1, resume=False, progress=False,
                               timeout=1800, log_dir=log_dir, die_with_parent=True,
                               catch_errors=True)
        why = dict(SP.check_failures(cfgs, dict(outcomes), index, before))
        return [c for c in cfgs if c.run_id() in why], why

    log(f"[preflight] {len(configs)} check runs of two epochs (every optimizer on every task, "
        f"every sharpness method under every optimizer)")
    t0 = time.time()
    bad, why = attempt(configs)
    if bad:
        first = bad[0].run_id()
        log(f"[preflight] {len(bad)} of {len(configs)} check runs failed. The first, {first}: "
            f"{why[first]}. Its output:\n" + _tail(os.path.join(log_dir, first + ".log")))
        usable = health(list(gpus))            # a failed GPU fails whatever is handed to it
        if usable is None:
            raise Refused(
                "supplementary_runs: error: the check runs failed, and so did a plain run on "
                + ("every GPU" if gpus else "this machine") + f"; nothing was started. Their "
                f"output is in {log_dir}. Fix the cause and run the same command again.")
        lost = [g for g in gpus if g not in usable]
        if lost:
            gpus[:] = [g for g in gpus if g in usable]
            log(f"[preflight] WARNING: GPU(s) {lost} failed a plain check run and are not used "
                f"in this launch. Continuing on GPU(s) {list(gpus)}.")
        log(f"[preflight] making the {len(bad)} failed check run(s) once more")
        bad, why = attempt(bad)
    if bad:
        shown = "; ".join(f"{c.run_id()}: {why[c.run_id()]}" for c in bad[:3])
        raise Refused(
            f"supplementary_runs: error: {len(bad)} check run(s) failed twice ({shown}"
            f"{'; ...' if len(bad) > 3 else ''}); nothing was started. Their output is in "
            f"{log_dir}. Fix the cause and run the same command again."
            + (" (`--gpus` chooses the GPUs that are used.)" if gpus else ""))
    log(f"[preflight] all check runs passed in {time.time() - t0:.0f} s")


def _launch_record(design, out_root, gpus, workers, args) -> dict:
    import torch

    from optframework.train import code_version

    names = _visible_gpus()
    return {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "host": platform.node(),
            "argv": sys.argv[1:], "code_version": code_version(), "torch": torch.__version__,
            "python": platform.python_version(), "cpu_threads": _cpu_threads(),
            "gpus": [names[g] if g < len(names) else "unknown" for g in gpus],
            "workers": workers}


def _stop_on_signal(log) -> None:
    """Make Ctrl-C and SIGTERM end the launcher at once. Without this the launcher would first
    work through its whole queue: the pool that runs the queue only returns when it is empty.
    The runs in progress end with the launcher (``die_with_parent``); nothing recorded is lost."""
    def stop(signum, frame):
        try:
            log(f"\n=== stopped (signal {signum}). Run the same command again to continue. ===")
        finally:                               # whatever the message does, the launcher ends
            os._exit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop)


def _selection_path(out_root: str) -> str:
    return os.path.join(out_root, "selection.json")


def _work_left(design, out_root, attempts) -> bool:
    """Whether this launch has anything to run: a selection is still to be made, or a headline
    run or a timing measurement is neither recorded nor given up."""
    sel = SP.read_json(_selection_path(out_root), {}) or {}
    if not ("opt_tuned" in sel and "sam_tuned" in sel):
        return True
    head = SP.headline_configs(design, out_root, sel["opt_tuned"], sel["sam_tuned"])
    done = CompletedRuns(head)
    if any(c not in done and not attempts.given_up(c) for c in head):
        return True
    have = SP.timing_rows(os.path.join(S.study_dir(out_root, "timing"), "timing.jsonl"))
    return any(SP.timing_key(c) not in have and not attempts.given_up(c)
               for c in SP.timing_configs(design, out_root, sel["opt_tuned"], sel["sam_tuned"]))


def run(design, stored, out_root, args, handle_signals: bool = False) -> int:
    """Run the study in ``out_root`` as far as it can go; returns the exit status."""
    log = Log(os.path.join(out_root, "launcher.log"))
    if handle_signals:
        _stop_on_signal(log)
    try:
        return _run(design, stored, out_root, args, log)
    except Refused as e:               # the caller prints it; the log keeps it too
        log.record(f"=== refused: {e} ===")
        raise
    except Exception as e:             # an error of the launcher itself, not of a run
        log(f"\n=== stopped by an error of the launcher itself ({type(e).__name__}: {e}). "
            f"Nothing recorded is lost, and the same command continues once the cause is fixed. "
            f"===\n{traceback.format_exc()}")
        return EXIT_STOPPED


def _run(design, stored, out_root, args, log) -> int:
    where = os.path.abspath(out_root)
    log(f"=== supplementary study '{design.name}' -> {out_root}"
        + ("" if where == out_root else f" ({where})") + " ===")
    if stored:                         # before anything in the directory is changed
        _check_plan(design, stored, out_root, args, log)
    attempts = SP.Attempts(os.path.join(out_root, "attempts.json"), limit=args.max_attempts)
    if args.retry_failed:
        # A search whose selection is frozen is not run again, so its failures stay on record.
        sel = SP.read_json(_selection_path(out_root), {}) or {}
        keep = [name for name, key in (("opt_search", "opt_tuned"), ("sam_search", "sam_tuned"))
                if key in sel]
        log(f"[launch] --retry-failed: forgot the failures of {attempts.reset(keep)} run(s)"
            + (f" (kept those of {', '.join(keep)}, whose selection is frozen)" if keep else ""))
    work = _work_left(design, out_root, attempts)

    # Nothing left to run needs no GPU: the command then only reports and rebuilds the tables.
    gpus = _gpus(args, design) if work else []
    workers = _workers(args, gpus)
    per_gpu = max(1, math.ceil(workers / len(gpus))) if gpus else 1
    launch = _launch_record(design, out_root, gpus, workers, args)
    cv = launch["code_version"]
    code = (cv.get("git_commit") or "")[:12] + ("+dirty" if cv.get("git_dirty") else "") \
        or "src:" + cv["source_sha256"][:12]
    log(f"[launch] code {code}; {len(gpus)} GPU(s)"
        + (f" ({', '.join(sorted(set(launch['gpus'])))})" if gpus else "")
        + f"; {workers} concurrent runs; {launch['cpu_threads']} CPU threads")
    if stored:
        first = stored.get("code_version")
        if first and first != code:
            log(f"[launch] note: this directory was started with code {first}; the plan is "
                f"unchanged, and every run records the code it ran")
        then, now = sorted(set(stored.get("gpus") or [])), sorted(set(launch["gpus"]))
        if then and now and then != now:
            log(f"[launch] WARNING: this directory was started on {then}; runs made now, on "
                f"{now}, are not comparable in time")
    with open(os.path.join(out_root, "launches.jsonl"), "a") as f:
        f.write(json.dumps(launch, default=str) + "\n")
    if design.name == "supplementary" and gpus and (
            len(gpus) != 4 or any("H100" not in n for n in launch["gpus"])):
        log("[launch] note: the study was sized for four H100s; on this machine the time "
            "estimate does not apply")

    timeout = args.run_timeout_hours * 3600.0
    t_start = time.time()
    reports = []
    flags = []                         # what the last lines repeat about the selections
    health = _health_check(design, out_root, log)

    def stage(name, configs):
        r = SP.run_stage(name, configs, workers=workers, gpus=gpus, attempts=attempts,
                         timeout=timeout, log_dir=os.path.join(out_root, "logs", name), log=log,
                         health=health, runs_per_gpu=per_gpu if gpus else None)
        reports.append(r)
        log(f"[{name}] done: {r.complete}/{r.total} runs complete"
            + (f", {len(r.given_up)} left out" if r.given_up else "")
            + (f"; {r.ran} run now in {SP.fmt_hours(r.seconds / 3600)}" if r.ran else ""))
        return r

    def search(name, key, select, configs):
        """A search stage and its selection. The selection is made once, from the finished stage,
        and frozen; from then on it is reused and the stage is not run again (its runs could no
        longer change anything)."""
        path = _selection_path(out_root)
        sel = SP.read_json(path, {}) or {}
        if key in sel:
            unique = SP._unique_experiments(configs)
            done = CompletedRuns(unique)
            n = sum(1 for c in unique if c in done)
            log(f"[{name}] its selection ({key}) is frozen: reused, and the stage is not run "
                f"again ({n}/{len(unique)} runs recorded)")
            reports.append(SP.StageReport(
                name=name, total=len(unique), complete=n,
                given_up=[c.run_id() for c in unique if c not in done]))
            flags.extend(sel.get("provenance", {}).get(key, {}).get("notes", []))
            return sel[key]
        report = stage(name, configs)
        tuned, notes = select(design, out_root, configs)
        for n in notes:
            log(f"[selection] note: {n}")
        flags.extend(notes)
        sel[key] = tuned
        sel.setdefault("provenance", {})[key] = {
            "frozen": time.strftime("%Y-%m-%d %H:%M:%S"), "runs": report.total,
            "complete": report.complete, "left_out": report.given_up, "notes": notes,
            "rule": "highest mean validation accuracy over the search seeds, among the trials "
                    "whose every seed is recorded; a trial with diverged seeds is selected only "
                    "if every trial has at least as many"}
        sel["design"] = design.name
        SP.write_json(path, sel)
        log(f"[selection] {key} selected and frozen in {path}")
        return tuned

    try:
        if work:
            _prepare_data(design, log)
            _prepare_kl(design, log)
            if not args.no_preflight:
                _canary(design, out_root, gpus, workers, per_gpu, health, log)
        else:
            log("[launch] every run of the study is recorded or was left out: nothing is "
                "started, and the tables are rebuilt")
        if not stored:
            # Written once the check runs have passed: a launch that could not start leaves no
            # design behind for the next one to be held to.
            SP.write_json(_design_path(out_root), {
                "design": design.to_json(), "fingerprint": SP.plan_fingerprint(design, out_root),
                "started": launch["when"], "code_version": code, "gpus": launch["gpus"]})

        cfg1 = SP.opt_search_configs(design, out_root)
        opt_tuned = search("opt_search", "opt_tuned", SP.select_optimizers, cfg1)
        cfg2 = SP.sam_search_configs(design, out_root, opt_tuned)
        sam_tuned = search("sam_search", "sam_tuned", SP.select_sams, cfg2)
        stage("headline", SP.headline_configs(design, out_root, opt_tuned, sam_tuned))

        cfg4 = SP.timing_configs(design, out_root, opt_tuned, sam_tuned)
        r = SP.run_timing(cfg4, os.path.join(S.study_dir(out_root, "timing"), "timing.jsonl"),
                          gpus, attempts=attempts,
                          log_dir=os.path.join(out_root, "logs", "timing"), log=log, health=health)
        reports.append(r)
        log(f"[timing] done: {r.complete}/{r.total} cells measured"
            + (f", {len(r.given_up)} left out" if r.given_up else ""))
    except SP.StageFailed as e:
        log(f"\n=== stopped: {e}. Nothing recorded is lost, and no run was counted as failed "
            f"for it. Look at the output under {os.path.join(out_root, 'logs')}, fix the cause "
            f"and run the same command again. ===")
        return EXIT_STOPPED
    except SP.SelectionError as e:
        log(f"\n=== stopped: {e}. Nothing recorded is lost. The runs that failed are listed in "
            f"{attempts.path} and their output is under {os.path.join(out_root, 'logs')}. Fix "
            f"the cause and run `python supplementary_runs.py --retry-failed`. If those runs "
            f"cannot succeed, this search cannot supply the setting and the study cannot go on "
            f"as designed. ===")
        return EXIT_STOPPED

    tables_ok = True
    try:
        SP.write_tables(design, out_root, log=log)
    except Exception as e:             # the runs are recorded; the tables can be built again
        tables_ok = False
        log(f"[tables] WARNING: the tables could not be written ({type(e).__name__}: {e}); "
            f"`python supplementary_runs.py --tables` builds them from the recorded runs")
    # Runs a search was selected without stay left out: its selection is frozen.
    searches = [r for r in reports if r.name in ("opt_search", "sam_search") and r.given_up]
    kept = sum(len(r.given_up) for r in searches)
    left_out = sum(len(r.given_up) for r in reports) - kept
    log(f"\n=== study {'finished with runs left out' if left_out or kept else 'complete'} in "
        f"{SP.fmt_hours((time.time() - t_start) / 3600)} of this launch: "
        + ", ".join(f"{r.name} {r.complete}/{r.total}" for r in reports) + " ===")
    for note in flags:
        log(f"=== selection note: {note} ===")
    if left_out:
        log(f"=== {left_out} run(s) failed {args.max_attempts} times and were left out (see "
            f"{attempts.path} and {os.path.join(out_root, 'logs')}). `python "
            f"supplementary_runs.py --retry-failed` tries them again. ===")
    if kept:
        log(f"=== {kept} run(s) of {' and '.join(r.name for r in searches)} have no result: "
            f"they failed every attempt, and the selection was made without them "
            f"({_selection_path(out_root)} lists them). A frozen selection is kept, so they are "
            f"not tried again. ===")
    return EXIT_LEFT_OUT if left_out or kept or not tables_ok else EXIT_COMPLETE


def main(argv=None, handle_signals: bool = False) -> int:
    args = _parser().parse_args(argv)
    if args.max_attempts < 1:
        raise Refused("supplementary_runs: error: --max-attempts must be at least 1")
    if args.workers is not None and args.workers < 1:
        raise Refused("supplementary_runs: error: --workers must be at least 1")
    if args.run_timeout_hours <= 0:
        raise Refused("supplementary_runs: error: --run-timeout-hours must be positive")
    out_root = args.out_dir or (SMOKE_OUT if args.smoke else DEFAULT_OUT)
    design, stored = resolve_design(args, out_root)
    if args.plan:
        return cmd_plan(design, out_root, args)
    if args.tables:
        made = SP.write_tables(design, out_root)
        if not made:
            print(f"no recorded runs in {out_root} to tabulate")
        return EXIT_COMPLETE
    if stored and not args.accept_plan_change:   # refuse before the lock or the log is touched
        _check_plan(design, stored, out_root, args, log=None)
    try:
        with launcher_lock(out_root):
            return run(design, stored, out_root, args, handle_signals=handle_signals)
    except LauncherBusy as e:
        raise Refused(f"supplementary_runs: error: {e}") from None


if __name__ == "__main__":
    try:
        status = main(handle_signals=True)
    except Refused as e:
        print(e, file=sys.stderr)
        status = EXIT_REFUSED
    raise SystemExit(status)
