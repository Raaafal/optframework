"""Recompute every number the manuscript states inline, from the committed run records.

Run from the repository root::

    python paper/verify_claims.py

The tables and figures already regenerate from ``results*/`` with one command
(``python hpsearch.py tables|figures``, ``python paper/make_figures.py``). The *prose*
statistics did not: sentences such as "validation loss ends on average 0.12% above its
minimum" or "validation loss ends 5.6-11% above its lowest value" were
recomputed by hand at each revision, and several of them depend on a subsetting choice that
the sentence alone does not pin down -- the GPT-2 Large overfitting figures cover the four
non-SGD optimizers, the validation-loss rise is measured at the *end* of training
rather than at its worst point, and the sharpness-vs-ERM margin is SAM's, not that of
the best-ranked method. Reading a number off the wrong subset changes it by a factor of
three or more, so each claim below carries its subsetting rule in code.

The checks follow the 4,000-word text of the manuscript: every number and checkable fact in its
prose, its four tables, its figure captions and table notes, and the per-panel line of Fig. 2.
Statements that cannot be checked from the records or the code in this repository --
literature, the fetched KL file (``_kl.py``, absent from a fresh checkout), the Hugging Face GPT-2
configuration, the date of the pinned KL revision -- are not checked here. The groups that came
with the 4,000-word text reimplement the checks made when that text was written, so this file
needs no other script.

Every claim prints as PASS or FAIL against the manuscript's value, which is copied into this
script by hand: it does not read the manuscript's source, so a number changed there has to
be changed here too, or the check goes on testing the old one. Where the manuscript rounds, the
recomputed value is rounded to the printed digits and compared as text, so a stated value one unit
off in its last digit fails.

Every group of claims runs on its own (``GROUPS``, at the end, lists them with the number of claims
each checks); the first checks that every index row mirrors its per-run record and reports the result
its history gives.
A group that needs a package that is not installed (PyTorch for ``printed_commands``, ``kl_routing``
and ``augmentation``; pytest and the packages of requirements.txt that the tests import, PyTorch
among them, for ``test_suite``) is reported as SKIP, before any of its claims, and its claims as not
run; any other error in a group, ``SystemExit`` included (argparse and the printed commands report
their errors that way), is reported as CRASH and counts as a failure, and the remaining groups still
run. A package that is installed but fails to import is such an error: it crashes the group (or fails
the test claim), it does not skip it. Only a package that requirements.txt or requirements-llm.txt lists can skip a group, and only the
groups named above check for theirs; a group that names another package crashes, and so does a group
that imports a missing NumPy, SciPy or pandas, which every run needs. A group that checks another
number of claims than ``GROUPS`` gives it is a harness error, and so are a group function that
``GROUPS`` leaves out or lists twice and counts in ``GROUPS`` that do not add up to
``EXPECTED_CLAIMS``, the claim count the documentation gives (a skipped group's count is checked only
in a run that has its packages).
Exit status: 1 if any claim fails, a group crashes or a harness error occurs (and for a command line it
does not understand); 2 if nothing failed but a group was skipped (``--allow-skips`` turns that into 0);
0 when every claim ran and reproduced (and for ``--help``, which runs nothing). So this doubles as a
regression test on the records behind the manuscript. Run as a script, the file runs the claims in a
child process (itself again) and passes on the child's exit status only if the child's ``main()``
returned it: code under test that ends the process itself (``os._exit``, an exec that replaces it),
when imported or when called, would otherwise end the run with the status it gave, 0 included, before
the summary; here that run exits 1. The first process imports nothing outside the standard library,
so no code under test runs in it, and it ends with ``os._exit`` on every way out (an error or Ctrl-C
there exits 1), so nothing registered can change its status; a Python process that runs the file as
``__main__`` within itself (runpy, IPython's ``%run``) ends with it, so import it there and call
``main()``. A forked copy of the process that runs the claims (code under test that forks and carries
on in both processes) ends with exit status 1 at its next claim, before it prints another claim or a
summary. That process writes out what it has printed before each ``os.fork``, so a copy that
``os.fork`` made cannot print an earlier claim again (unless the claim was printed while another
thread forked; a fork that bypasses ``os.fork``, through ctypes, copies what was not yet written out),
and what a copy writes out before its next claim (output of the code under test, its group's other
lines when stdout is a terminal or unbuffered) still shows. Imported, ``main()`` runs the claims in
the calling process, without that guard, and can be called again.

Not checked here (beyond the literature, the fetched KL file, the Hugging Face configuration and the
KL revision's date named above): which pre-release ``final_code`` revision the supplementary
records' source digest identifies (covers the fetched ``_kl.py``; one digest is checked), the
"9,000 lines" with the fetched KL file, statements about what the optimizer code does internally
(the KL optimizers' float32 state, the guard against non-finite gradients, the hybrid optimizer's
AdamW fallback at the KL learning rate and weight decay, Momentum-SAM's own momentum buffer, ASAM's
rescaling of biases and the small additive constant it drops from Kwon et al.'s rescaling), the code
metadata table's "runs on Linux and Windows, with or without a GPU", and what the trainer does
internally (the sharpness probe's one fixed validation batch, its bit-for-bit restore of the weights
and which quantities it reports -- Table 4 reads its top eigenvalue; the schedule's once-per-epoch
update -- the records log one learning rate per epoch, and only the last over the first is checked,
which a per-step schedule logged at each epoch's start would match too; the footnote's bfloat16
evaluation, whose resolution is checked through the spacing of the perplexities, and its windows'
not overlapping, whose length is checked), what the text says the other modules offer (a sharpness
method that never inspects what it wraps; sampling on a grid -- every search's Sobol trials are
regenerated in ``printed_commands``; Pareto fronts and Tang et al.'s estimator in ``analysis``),
what the figures draw (Fig. 3's Pareto-front line and larger markers, the colors and marker shapes),
the reasons the text gives for its choices (note c's "for these two optimizers' wide test CIs"), the
list of supported datasets and the version floors, and the journal's limits that the source notes in
its comments (4,000 words; highlights of at most 85 characters).
Which 774M runs used activation checkpointing is not recorded; ``second_order_wall_clock`` states
the assignment it uses (study_limitations.md §6.8) and checks its memory signature.
"""
from __future__ import annotations

import collections
import glob
import importlib.util
import json
import os
import sys
import traceback


def _supervised(argv):
    """Run the claims in a child process (this file again, with this interpreter, its flags and the same
    arguments) and return the child's exit status only if the child's ``main()`` returned it, else 1. Code
    under test runs in the process that runs the claims, and code that ends that process itself
    (``os._exit``, or an exec that replaces it), when imported or when called, would end the run with
    whatever status it gave, 0 included, before the summary and the claims after it; the child writes the
    status ``main()`` returned to a file once it has returned, so a run that ended any other way, or whose
    file is gone or unreadable once the child has ended, exits 1."""
    import subprocess
    import tempfile
    fd, status = tempfile.mkstemp(prefix="verify_claims_", suffix=".status")
    os.close(fd)
    try:
        flags_of = getattr(subprocess, "_args_from_interpreter_flags", None)      # -I, -O, -W, -X ...
        if flags_of is None:
            print("(this Python does not report its interpreter flags: the child process runs without them)")
        flags = flags_of() if flags_of else []
        if getattr(sys.stdout, "write_through", False):  # -u, which those flags leave out (and -I or -E would
            flags.append("-u")                           # make the child ignore PYTHONUNBUFFERED)
        env = dict(os.environ, VERIFY_CLAIMS_STATUS=status)
        code = subprocess.run([sys.executable, *flags, os.path.abspath(__file__), *argv], env=env).returncode
        try:
            with open(status, encoding="utf-8") as f:
                reported = f.read()
        except (OSError, ValueError):                    # removed, or unreadable (a directory in its place, or
            reported = None                              # bytes that are not UTF-8 text); a removal is undone
                                                         # when the child then writes the status main() returned
    finally:
        try:
            os.remove(status)
        except OSError:
            try:
                os.rmdir(status)                         # a directory in its place, if it is empty
            except OSError:
                pass
    if reported != f"exit {code}":
        print(f"\nThe run ended with exit status {code} "
              + ("with no status file left to read (it was removed, or could not be read)" if reported is None else
                 f"after main() returned {reported.removeprefix('exit ')}" if reported else
                 "before main() returned (an error outside the claims, shown above, or code under test "
                 "that ended the process)")
              + ", so this run does not verify the manuscript.", flush=True)
        return 1
    return code


def _flush():
    """Write out what the standard streams hold; a stream that cannot be written (a closed pipe) is passed over."""
    for stream in (sys.stdout, sys.stderr, sys.__stdout__, sys.__stderr__):
        try:
            stream.flush()
        except BaseException:
            pass


def _end(code):
    """End this process with exit status ``code`` and nothing else: ``os._exit`` runs no exit handler, and a
    flush that fails (a closed pipe) does not keep it from being reached."""
    _flush()
    os._exit(code)


def _child_status():
    """The file this process writes its exit status to as the claims' child process (``_supervised``), or
    None when it is not that child. The variable is taken out of the environment, so the child's own
    children do not see it, and it counts only if it names an empty ``verify_claims_*.status`` file, as
    ``_supervised`` makes: a value left in the environment from anywhere else is ignored (the run is
    supervised as usual) and the file it names is not written."""
    path = os.environ.pop("VERIFY_CLAIMS_STATUS", None) or ""
    name = os.path.basename(path)
    if name.startswith("verify_claims_") and name.endswith(".status") and os.path.isfile(path) \
            and os.path.getsize(path) == 0:
        return path
    return None


# Run as a script, the claims run in a child process (_supervised). That is decided here, before anything
# outside the standard library is imported: NumPy and the package under test are imported only by the
# process that runs the claims, so code they run when imported (an os._exit, an atexit handler) cannot end
# this process or change its status; and this process ends with os._exit, which runs no handler at all, on
# every way out (an error here, or Ctrl-C, ends it with exit status 1).
_status = _child_status() if __name__ == "__main__" else None
if __name__ == "__main__" and _status is None and sys.executable:
    _code = 1
    try:
        _code = _supervised(sys.argv[1:])
    except BaseException:
        traceback.print_exc()
        print("\nThe supervising process stopped (traceback above), so this run does not verify the manuscript.")
    finally:
        _end(_code)
# The process that runs the claims (_stop_forked_copy): the claims' child process is fixed here, before the package
# under test is imported, since code run at its import could fork; imported, main() takes the process that calls it.
_claims_pid: list[int] = [os.getpid()] if _status else []
# A fork copies what this process has printed but not yet written out (stdout to a file or a pipe is block-buffered),
# and a copy that wrote it out would print those claims a second time; written out before each os.fork (the hook
# below, which a fork through ctypes bypasses), nothing is left to copy. (Imported, the calling process keeps this: it
# writes out its standard streams before each os.fork.)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_flush)

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from optframework import analysis as A  # noqa: E402

# The four non-SGD optimizers. SGD's language arm was searched a second time, in a revised space
# after its first left no working trial, and run on an A100 where everything else ran on H100s
# (study_limitations.md §2.21); unlike the others it has not begun to overfit by the fourth
# epoch. The manuscript's GPT-2 statistics that pool optimizers name these four.
NON_SGD_OPTS = ("adamw", "soap", "kl-soap", "kl-shampoo")
SECOND_ORDER = ("soap", "kl-soap", "kl-shampoo")
# The Conclusion names the leaders: "a second-order optimizer, SOAP or KL-SOAP, has the best mean rank".
SOAP_OR_KL_SOAP = ("soap", "kl-soap")
FIRST_ORDER = ("adamw", "sgd")
KL_OPTS = ("kl-soap", "kl-shampoo")
ACC = "test_acc_at_best_val"
PPL = "test_ppl_at_best_val"
# The supplementary vision run (supplementary_runs.py): every optimizer tuned on every task, every
# sharpness method under every optimizer on the reference task, then the main study's 280 cells on
# the main study's five seeds, and one timing of a training step per cell.
SUPP = os.path.join(ROOT, "results_supplementary")

_results: list[tuple[bool, str]] = []


def _stop_forked_copy():
    """End a forked copy of the process that runs the claims, silently and with exit status 1, before it
    prints another claim or a summary. Code under test that forks and carries on in both processes (from a
    group, or while it is imported) would otherwise run the remaining claims twice, and if the original ended
    itself, the copy's output, a summary included, would follow the supervising process's verdict."""
    if _claims_pid and os.getpid() != _claims_pid[0]:
        os._exit(1)


class _Skip(Exception):
    """A claim group needs an optional package that is not installed; its claims did not run."""


def _absent(module):
    """Is the top-level ``module`` missing here (not installed, so not importable)?"""
    try:
        return importlib.util.find_spec(module) is None
    except (ImportError, ValueError):
        return True


def _listed_packages():
    """The packages requirements.txt and requirements-llm.txt list, by import name (each listed
    distribution imports under its own name, '-' read as '_'). Option lines (-r, -e, --index-url)
    name no package."""
    import re
    listed = set()
    for req in ("requirements.txt", "requirements-llm.txt"):
        for line in open(os.path.join(ROOT, req), encoding="utf-8"):
            m = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9_.-]*)", line.split("#")[0])
            if m:
                listed.add(m.group(1).lower().replace("-", "_"))
    return listed


def _need(*modules):
    """Skip the calling group (before any of its claims) unless every module named is importable.
    Only a package the requirements files list can skip a group: naming another (a misspelling, or a
    module of this repository) is an error, which the harness reports as a crash."""
    unlisted = [m for m in modules if m.lower() not in _listed_packages()]
    if unlisted:
        raise RuntimeError(f"_need names {', '.join(unlisted)}, which no requirements file lists")
    missing = [m for m in modules if _absent(m)]
    if missing:
        raise _Skip("needs " + ", ".join(missing))


def check(claim: str, stated, got, tol=0.0, fmt="{:.4g}") -> None:
    """Compare a recomputed value against the manuscript's, and record the verdict."""
    _stop_forked_copy()
    if isinstance(stated, str) or isinstance(got, str):
        ok = str(stated) == str(got)
    else:
        ok = abs(float(got) - float(stated)) <= tol
    _results.append((ok, claim))
    s = stated if isinstance(stated, str) else fmt.format(stated)
    g = got if isinstance(got, str) else fmt.format(got)
    print(f"  [{'PASS' if ok else 'FAIL'}] {claim}\n         manuscript={s}  recomputed={g}")


def _runs(pattern):
    for f in glob.glob(os.path.join(ROOT, pattern)):
        d = json.load(open(f, encoding="utf-8"))
        yield d["config_flat"], d["history"], d["summary"]


RUN_ROOTS = ("results", "results_llm_h100", "results_calib", "results_rho_tuned", "results_anchor",
             "results_supplementary")
# The resource-usage fields train.py copies into a run's index row, when its record has them.
USAGE_IN_ROW = ("process_rss_gb", "process_peak_rss_gb", "system_memory_used_gb", "gpu_peak_mem_allocated_gb",
                "gpu_peak_mem_reserved_gb", "gpu_mem_used_gb")


def _run_records(roots=RUN_ROOTS):
    """Every run record (a JSON file with a configuration and a history) under the named roots, at any
    depth (search, evaluation, superseded and preflight runs alike), as (root, path, record)."""
    for root in roots:
        for f in sorted(glob.glob(os.path.join(ROOT, root, "**", "*.json"), recursive=True)):
            d = json.load(open(f, encoding="utf-8"))
            if isinstance(d, dict) and "config" in d and "history" in d:
                yield root, f, d


def _rows(*parts):
    """The rows of one study's ``index.jsonl`` (or any JSON-lines file) under ROOT."""
    return [json.loads(l) for l in open(os.path.join(ROOT, *parts), encoding="utf-8") if l.strip()]


def _finite(items, key=lambda v: v):
    """The items whose value (``key``) is a finite number, and a note for the recomputed value saying
    how many were not (empty when none). Python's min, max and sorted skip or keep a NaN depending on
    where it sits, so a run or trial without a result could drop out of a range or a selection unseen;
    with the note the claim fails instead."""
    import math
    items = list(items)
    fin = [x for x in items if isinstance(key(x), (int, float)) and not isinstance(key(x), bool) and math.isfinite(key(x))]
    return fin, "" if len(fin) == len(items) else f" ({len(items) - len(fin)} of {len(items)} not finite)"


def _finite_col(df, col):
    """A note for the recomputed value saying how many of a frame's ``col`` values are not finite (empty
    when none). pandas' means, maxima, minima and pivots skip a NaN, so a seed or a whole cell without a
    result would drop out of a statistic unseen; with the note the claim fails instead."""
    k = len(df) - len(_finite(df[col].tolist())[0])
    return f" ({k} of {len(df)} {col} values not finite)" if k else ""


def _full_curve(cf, h, key):
    """A run's ``key`` at every epoch its configuration sets, each a finite number, or None. Each epoch must be
    logged once, numbered from 0 in order: an epoch that is missing (one logged twice in its place included), or
    whose value is not finite, could have been the lowest or the last, so a claim built on the curve counts such
    a run in a note and fails rather than read the other epochs."""
    v = [e.get(key) for e in h]
    return (v if len(v) == cf.get("epochs") and [e.get("epoch") for e in h] == list(range(len(v)))
            and len(_finite(v)[0]) == len(v) else None)


def _ppl_resolution():
    """The evaluation resolution of the language headline's test perplexity, per model size, in percent:
    the smallest relative gap between distinct reported values of the fine-tuning optimizers (SGD's
    losses sit in another binade). Each evaluation batch's mean loss is a bfloat16 value, so a run's
    perplexity lands on a lattice whose finest spacing depends on the batch size per model scale. The
    footnote's steps are checked against it (``section3_details``), and a gap below a tenth of it
    counts as a tie where the Limitations say so (``epoch_rule``)."""
    raw = _rows("results_llm_h100", "headline", "index.jsonl")
    M = "test_ppl_at_best_val"
    out = {}
    for model in ("gpt2", "gpt2-medium", "gpt2-large"):
        vals = sorted({round(r[M], 6) for r in raw if r["model"] == model and r["optimizer"] in NON_SGD_OPTS
                       and r.get(M) is not None and np.isfinite(r[M])})
        out[model] = min(100 * (b / a - 1) for a, b in zip(vals, vals[1:]))
    return out


def _at_extreme(ranks, last=False):
    """The names at the best (lowest) mean rank, or at the worst with ``last``, joined by "=": an exact
    tie (at nine decimals) lists every tied name rather than whichever comes first. A value that is not
    finite is named instead, so the claim fails."""
    r = {k: round(float(v), 9) for k, v in ranks.items()}
    bad = sorted(k for k, v in r.items() if not np.isfinite(v))
    if bad:
        return "not finite: " + ", ".join(bad)
    x = max(r.values()) if last else min(r.values())
    return "=".join(sorted(k for k, v in r.items() if v == x))


def _ranked(ranks, n):
    """The first ``n`` places of a ranking (lowest value first), comma-separated: names tied at nine
    decimals share a place, joined by "=", and a tie across the n-th place lists every tied name. A
    value that is not finite is named instead, so the claim fails."""
    r = {k: round(float(v), 9) for k, v in ranks.items()}
    bad = sorted(k for k, v in r.items() if not np.isfinite(v))
    if bad:
        return "not finite: " + ", ".join(bad)
    places, taken = [], 0
    for x in sorted(set(r.values())):
        if taken >= n:
            break
        tied = sorted(k for k, v in r.items() if v == x)
        places.append("=".join(tied))
        taken += len(tied)
    return ",".join(places)


def _frame(*parts):
    import pandas as pd
    return pd.DataFrame(_rows(*parts))


def _seed_gains(df):
    """Seed-paired gain of every sharpness method over ERM in each (model, dataset, optimizer) group,
    in percentage points of accuracy: mean, 95% Student-t interval and p value of the paired differences. Each
    vision headline cell holds one configuration, so these are the cells' validation-selected values."""
    import pandas as pd
    from scipy import stats as _st
    p = df.pivot_table(index=["model", "dataset", "optimizer", "seed"], columns="sam", values=ACC) * 100
    out = []
    for s in [c for c in p.columns if c != "erm"]:
        for key, x in (p[s] - p["erm"]).groupby(level=[0, 1, 2]):
            n, mu = x.count(), x.mean()
            se = x.std() / np.sqrt(n)
            half = _st.t.ppf(0.975, n - 1) * se
            out.append((*key, s, mu, mu - half, mu + half, 2 * _st.t.sf(abs(mu / se), n - 1)))
    return pd.DataFrame(out, columns=["model", "dataset", "optimizer", "sam", "g", "lo", "hi", "p"])


def _bh_rejected(p, q=0.05):
    """Benjamini-Hochberg at level ``q``: a boolean mask of the rejected hypotheses. A NaN p-value (a
    group whose values are constant) still counts as a hypothesis and is never rejected."""
    p = np.asarray(p, dtype=float)
    ps = np.sort(p)
    k = np.where(ps <= q * np.arange(1, len(ps) + 1) / len(ps))[0]
    return p <= ps[k.max()] if len(k) else np.zeros(len(p), bool)


# --------------------------------------------------------------------------------------------
def records_agree():
    """The records the checks read agree with one another. Most checks read a study's ``index.jsonl``,
    some the per-run JSON files and their epoch-by-epoch history. Every row of every index under the run
    roots (evaluation, search, superseded, preflight, calibration, larger-radius and anchor runs) must
    have its run file beside it, and every run file there its row, and the row must mirror the file:
    it holds every key of the file's flat configuration, every field of its summary and the memory
    fields the trainer copies from its resource usage (``train.py`` writes them all into the row), so
    that every configured hyperparameter has its column, and every field it shares with the
    file's summary, resource usage, GPU and CPU names and code version is the same value. Each
    hyperparameter column holds the run's configured value, which must equal the one the trainer
    resolved, but for SAF's KL start: the trainer moves it to no earlier than SAF's look-back, the file
    keeps both, and the supplementary run's rows must hold the resolved value, the others the
    configured one. The file's nested configuration, which some checks read (the KL runs' kernel view,
    the supplementary run's batch sizes and settings), must agree with its flat one
    (``Config.flat_dict``): every flat key holds the nested value, and every optimizer and sharpness
    hyperparameter has its flat key (a nested setting the flat one does not copy, such as the output
    directory, has nothing to agree with). And every run's result must be its history's: a run that
    completed every epoch with some finite validation accuracy is selected at the first epoch of highest
    validation accuracy (``train.py`` selects on it in both domains), and the row and the file report
    that epoch's validation accuracy, test accuracy and, for a language run (one whose history, row or
    summary holds perplexity, or whose model is a GPT-2), validation and test perplexity, which that
    epoch of the history must hold, as numbers (some language runs' are not finite); a run that stopped
    early (diverged) or never had a finite validation accuracy has no result: best epoch -1, no finite
    metric, in the row and in the file, and the diverged flag where the record has one (``train.py``
    sets it in both cases)."""
    print("\n== The index files mirror the run files, and each run's result is its history's (every indexed run) ==")
    import math

    def same(a, b):                                      # exactly equal; NaN equals NaN; lists item by item
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
            return True
        num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)
        return a == b and (type(a) is type(b) or (num(a) and num(b)))

    def number(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool)

    def finite(v):
        return number(v) and math.isfinite(v)
    n = mirrored = resulted = 0
    off = []
    for root in RUN_ROOTS:
        for idx in sorted(glob.glob(os.path.join(ROOT, root, "**", "index.jsonl"), recursive=True)):
            d = os.path.dirname(idx)
            rows = [json.loads(l) for l in open(idx, encoding="utf-8") if l.strip()]
            files = {os.path.splitext(os.path.basename(f))[0] for f in glob.glob(os.path.join(d, "sam=*.json"))}
            ids = collections.Counter(r["run_id"] for r in rows)
            for rid in sorted(files - set(ids)):          # a run file without its row
                n += 1
                off.append(rid)
            for row in rows:
                n += 1
                rid = row["run_id"]
                if rid not in files or ids[rid] > 1:
                    off.append(rid)
                    continue
                rec = json.load(open(os.path.join(d, rid + ".json"), encoding="utf-8"))
                md, summ, cf, hist = rec["metadata"], rec["summary"], rec["config_flat"], rec["history"]
                usage, hw, cv = md.get("resource_usage", {}), md.get("hardware", {}), md.get("code_version")
                resolved = {**{f"optimizer.{k}": v for k, v in md.get("effective_optimizer_hparams", {}).items()},
                            **{f"sam.{k}": v for k, v in md.get("effective_sam_hparams", {}).items()}}
                fallback = (md.get("effective_optimizer_param_groups") or [{}])[-1]
                named = {"gpu_name": (hw.get("gpu") or [{}])[0].get("name"), "cpu_model": (hw.get("cpu") or {}).get("model")}
                if isinstance(cv, dict):
                    named["code_version"] = (cv["git_commit"][:12] + ("+dirty" if cv.get("git_dirty") else "")
                                             if cv.get("git_commit") else "src:" + cv["source_sha256"][:12])
                # the row holds every flat configuration key and summary field and the memory fields the
                # trainer copies (train.py writes them all into it), so each configured value is compared below
                mirror = (all(k in row for k in cf) and all(k in row for k in summ)
                          and all(k in row for k in USAGE_IN_ROW if k in usage))
                # the nested configuration agrees with the flat one (Config.flat_dict): each flat key holds the
                # nested value, and each optimizer and sharpness hyperparameter has its flat key
                conf = rec["config"]
                hps = {"optimizer.": conf.get("optimizer_hparams") or {}, "sam.": conf.get("sam_hparams") or {}}
                for k, v in cf.items():
                    pre = next((p for p in hps if k.startswith(p)), None)
                    src, name = (hps[pre], k[len(pre):]) if pre else (conf, k)
                    mirror &= name in src and same(v, src[name])
                mirror &= all(p + name in cf for p, hp in hps.items() for name in hp)
                for k, v in row.items():
                    if k in summ:
                        mirror &= same(v, summ[k])
                    elif k in usage:
                        mirror &= same(v, usage[k])
                    elif k in named:
                        mirror &= same(v, named[k])
                    elif k.startswith("fallback."):
                        mirror &= k[9:] in fallback and same(v, fallback[k[9:]])
                    elif k in cf and k in resolved and not same(cf[k], resolved[k]):
                        # only SAF's KL start is resolved to another value (no earlier than its look-back); the
                        # supplementary run's rows hold the resolved value, every other root's the configured one
                        mirror &= (k == "sam.kl_start_epoch" and row.get("sam") == "saf"
                                   and same(v, resolved[k] if root == "results_supplementary" else cf[k]))
                    elif k in cf or k in resolved:
                        mirror &= same(v, cf[k] if k in cf else resolved[k])
                    elif k in md:
                        mirror &= same(v, md[k])
                    # anything else (the run_id, or a field an older record keeps nowhere) has no counterpart
                accs = [h["val_acc"] for h in hist if finite(h["val_acc"])]
                flag = summ.get("diverged")                  # a boolean where the record has one (0 == False)
                if len(hist) == cf["epochs"] and accs:
                    best = next(h for h in hist if h["val_acc"] == max(accs))
                    want = {"best_epoch": best["epoch"], "best_val_acc": best["val_acc"], "test_acc_at_best_val": best["test_acc"]}
                    # a language run: its history, row or summary holds perplexity, or its model is a GPT-2
                    if (any(k in h for h in hist for k in ("val_ppl", "test_ppl"))
                            or any(k in x for x in (row, summ) for k in ("test_ppl_at_best_val", "val_ppl_at_best_val"))
                            or str(cf.get("model", "")).startswith("gpt2")):
                        want.update(test_ppl_at_best_val=best.get("test_ppl"), val_ppl_at_best_val=best.get("val_ppl"))
                    # the history holds every value, a number (a language run's perplexity is not always finite)
                    result = (all(number(v) for v in want.values())
                              and all(k in x and same(x[k], v) for x in (row, summ) for k, v in want.items())
                              and (flag is None or flag is False))
                else:
                    result = (row["best_epoch"] == summ["best_epoch"] == -1 and (flag is None or flag is True)
                              and not any(finite(x.get(k)) for x in (row, summ)
                                          for k in ("best_val_acc", "test_acc_at_best_val", "test_ppl_at_best_val",
                                                    "val_ppl_at_best_val")))
                mirrored += mirror
                resulted += result
                if not (mirror and result):
                    off.append(rid)
    check("every indexed run's row and run file exist together and the row mirrors the file (it holds every flat "
          "configuration key and summary field, and every field they share is the same: results, timings, memory, GPU, "
          "code version, hyperparameters, "
          "the configured value equal to the resolved one but for SAF's KL start, resolved in the supplementary run's "
          "rows; every flat configuration key holding the nested value), and its result is its history's "
          "(the first epoch of highest validation accuracy, with perplexity for a language run; none for a run that "
          "stopped early or never had a finite validation accuracy)", "8428 of 8428 runs mirror their files; 8428 of 8428 results are their "
          "histories'", f"{mirrored} of {n} runs mirror their files; {resulted} of {n} results are their histories'"
          + (f" (e.g. {off[0]})" if off else ""))

def study_totals():
    print("\n== Main-study totals (Table 2, rows 'Runs and GPUs' and 'Code version in the records'; Section 5) ==")
    # Named roots, not a `results*` glob: the published study roots are exactly these three.
    # A glob also matches directories a *reader* creates -- a trial run written to
    # `./results_smoke`, say -- which would silently add runs to these totals and fail the check
    # on an unchanged manuscript.
    # A superseded study is excluded by name, wherever it lies (today one level deeper, under
    # superseded/, which the pattern below does not reach either).
    paths = sorted(
        p
        for root in ("results", "results_llm_h100")
        for p in glob.glob(os.path.join(ROOT, root, "*", "index.jsonl"))
        if "superseded" not in os.path.relpath(p, ROOT).split(os.sep)
    )
    paths.append(os.path.join(ROOT, "results_calib", "index.jsonl"))
    n = hrs = lang_n = lang_h = untimed = 0
    gpus = set()

    def setting(r):                                     # what a run was: method, optimizer, model, seed, radius
        return (r.get("sam"), r.get("optimizer"), r.get("model"), r.get("seed"), r.get("sam.rho"))
    counted = set()
    for p in dict.fromkeys(paths):                      # de-duplicate, keep order
        if not os.path.exists(p):
            continue
        rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        timed, _ = _finite(rows, key=lambda r: r.get("total_seconds"))
        untimed += len(rows) - len(timed)                   # a run without a finite time is reported, not counted as 0
        h = sum(r["total_seconds"] for r in timed) / 3600
        n += len(rows)
        hrs += h
        counted |= {setting(r) for r in rows}
        if os.path.relpath(p, ROOT).split(os.sep)[0] in ("results_llm_h100", "results_calib"):
            lang_n += len(rows)                         # the GPT-2 runs: the language study
            lang_h += h
        gpus |= {("A100" if "A100" in str(r.get("gpu_name")) else "H100" if "H100" in str(r.get("gpu_name"))
                  else str(r.get("gpu_name"))) for r in rows}
    # "3,377 runs", among them the six GPT-2 355M runs in results_calib/ that set the language
    # horizon (study_limitations.md §2.28).
    check("3,377 runs in total", 3377, n, fmt="{:.0f}")
    check("...on A100 and H100 GPUs", "A100,H100", ",".join(sorted(gpus)))
    check("about 1,498 run-hours", "1,498", f"{hrs:,.0f}" + (f" ({untimed} runs without a finite time)" if untimed else ""))
    # Table 2, the same cell: "the 18 larger-radius language runs of Section 3.2 (about 18 run-hours)
    # are extra". They lie in results_rho_tuned/, a root of their own that none of the paths above
    # reads (study_limitations.md sections 2.22 and 2.28), and none of the records counted above is
    # a run of the same method, optimizer, model, seed and radius.
    extra = _rows("results_rho_tuned", "index.jsonl")
    check("...the 18 larger-radius language runs (about 18 run-hours) are extra",
          "18 runs; 18 run-hours; 0 of them among the counted records",
          f"{len(extra)} runs; {sum(r['total_seconds'] for r in extra) / 3600:.0f} run-hours; "
          f"{sum(setting(r) in counted for r in extra)} of them among the counted records")
    # Section 5: the language study "took 60% of the main study's run-hours with an eighth of its runs".
    check("the language study (the GPT-2 runs, the six calibrating ones included) took 60% of the main "
          "study's run-hours with an eighth of its runs", "60%; 1/8",
          f"{100 * lang_h / hrs:.0f}%; 1/{n / lang_n:.0f}")
    # "records carry the package, PyTorch and Python versions but no code revision": every
    # published record's metadata names all three versions, and no field anywhere in a record (its
    # configuration, summary and metadata, at any depth; the per-epoch history aside) names a
    # revision: a key with a word (split at separators and camelCase, case ignored) that starts with
    # git; that is rev, vcs, checksum, changeset, build or buildid, or sha or md5 with digits or "sum"
    # allowed after them (sha512, shasum, md5sum); or whose words run together contain commit, revision,
    # digest, hash, sha1, sha256 or changeset, or a version of the code, source or src (code_version,
    # the supplementary records' own field for it, CODE_VERSION, codeVersion, code_ver, srcVersion).
    # (Values are not scanned for hexadecimal strings: run identifiers end in one.)
    recs = [json.load(open(f, encoding="utf-8"))
            for root in ("results", "results_llm_h100", "results_calib")
            for f in glob.glob(os.path.join(ROOT, root, "**", "*.json"), recursive=True)
            if "superseded" not in os.path.relpath(f, ROOT).split(os.sep) and os.path.basename(f) != "selection.json"]
    recs = [d for d in recs if d.get("metadata")]
    meta = [d["metadata"] for d in recs]
    versions = all(m.get(k) for m in meta for k in ("framework_version", "torch_version", "python_version"))
    import re
    def names_revision(k):
        split = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", str(k)))
        words = [w for w in re.split(r"[^a-z0-9]+", split.lower()) if w]
        flat = "".join(words)
        return (any(w.startswith("git") or w in ("rev", "vcs", "checksum", "changeset", "build", "buildid")
                    or re.fullmatch(r"(sha|md5)\d*(sum)?", w) for w in words)
                or flat.startswith(("git", "vcs"))
                or any(x in flat for x in ("commit", "revision", "digest", "hash", "sha1", "sha256", "changeset"))
                or re.search(r"(code|src|source)ver", flat) is not None)

    def revision_keys(obj, path=""):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if path == "" and k == "history":
                    continue
                p = f"{path}.{k}" if path else str(k)
                if names_revision(k):
                    yield p
                yield from revision_keys(v, p)
        elif isinstance(obj, list):
            for v in obj:
                yield from revision_keys(v, path)
    revision = sorted({k for d in recs for k in revision_keys(d)})
    check("records carry the package, PyTorch and Python versions but no code revision",
          "3377 records: versions, no revision",
          f"{len(meta)} records: " + ("versions" if versions else "versions missing")
          + (", no revision" if not revision else f", revision fields {revision}"))


def run_records():
    """Section 2.2 and Section 5, what every run record holds. "Every optimizer fine-tunes pre-trained GPT-2
    weights": every language run record (search, evaluation, superseded, calibration, larger-radius and
    anchor runs) starts from the pre-trained weights. "Weights are fitted on a training split (images
    randomly cropped and, for CIFAR, flipped)": every vision run record trains with augmentation on (what
    the augmentation does is checked in ``augmentation``). "Each epoch it logs loss and accuracy on all
    three splits, perplexity for language models ... and timing, and per run the model's training
    floating-point operations": every epoch of every run record, and every index row. "Each run writes a
    self-describing JSON record and a row of its study's index.jsonl ... (an excerpt)": every index row
    carries the excerpt's keys (``sam.rho`` where the method has a radius), each with a value, and has
    its run record in its own study's directory.

    A record logs every epoch it completed, once and in order (numbered from 0), and only a diverged run
    stops early: the supplementary records count their epochs (``summary.epochs_completed``) and flag a
    divergence (``summary.diverged``; 26 of its SGD search runs diverged, 12 in their first epoch, logging
    none, and 14 later), and an older record, which does neither, completed the epochs its configuration
    sets (no record of the older code stopped early). Each logged quantity has a value (a diverged epoch
    logs NaN, not nothing), and the training FLOPs, in the record's summary and in its index row, are a
    positive number."""
    print("\n== What every run record holds (Sections 2.2 and 5) ==")
    import math
    positive = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0
    pre, aug = collections.Counter(), collections.Counter()
    logged = n_rec = 0
    rec_at = set()                                       # (directory, run id) of every run record
    for root, f, d in _run_records():
        c, n_rec = d["config"], n_rec + 1
        rec_at.add((os.path.dirname(f), os.path.splitext(os.path.basename(f))[0]))
        lang = c.get("dataset") == "wikitext103"
        (pre if lang else aug)[c.get("pretrained" if lang else "augment")] += 1
        keys = {f"{s}_{m}" for s in ("train", "val", "test") for m in ("loss", "acc", "ppl" if lang else "loss")}
        keys |= {"epoch", "lr", "train_seconds", "seconds"}
        done = d["summary"].get("epochs_completed", c.get("epochs"))
        logged += (len(d["history"]) == done and (done == c.get("epochs") or d["summary"].get("diverged") is True)
                   and [h.get("epoch") for h in d["history"]] == list(range(len(d["history"])))   # once, in order
                   and positive(d["summary"].get("total_train_flops"))
                   and all(h.get(k) is not None for h in d["history"] for k in keys))
    check("every optimizer fine-tunes pre-trained GPT-2 weights (language run records starting from them)",
          "507 of 507", f"{pre[True]} of {sum(pre.values())}")
    check("images randomly cropped and flipped: every vision run trains with augmentation on (vision run records)",
          "7921 of 7921", f"{aug[True]} of {sum(aug.values())}")
    excerpt = ("sam", "optimizer", "model", "dataset", "seed", "test_acc_at_best_val", "best_val_acc",
               "optimizer.lr", "total_train_flops", "gpu_name")
    rows = full = held = 0
    for root in RUN_ROOTS:
        for p in sorted(glob.glob(os.path.join(ROOT, root, "**", "index.jsonl"), recursive=True)):
            for r in _rows(p):
                rows += 1
                full += (all(r.get(k) is not None for k in excerpt) and positive(r["total_train_flops"])
                         and (r["sam"] in ("erm", "mesa", "saf") or r.get("sam.rho") is not None))
                held += (os.path.dirname(p), r["run_id"]) in rec_at
    check("each epoch logs loss and accuracy on all three splits (perplexity for language) and timing; per run the "
          "training FLOPs; each run a JSON record and an index row with the excerpt's keys (run records logging every "
          "epoch they completed, once and in order, all of them unless the run diverged, with the training FLOPs; "
          "index rows with the excerpt's keys and values; index rows with their run record in their study's "
          "directory)",
          "8428 of 8428; 8428 of 8428; 8428 of 8428", f"{logged} of {n_rec}; {full} of {rows}; {held} of {rows}")


def vision_no_overfitting():
    print("\n== Vision never enters an overfitting regime (Section 3.2) ==")
    rises, runs, lost = [], 0, 0
    for cf, h, s in _runs("results/headline/*.json"):
        if cf["sam"] != "erm":
            continue
        runs += 1
        vl = _full_curve(cf, h, "val_loss")
        if vl is None:
            lost += 1
            continue
        lo = int(np.argmin(vl))                          # rise measured AT THE END, not the peak
        rises.append(100 * (vl[-1] - vl[lo]) / abs(vl[lo]))
    lost = f" ({lost} of {runs} runs without a finite validation loss at every epoch)" if lost else ""
    check("200 vision ERM runs", 200, runs)
    check(f"validation loss ends on average 0.12% above its own minimum ({np.mean(rises):.4f})",
          "0.12", f"{np.mean(rises):.2f}" + lost)
    mx = max(s["num_parameters"] for cf, _, s in _runs("results/headline/*.json"))
    check("vision models are <= 11,650 parameters", 11650, mx, fmt="{:.0f}")


def language_does_overfit():
    print("\n== GPT-2 fine-tuning does overfit (Section 3.2) ==")
    runs, rises = 0, []
    n_rise = lost = 0
    for cf, h, s in _runs("results_llm_h100/headline/*.json"):
        if cf["model"] != "gpt2-large" or cf["sam"] != "erm":
            continue
        if cf["optimizer"] not in NON_SGD_OPTS:          # "all 16 non-SGD ERM runs"
            continue
        runs += 1
        vp = _full_curve(cf, h, "val_loss")
        if vp is None:
            lost += 1
            continue
        lo = int(np.argmin(vp))                          # measured AT THE END, as for vision
        rises.append(100 * (vp[-1] - vp[lo]) / vp[lo])
        n_rise += vp[-1] > vp[lo]
    lost = f" ({lost} of {runs} runs without a finite validation loss at every epoch)" if lost else ""
    check("16 GPT-2 Large ERM runs on the four non-SGD optimizers", 16, runs)
    # A range, not a mean: KL-Shampoo's runs rise about twice as far as the rest, so a single average
    # would read as every run's figure. In validation LOSS, as the vision figure beside it is, so the
    # two compare like with like (a rise in loss is a larger percentage in perplexity).
    rises, note = _finite(rises)
    check("validation loss ends 5.6-11% above its lowest value",
          "5.6-11", f"{min(rises):.1f}-{max(rises):.0f}" + note + lost)
    check("...in all 16 of those runs", "16 of 16", f"{n_rise} of {runs}" + lost)

    at_end = tot = lost = 0
    for cf, h, s in _runs("results_llm_h100/headline/*.json"):
        if cf["model"] != "gpt2":
            continue
        tot += 1
        vp = _full_curve(cf, h, "val_ppl")
        if vp is None:
            lost += 1
            continue
        at_end += int(np.argmin(vp)) == len(vp) - 1      # the earliest of tied lowest epochs, as the trainer keeps
    lost = f" ({lost} of {tot} runs without a finite validation perplexity at every epoch)" if lost else ""
    check("most 124M runs are still improving after four epochs "
          f"(validation perplexity lowest at the last epoch in {at_end}/{tot} runs)",
          True, f"{at_end / tot > 0.5}{lost}" if lost else at_end / tot > 0.5, fmt="{}")


def sharpness_margin():
    print("\n== Size of the sharpness-aware gain (Section 3.2) ==")
    lm = A.load(os.path.join(ROOT, "results_llm_h100", "headline", "index.jsonl"))
    M = "test_ppl_at_best_val"
    best = A.select_best(lm, report_metric=M)            # selects on best_val_acc, as the tables do
    rel, wins, ties = [], 0, 0
    for model in ("gpt2", "gpt2-medium", "gpt2-large"):
        for opt in NON_SGD_OPTS:
            cell = best[(best["model"] == model) & (best["optimizer"] == opt)]
            v = {r["sam"]: r[f"{M}_mean"] for _, r in cell.iterrows()}
            if "erm" not in v or "sam" not in v:
                continue                                 # a missing cell shortens the "of 12" below
            rel.append(100 * (v["erm"] - v["sam"]) / v["erm"])
            wins += round(v["sam"], 9) <= round(v["erm"], 9)
            ties += round(v["sam"], 9) == round(v["erm"], 9)
    # "beats or ties", not "beats": one of the eleven (124M x KL-Shampoo) is a tie.
    # Its ERM and SAM cells hold the *same three per-seed perplexities*, so which of
    # the two means compares smaller is decided by float summation order alone --
    # pandas' mean and math.fsum disagree at ~4e-15 and flip the sign of a strict `<`.
    # The means are therefore rounded to 9 decimals before comparing, as
    # ``analysis.rank_values`` does, and the invariant that does not depend on summation,
    # identical seed multisets, is asserted as well.
    check("SAM beats or ties ERM in 11 of the 12 combinations", "11 of 12", f"{wins} of {len(rel)}")
    raw = [json.loads(l) for l in
           open(os.path.join(ROOT, "results_llm_h100", "headline", "index.jsonl"),
                encoding="utf-8") if l.strip()]

    def seeds(sam):
        return sorted(r["test_ppl_at_best_val"] for r in raw
                      if r["model"] == "gpt2" and r["optimizer"] == "kl-shampoo"
                      and r["sam"] == sam
                      and r.get("test_ppl_at_best_val") is not None)
    # "or ties": one of the eleven is a tie, and it is 124M/KL-Shampoo, whose ERM and SAM runs report
    # the same three seed values (the main text does not name the cell; this pins the tie down).
    check("...'or ties': one of the eleven is a tie, 124M/KL-Shampoo, whose ERM and SAM cells hold the same seed "
          "values (ties; seed values in each cell; the same multiset)", "1 tie; 3 and 3; True",
          f"{ties} tie{'s' if ties != 1 else ''}; {len(seeds('erm'))} and {len(seeds('sam'))}; "
          f"{bool(seeds('erm')) and seeds('erm') == seeds('sam')}")
    check(f"...by 0.10% in test perplexity on average ({np.mean(rel):+.4f})", "0.10", f"{np.mean(rel):.2f}")
    # "by a median 0.075% in test perplexity (mean 0.10%, 95% CI -0.23 to 0.43%)": the median and
    # a Student-t interval over the twelve cell margins; the Conclusion's "lowers test
    # perplexity by a median 0.075%" is the same median (a margin is ERM's perplexity minus SAM's,
    # in percent of ERM's, so a positive one is a lower perplexity). A mean alone hid that
    # one cell (774M AdamW, +1.33%, an outlying ERM seed) carries most of it.
    from scipy import stats as _st
    check(f"...by a median 0.075% ({float(np.median(rel)):.5f})", "0.075", f"{float(np.median(rel)):.3f}")
    lo, hi = _st.t.interval(0.95, len(rel) - 1, loc=np.mean(rel), scale=_st.sem(rel))
    check("...95% CI -0.23 to 0.43% over the twelve cells", "-0.23/0.43", f"{lo:.2f}/{hi:.2f}")


def seed_supplement():
    print("\n== The language seed supplement (Table 2, note c) ==")
    # Seeds 3-4 were added to ten GPT-2 Large cells (AdamW and KL-Shampoo, every sharpness method
    # but LookSAM) after the first three seeds showed the widest intervals there
    # (study_limitations.md §2.17). Note c of Table 2 states what the rankings are without them:
    # every cell restricted to seeds 0-2, ranked exactly as the rank table.
    M = "test_ppl_at_best_val"
    lm = A.load(os.path.join(ROOT, "results_llm_h100", "headline", "index.jsonl"))
    three = lm[lm["seed"] < 3]

    def orders(df):                                      # every place of each axis; tied names share one ("=")
        out = _rankings(df, M, True)
        return {by: _ranked({k: v[0] for k, v in out[by].items()}, len(out[by])) for by in ("optimizer", "sam")}
    seeds = {k: sorted(set(v)) for k, v in lm.groupby(["model", "optimizer", "sam"])["seed"]}
    base = sorted(set.intersection(*(set(v) for v in seeds.values())))
    o3, olm = orders(three), orders(lm)
    # an order that is empty or holds a mean rank that is not finite ranks nothing, whatever the other holds;
    # a perplexity that is not finite is ranked last by rank_table, so its mean ranks stay finite: it is named
    bad = sorted({o or "no order" for d in (o3, olm) for o in d.values() if not o or o.startswith("not finite")})
    check("with only these three seeds in every cell (the seeds 0-2 that every cell has), the optimizers and the "
          "methods rank in the same order as in Table 3", "seeds 0,1,2; True",
          f"seeds {','.join(str(int(s)) for s in base)}; {o3 == olm and not bad}" + (f" ({'; '.join(bad)})" if bad else "")
          + _finite_col(lm, M))


def mesa_replicates_and_noise():
    """Section 3.2: "On GPT-2, MESA's hyperparameter search, run at 355M, selected the third epoch
    as the start of its KL term. Every MESA and ERM run in its 774M cells on SOAP, KL-SOAP and
    KL-Shampoo peaks on validation earlier, so those three MESA cells repeat ERM; their same-seed
    pairs differ only by run-to-run noise, a median 0.07% in test perplexity, up to 3.3%."
    "Only by run-to-run noise" is what the replication below establishes.

    The start of the KL term is one of the hyperparameters MESA's search draws on GPT-2
    (``search.LM_SAM_SPACES``: 0, 1 or 2, epochs counted from 0). That search ran once, at 355M
    with AdamW, and every language MESA run uses the configuration it selected on validation
    accuracy.

    Until its KL term starts, a MESA step is an ERM step (sam.py: the EMA teacher is not queried,
    its update writes only the teacher's own copy, and nothing extra draws from the RNG), so a
    MESA run whose selected epoch precedes the KL start reports the same computation as the
    same-seed ERM run. In the three groups named, every MESA run and every ERM run selects such
    an epoch: those cells are replicates, and their same-seed differences measure run-to-run
    nondeterminism directly. The groups are counted over all fifteen: before the SGD rerun the
    three SGD groups were replicates too (every one of their runs peaked after the first epoch);
    the rerun's SGD runs select their last epoch.
    """
    print("\n== MESA's late KL start (Section 3.2) ==")
    raw = [json.loads(l) for l in open(os.path.join(ROOT, "results_llm_h100", "headline", "index.jsonl"),
                                       encoding="utf-8") if l.strip()]
    starts = {r["sam.kl_start_epoch"] for r in raw if r["sam"] == "mesa"}
    first = {min(e["epoch"] for e in h) for _, h, _ in _runs("results_llm_h100/headline/*.json")}
    ordinal = {1: "first", 2: "second", 3: "third", 4: "fourth"}
    got = (ordinal[next(iter(starts)) - next(iter(first)) + 1] if len(starts) == len(first) == 1
           else f"kl_start_epoch {sorted(starts)}, first epoch {sorted(first)}")
    check("on GPT-2, MESA's KL term starts in the third epoch (every language MESA run; epochs count from 0)",
          "third", got)
    kl = min(starts)
    from optframework import search as S
    declared = [list(p_.choices) for p_ in S.LM_SAM_SPACES["mesa"].params if p_.name == "kl_start_epoch"]
    srch = [r for r in _rows("results_llm_h100", "sam_search", "index.jsonl") if r["sam"] == "mesa"]
    scored, note = _finite(srch, key=lambda r: r["best_val_acc"])
    hi = max(r["best_val_acc"] for r in scored)
    tops = [r for r in scored if round(r["best_val_acc"], 9) == round(hi, 9)]   # a tie for the best trial is named
    top = tops[0]
    if len(tops) > 1:
        note += f" ({len(tops)} trials tie for the best validation accuracy, starts " \
                f"{','.join(str(r['sam.kl_start_epoch']) for r in tops)})"
    hps = [k for k in top if k.startswith("sam.")]
    used = sum(all(_same_value(r[k], top[k]) for k in hps) for r in raw if r["sam"] == "mesa")
    check("...selected by MESA's hyperparameter search, run at 355M (declared choices of the start; searched model "
          "and optimizer, trials; the start in the trial with the best validation accuracy; language MESA runs "
          "that use that trial's hyperparameters)",
          "[0, 1, 2]; gpt2-medium/adamw, 6 trials; 2; 49 of 49",
          f"{declared[0] if len(declared) == 1 else declared}; "
          + " ".join(sorted({f'{r["model"]}/{r["optimizer"]}' for r in srch})) + f", {len(srch)} trials; "
          f"{top['sam.kl_start_epoch']}; {used} of {sum(r['sam'] == 'mesa' for r in raw)}" + note)

    groups = sorted({(r["model"], r["optimizer"]) for r in raw})
    repl = [g for g in groups
            if all(0 <= r["best_epoch"] < kl for r in raw
                   if (r["model"], r["optimizer"]) == g and r["sam"] in ("erm", "mesa"))]
    check("...and in three of fifteen groups (GPT-2 Large on SOAP, KL-SOAP, KL-Shampoo) all MESA "
          "and ERM runs select an earlier epoch",
          "3 of 15: gpt2-large/kl-shampoo gpt2-large/kl-soap gpt2-large/soap",
          f"{len(repl)} of {len(groups)}: " + " ".join(f"{m}/{o}" for m, o in repl))

    M = "test_ppl_at_best_val"
    by = {(r["model"], r["optimizer"], r["sam"], r["seed"]): r for r in raw}
    # Each pair's difference relative to ERM's test perplexity.
    diff, note = _finite(100 * abs(r[M] - by[(m, o, "erm", s)][M]) / by[(m, o, "erm", s)][M]
                         for (m, o, sam, s), r in by.items() if sam == "mesa" and (m, o) in repl)
    check(f"those three MESA cells repeat ERM; their same-seed pairs differ only by run-to-run noise, a median 0.07% in test perplexity "
          f"(relative to ERM's; {len(diff)} pairs; median {float(np.median(diff)):.4f})", "0.07", f"{float(np.median(diff)):.2f}" + note)
    check(f"...up to 3.3% ({max(diff):.3f})", "3.3", f"{max(diff):.1f}" + note)


def language_radius_selection():
    """Section 3.2: "Selection on validation next-token accuracy gave SAM and ASAM uphill-step radii
    rho at which the perturbation reaching the model is mostly bfloat16 rounding. A
    validation-perplexity scan gave radii 26 and 62 times larger; at these, three-seed AdamW runs put
    SAM 0.35 test-accuracy points below ERM at 124M (95% CI 0.11 to 0.58), 0.10 above at 355M (0.01
    to 0.18) and 0.22 above at 774M (0.05 to 0.38), as larger models overfit sooner. ASAM's smaller
    differences share these signs; its 774M CI includes zero."

    The selection is that of the language ``sam_search`` (GPT-2 355M, AdamW, seed 0, six Sobol
    trials per method). The larger-radius runs are the 18 records of ``results_rho_tuned/``
    (``run_rho_tuned.py``; study_limitations.md section 2.22): SAM at rho 0.2 and ASAM at 0.8, the
    radii with the lowest validation perplexity in the radius scan ``rho_sensitivity`` (355M, AdamW,
    seed 0; 0.177 and 0.827), rounded to one significant digit. Each is set against the headline
    AdamW/ERM run of its model and seed; the difference is in test accuracy at the
    validation-selected epoch, and the interval is the 95% Student-t interval of the three
    seed-paired differences, as in ``_seed_gains``. "Overfit sooner" is the epoch after which the
    same ERM runs' validation perplexity is lowest. One clause is not checked here, since the
    records hold no per-step perturbation: that the perturbation at the selected radii is mostly
    bfloat16 rounding; study_limitations.md section 2.8 gives the measurement.
    """
    print("\n== Language sharpness radii: the selected ones and the larger-radius runs (Section 3.2) ==")
    from scipy import stats as _st
    base = os.path.join(ROOT, "results_llm_h100")
    search = _rows("results_llm_h100", "sam_search", "index.jsonl")
    sel = json.load(open(os.path.join(base, "selection.json"), encoding="utf-8"))
    used, notes = {}, ""
    for k in ("sam", "asam"):
        scored, note = _finite((r for r in search if r["sam"] == k), key=lambda r: r["best_val_acc"])
        hi = max(r["best_val_acc"] for r in scored)
        tops = [r for r in scored if round(r["best_val_acc"], 9) == round(hi, 9)]   # a tie for the best is named
        acc, notes = tops[0], notes + note + (f" ({k}: {len(tops)} trials tie for the highest validation accuracy, "
                                               f"radii {','.join(str(r['sam.rho']) for r in tops)})" if len(tops) > 1 else "")
        used[k] = abs(acc["sam.rho"] - sel["sam_tuned"][k]["rho"]) <= 1e-9 * acc["sam.rho"]
    check("selection on validation next-token accuracy gave SAM's and ASAM's radii (the selected radius is the "
          "search trial with the highest validation accuracy)", "True/True", f"{used['sam']}/{used['asam']}" + notes)

    big = _rows("results_rho_tuned", "index.jsonl")
    head = [r for r in _rows("results_llm_h100", "headline", "index.jsonl") if r["optimizer"] == "adamw"]
    models, seeds = ("gpt2", "gpt2-medium", "gpt2-large"), (0, 1, 2)
    # "three-seed AdamW runs": two methods x three sizes x seeds 0-2, on AdamW at its selected
    # hyperparameters, and otherwise configured as the headline run of the same method, model and
    # seed (every configuration field but the radius and the output directory).
    cells = collections.Counter((r["sam"], r["model"], r["seed"]) for r in big)
    full = cells == collections.Counter((k, m, sd) for k in ("sam", "asam") for m in models for sd in seeds)
    tuned = sel["opt_tuned"]["adamw"]
    adamw = all(r["optimizer"] == "adamw" and all(_same_value(r[f"optimizer.{h}"], v) for h, v in tuned.items())
                for r in big)
    cfg = {}
    for folder in ("results_rho_tuned", os.path.join("results_llm_h100", "headline")):
        for f in glob.glob(os.path.join(ROOT, folder, "*.json")):
            c = json.load(open(f, encoding="utf-8"))["config"]
            if c["optimizer"] == "adamw" and c["sam"] in ("sam", "asam") and c["seed"] in seeds:
                c = {**c, "out_dir": None, "sam_hparams": {**c["sam_hparams"], "rho": None}}
                cfg.setdefault((c["sam"], c["model"], c["seed"]), []).append(json.dumps(c, sort_keys=True))
    same_cfg = sum(len(v) == 2 and v[0] == v[1] for v in cfg.values())
    check("the larger-radius runs: 18 three-seed AdamW runs (SAM and ASAM, three sizes, seeds 0-2; AdamW's "
          "selected hyperparameters; configured as their headline runs apart from the radius)",
          "18 runs; complete; tuned AdamW; 18 of 18 configured alike",
          f"{len(big)} runs; {'complete' if full else 'incomplete'}; "
          f"{'tuned AdamW' if adamw else 'other optimizer settings'}; {same_cfg} of {len(cfg)} configured alike")
    # "A validation-perplexity scan gave radii ...": the scan's radius with the lowest validation
    # perplexity at the selected epoch, rounded to one significant digit, is the radius of the runs.
    scan = _rows("results_llm_h100", "rho_sensitivity", "index.jsonl")
    scored = {k: _finite((r for r in scan if r["sam"] == k), key=lambda r: r["val_ppl_at_best_val"]) for k in ("sam", "asam")}
    best = {k: min(v, key=lambda r: r["val_ppl_at_best_val"])["sam.rho"] for k, (v, _) in scored.items()}
    # A tie for the lowest perplexity (the bfloat16 evaluation repeats values; nine decimals, as _at_extreme
    # takes them) is named, so the claim fails.
    tied = {k: {r["sam.rho"] for r in v
                if round(r["val_ppl_at_best_val"], 9) == round(min(x["val_ppl_at_best_val"] for x in v), 9)}
            for k, (v, _) in scored.items()}
    radius = {k: sorted({r["sam.rho"] for r in big if r["sam"] == k}) for k in ("sam", "asam")}
    one_digit = {k: float(format(v, ".1g")) for k, v in best.items()}
    check("a validation-perplexity scan gave the larger radii (the radius scan's optima, 0.177 and 0.827, "
          "rounded to one digit: 0.2 for SAM and 0.8 for ASAM)", "0.177->0.2 0.827->0.8; runs at [0.2] [0.8]",
          f"{best['sam']:.3f}->{one_digit['sam']:g} {best['asam']:.3f}->{one_digit['asam']:g}; "
          f"runs at {radius['sam']} {radius['asam']}" + scored["sam"][1] + scored["asam"][1]
          + "".join(f" ({k}'s lowest perplexity at {len(t)} radii)" for k, t in tied.items() if len(t) > 1))
    check("...26 and 62 times larger than the selected radii (SAM, ASAM)", "26/62",
          "/".join(f"{radius[k][0] / sel['sam_tuned'][k]['rho']:.0f}" for k in ("sam", "asam")))
    # The seed-paired difference from ERM in test accuracy, in points, with its Student-t interval.
    erm = {(r["model"], r["seed"]): r for r in head if r["sam"] == "erm"}

    def paired(k, m):
        d = np.array([100 * (r[ACC] - erm[(m, r["seed"])][ACC]) for r in big if r["sam"] == k and r["model"] == m])
        half = _st.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        return d.mean(), d.mean() - half, d.mean() + half, len(d)
    of_sam = [paired("sam", m) for m in models]
    check("...at these, three-seed AdamW runs put SAM 0.35 test-accuracy points below ERM at 124M (95% CI 0.11 "
          "to 0.58), 0.10 above at 355M (0.01 to 0.18) and 0.22 above at 774M (0.05 to 0.38)",
          "-0.35 [-0.58, -0.11] n=3; +0.10 [0.01, 0.18] n=3; +0.22 [0.05, 0.38] n=3",
          "; ".join(f"{d:+.2f} [{lo:.2f}, {hi:.2f}] n={n}" for d, lo, hi, n in of_sam))
    # "ASAM's smaller differences share these signs; its 774M CI includes zero": ASAM's three
    # differences, each of the sign of SAM's and smaller in size, and the 774M interval.
    of_asam = [paired("asam", m) for m in models]
    signs = all((a[0] > 0) == (b[0] > 0) for a, b in zip(of_asam, of_sam))
    smaller = all(abs(a[0]) < abs(b[0]) for a, b in zip(of_asam, of_sam))
    spans = of_asam[2][1] < 0 < of_asam[2][2]
    check("ASAM's smaller differences share these signs; its 774M CI includes zero (ASAM: "
          + "; ".join(f"{d:+.2f} [{lo:.2f}, {hi:.2f}] n={n}" for d, lo, hi, n in of_asam) + ")",
          "SAM's signs: True; smaller at every size: True; 774M CI includes zero: True; 3 sizes x 3 seeds",
          f"SAM's signs: {signs}; smaller at every size: {smaller}; 774M CI includes zero: {spans}; "
          f"{len(of_asam)} sizes x {'/'.join(sorted({str(n) for *_, n in of_asam}))} seeds")
    # "as larger models overfit sooner": the epoch (counted from 1) after which the validation
    # perplexity of those ERM runs is lowest, per size and seed.
    low, epochs = {}, []
    for cf, h, _ in _runs("results_llm_h100/headline/*.json"):
        if cf["optimizer"] == "adamw" and cf["sam"] == "erm" and cf["seed"] in seeds:
            first = min(e["epoch"] for e in h)
            fin, _ = _finite(h, key=lambda e: e.get("val_ppl"))   # an epoch without a finite value is reported
            epochs += h
            low[(cf["model"], cf["seed"])] = min(fin, key=lambda e: e["val_ppl"])["epoch"] - first + 1
    check("...as larger models overfit sooner (the epoch after which AdamW/ERM's validation perplexity is "
          "lowest, seeds 0-2: 124M, 355M, 774M)", "4,4,4 / 3,3,3 / 1,1,1",
          " / ".join(",".join(str(low[(m, sd)]) for sd in seeds) for m in models)
          + _finite(epochs, key=lambda e: e.get("val_ppl"))[1])


def lm_batch_transfer():
    """Table 2, note c: "Batches are memory-capped at 40, 24 and 12 sequences for 124M, 355M and
    774M, respectively (366, 610 and 1,220 steps per epoch)." Every language run is configured with a batch of 40;
    the trainer caps it per model size (gpt.LM_MAX_BATCH) and records the result as
    effective_batch_size. An epoch is the 14,650-block training subset with drop_last, and an ERM
    step is one forward pass, so an ERM run's forward passes per epoch are its steps per epoch.
    """
    print("\n== GPT-2 batch sizes and steps per epoch (Table 2, note c) ==")
    eff, conf, steps = collections.defaultdict(set), set(), collections.defaultdict(set)
    for p in sorted(glob.glob(os.path.join(ROOT, "results_llm_h100", "*", "index.jsonl"))):
        for l in open(p, encoding="utf-8"):
            if not l.strip():
                continue
            r = json.loads(l)
            eff[r["model"]].add(r["effective_batch_size"])
            conf.add(r["batch_size"])
            if r["sam"] == "erm" and r.get("forward_passes"):
                steps[r["model"]].add(r["forward_passes"] / r["epochs"])
    order = ("gpt2", "gpt2-medium", "gpt2-large")

    def fmt(d):
        return "/".join("|".join(f"{x:g}" for x in sorted(d[m])) for m in order)
    check("GPT-2's memory-capped batches are 40, 24 and 12 sequences from 124M to 774M (configured: 40)",
          "40/24/12, configured 40", f"{fmt(eff)}, configured {'|'.join(f'{x:g}' for x in sorted(conf))}")
    check("...so 366, 610 and 1,220 steps per epoch", "366/610/1220", fmt(steps))


def printed_commands():
    """Section 3: "One command per domain, plus a seed supplement, drives the study behind
    Section 3; one more launches its supplementary vision run", with the commands printed::

        python hpsearch.py run --preset publication_full --download --out-dir ./results
        python hpsearch.py run --preset llm-h100 --download --out-dir ./results_llm_h100
        python hpsearch.py run --preset llm-h100 --out-dir ./results_llm_h100 --only headline \
            --models gpt2-large --optimizers adamw,kl-shampoo --sams erm,sam,asam,msam,mesa --seeds 3,4
        python supplementary_runs.py --out-dir ./supplementary_rerun

    Each hpsearch command runs here as itself, through ``hpsearch.main``, with ``--dry-run`` (which
    trains and writes nothing) and ``--device cuda`` (the device the records were made on; a dry run
    accepts it without a GPU), so its presets, selections and configurations are the ones the printed
    command builds. The studies it would run are captured instead of run. Every planned run must be
    recorded (``search.CompletedRuns``, the test the command's resume applies), and every recorded run
    of the study directory must be one that the commands plan. The language directory holds five runs
    that no printed command plans: the learning-rate points the SGD rerun added to the language
    learning-rate sweep (study_limitations.md §2.21), a study the manuscript does not use; they are
    named in the stated value. The supplementary command starts a fresh directory: its printed flags,
    parsed by its own parser and resolved by ``supplementary_runs.resolve_design`` for a directory
    that does not exist yet, must give the design ``results_supplementary/design.json`` records, and
    that design with the run's recorded selections (``selection.json``) must plan exactly the recorded
    searches and evaluation runs. Needs PyTorch, which hpsearch imports.

    The listing's other commands are run too: ``hpsearch.py plan --preset publication_full`` ("list
    the studies, run counts and time (trains nothing)") must exit 0, start no study and list the
    studies and run counts the vision command plans; the two ``run.py`` commands of Section 3 must
    parse, with run.py's own parser and configuration builder, into the runs they name, each passing
    the validation run.py applies before it starts a run (``cli.validate_config``). The install lines are
    not run (they install packages and fetch the KL file): the harness reads the two requirements files
    they name, and the test suite imports ``optframework.fetch_kl``.
    """
    print("\n== The printed commands plan the committed studies (Section 3) ==")
    _need("torch")
    import contextlib
    import io
    import re

    def recorded(index):
        return {r["run_id"]: r for r in _rows(index)} if os.path.exists(os.path.join(ROOT, index)) else {}

    def tally(stages, root, skip=()):
        """'<study> <planned per command>, ...: N planned, all recorded; M recorded, all planned'."""
        from optframework.search import CompletedRuns
        per = {}
        for stage in stages:
            for name, cfgs in stage:
                per.setdefault(name, []).append(cfgs)
        n_plan = n_done = n_rec = 0
        unplanned = collections.Counter()
        for name, groups in per.items():
            cfgs = [c for g in groups for c in g]
            done = CompletedRuns(cfgs)
            n_plan += len(cfgs)
            n_done += sum(c in done for c in cfgs)
            held = done.run_ids(cfgs)
            for rid, r in recorded(os.path.join(root, name, "index.jsonl")).items():
                n_rec += 1
                if rid not in held:
                    unplanned[f"{name} {r['optimizer']}"] += 1
        for f in sorted(glob.glob(os.path.join(ROOT, root, "*", "index.jsonl"))):
            study = os.path.basename(os.path.dirname(f))
            if study not in per and study not in skip:  # a recorded study no command plans
                for r in _rows(f):
                    n_rec += 1
                    unplanned[f"{study} {r['optimizer']}"] += 1
        plan_txt = ", ".join(f"{n} " + "+".join(str(len(g)) for g in gs) for n, gs in per.items())
        return (f"{plan_txt}: {n_plan} planned, " + ("all recorded" if n_done == n_plan else f"{n_done} recorded")
                + f"; {n_rec} recorded, " + ("all planned" if not unplanned else "all planned but "
                + ", ".join(f"{k}: {v}" for k, v in sorted(unplanned.items()))))

    cwd = os.getcwd()
    os.chdir(ROOT)                                      # the printed out-dirs are relative
    try:
        import hpsearch

        def plan(argv):
            studies, real = [], hpsearch._run_study
            hpsearch._run_study = lambda study, *a, **k: studies.append((study.name, list(study.configs))) or []
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    code = hpsearch.main(argv + ["--device", "cuda", "--dry-run"])
            except SystemExit as e:                      # argparse, or hpsearch's own "hpsearch: error: ..."
                raise RuntimeError(f"hpsearch.py {' '.join(argv)} --dry-run exited: {e.code}") from e
            finally:
                hpsearch._run_study = real
            if code:
                raise RuntimeError(f"hpsearch.py {' '.join(argv)} --dry-run exited with {code}")
            return studies
        vision = plan(["run", "--preset", "publication_full", "--download", "--out-dir", "./results"])
        check("the vision command (hpsearch.py run --preset publication_full --download --out-dir ./results) plans "
              "the committed vision study: runs it plans per study, all recorded; every recorded run planned",
              "lr_sensitivity 165, opt_search 480, interaction 192, rho_sensitivity 135, sam_search 579, "
              "headline 1400: 2951 planned, all recorded; 2951 recorded, all planned", tally([vision], "results"))
        # The listing's first command: "list the studies, run counts and time (trains nothing)". Every way
        # into training is watched -- the study runner; the launchers, as hpsearch, search and the command
        # line hold them (cli keeps its own reference to the trainer's entry point); the trainer's entry
        # point and its training loop, which every alias of the trainer shares; and any child process
        # (subprocess, os.system, the os spawn and fork calls, multiprocessing) -- and a call to any of
        # them counts as a start. Each stand-in counts its call and raises, so no caller goes on as if the
        # call had done its work (a fork that returned 0 would send os.spawnvp's caller down its child
        # branch, which ends the process); an error or an exit after a start is reported as a start.
        # The stand-ins replace names in their modules, so a name bound before the watch (``from os import
        # fork``) still reaches the real call; for those an audit hook (``sys.addaudithook``) watches the
        # events the interpreter raises before it starts a child process or replaces this one (subprocess,
        # os.system, a fork, an exec, a spawn), and counts and raises in the same way, before the child
        # exists. Multiprocessing's spawn and forkserver starts raise no such event; they reach
        # ``_posixsubprocess.fork_exec`` by its module's name, which is watched, and a forkserver that is
        # already running forks a child when ``multiprocessing.forkserver.connect_to_new_process`` asks it to,
        # which is watched too. Outside the watch the hook, which stays installed, does nothing. Work can also
        # be handed to a process that already exists (a process pool's worker, a forkserver) without starting
        # one, so a child process alive when the watch starts fails the claim too (any, where Linux's /proc
        # shows each process's parent; elsewhere, or where /proc does not show this process, those
        # multiprocessing started, and the run says so on Linux); a process that is not this one's child is
        # not seen.
        import multiprocessing.process
        import subprocess
        from optframework import cli as _cli, search as _search, train as _train
        listing, started_runs, watching = io.StringIO(), [], []

        class _Started(Exception):
            pass

        def _start(name):
            started_runs.append(name)
            raise _Started(name)
        child_events = {"subprocess.Popen", "os.system", "os.fork", "os.forkpty", "os.exec", "os.posix_spawn",
                        "os.spawn", "os.startfile", "_winapi.CreateProcess"}

        def _audit(event, args):
            if watching and event in child_events:
                _start(event)
        sys.addaudithook(_audit)
        watched = [(hpsearch, "_run_study"), (hpsearch, "run_configs"), (_search, "run_configs"),
                   (_cli, "_run_subprocess"), (_cli, "_call"), (_cli, "run_experiment"),
                   (_train, "run_experiment"), (_train.Trainer, "fit"), (subprocess, "Popen"),
                   (multiprocessing.process.BaseProcess, "start")]
        watched += [(os, name) for name in ("system", "posix_spawn", "posix_spawnp", "spawnv", "spawnve", "fork",
                                            "forkpty", "execv", "execve") if hasattr(os, name)]
        try:
            import _posixsubprocess
            watched.append((_posixsubprocess, "fork_exec"))
        except ImportError:                              # Windows has no _posixsubprocess
            pass
        try:
            import multiprocessing.forkserver
            watched.append((multiprocessing.forkserver, "connect_to_new_process"))
        except ImportError:
            pass

        try:                                             # /proc numbers processes as this one does? (A new PID
            with open("/proc/self/stat", encoding="ascii", errors="replace") as fh:   # namespace can keep the
                proc = fh.read().split(" ", 1)[0] == str(os.getpid())                 # /proc of its parent's.)
        except OSError:                                  # not mounted
            proc = False
        if sys.platform.startswith("linux") and not proc:
            print("  (this Linux's /proc does not show this process, so of the child processes already running "
                  "only those multiprocessing started are seen, as outside Linux)")

        def children():
            """This process's child processes that are alive: every one where Linux's /proc shows each
            process's parent and numbers processes as this one does (not one that has ended and waits to be
            reaped, which can do no work), elsewhere those that multiprocessing started; not multiprocessing's
            resource tracker, which only cleans up the resources it is told of."""
            import multiprocessing.resource_tracker
            pids = {p.pid for p in multiprocessing.active_children()}
            for f in glob.glob("/proc/[0-9]*/stat") if proc else ():   # "pid (name) state ppid ..."
                try:
                    with open(f, encoding="ascii", errors="replace") as fh:
                        state, ppid = (fh.read().rpartition(")")[2].split() + ["", ""])[:2]
                except OSError:                          # ended since
                    continue
                if ppid == str(os.getpid()) and state != "Z":                   # Z: ended, not reaped
                    pids.add(int(f.split("/")[2]))
            pids.discard(getattr(multiprocessing.resource_tracker._resource_tracker, "_pid", None))
            return sorted(pids)
        already = children()                             # a worker that exists could train without a start
        real = [getattr(mod, name) for mod, name in watched]
        for mod, name in watched:
            setattr(mod, name, lambda *a, _name=name, **k: _start(_name))
        try:
            watching.append(True)
            with contextlib.redirect_stdout(listing):
                code = hpsearch.main(["plan", "--preset", "publication_full"])
        except SystemExit as e:
            if not started_runs:
                raise RuntimeError(f"hpsearch.py plan --preset publication_full exited: {e.code}") from e
            code = f"{e.code} after a start"
        except Exception:
            if not started_runs:
                raise
            code = "with an error after a start"
        finally:
            watching.clear()
            for (mod, name), f in zip(watched, real):
                setattr(mod, name, f)
        listed = [(m.group(1), int(m.group(2))) for m in re.finditer(r"^(\w+)\s+(\d+)\s+\d+\s", listing.getvalue(), re.M)
                  if m.group(1) != "TOTAL"]
        check("the plan command (hpsearch.py plan --preset publication_full) lists the studies and run counts the "
              "vision command plans and trains nothing (exit status; studies and runs listed; calls to the study "
              "runner, a launcher, the trainer or a child process; child processes already running)",
              "exit 0; lr_sensitivity 165, opt_search 480, interaction 192, rho_sensitivity 135, sam_search 579, "
              "headline 1400; as the vision command plans; 0 started",
              f"exit {code or 0}; {', '.join(f'{k} {v}' for k, v in listed)}; "
              f"{'as' if listed == [(n, len(c)) for n, c in vision] else 'not as'} the vision command plans; "
              f"{len(started_runs)} started" + (f" ({len(already)} child process{'es' * (len(already) != 1)} already "
                                                f"running: pid {', '.join(map(str, already))})" if already else ""))
        # Section 3's two run.py commands, parsed by run.py's parser (optframework.cli) and expanded by its
        # configuration builder into the runs they start.
        from optframework import cli

        def runs_of(argv):
            # as run.py's main does before it starts anything: parse, build, validate every configuration
            try:
                args = cli.parse_args(argv)
                with contextlib.redirect_stdout(io.StringIO()):
                    configs = cli.build_configs(args)
                for c in configs:
                    cli.validate_config(c)
                return args, configs
            except SystemExit as e:
                raise RuntimeError(f"run.py {' '.join(argv)} exited: {e.code}") from e
        _, one = runs_of(["--sam", "sam", "--optimizer", "adamw", "--model", "resnet", "--dataset", "cifar10",
                          "--epochs", "100", "--rho", "0.05"])
        a2, many = runs_of(["--sam", "msam", "--optimizer", "kl-soap", "--models", "mlp,cnn,resnet,vit",
                            "--datasets", "cifar10,fashionmnist", "--seeds", "0,1,2", "--workers", "4"])
        desc = lambda cs, k: ",".join(sorted({str(getattr(c, k)) for c in cs}))
        check("the two run.py commands of Section 3 start the runs they name (one run; then Momentum-SAM on KL-SOAP "
              "over four models, two datasets and three seeds, four at a time)",
              "1 run: sam/adamw/resnet/cifar10, seed 0, 100 epochs, rho 0.05; 24 runs: msam/kl-soap, "
              "cnn,mlp,resnet,vit x cifar10,fashionmnist x 0,1,2, 4 at a time",
              f"{len(one)} run: {desc(one, 'sam')}/{desc(one, 'optimizer')}/{desc(one, 'model')}/{desc(one, 'dataset')}, "
              f"seed {desc(one, 'seed')}, {desc(one, 'epochs')} epochs, rho "
              f"{','.join(sorted({str(c.sam_hparams.get('rho')) for c in one}))}; "
              f"{len(many)} runs: {desc(many, 'sam')}/{desc(many, 'optimizer')}, {desc(many, 'model')} x "
              f"{desc(many, 'dataset')} x {desc(many, 'seed')}, {a2.workers} at a time")
        lang = plan(["run", "--preset", "llm-h100", "--download", "--out-dir", "./results_llm_h100"])
        supplement = plan(["run", "--preset", "llm-h100", "--out-dir", "./results_llm_h100", "--only", "headline",
                           "--models", "gpt2-large", "--optimizers", "adamw,kl-shampoo",
                           "--sams", "erm,sam,asam,msam,mesa", "--seeds", "3,4"])
        check("the language command (--preset llm-h100 --download --out-dir ./results_llm_h100) and the seed "
              "supplement's (--only headline --models gpt2-large --optimizers adamw,kl-shampoo --sams "
              "erm,sam,asam,msam,mesa --seeds 3,4) plan the committed language study (runs planned per study by "
              "each command; recorded runs that neither plans)",
              "lr_sensitivity 35, opt_search 30, rho_sensitivity 29, sam_search 31, headline 270+20: 415 planned, "
              "all recorded; 420 recorded, all planned but lr_sensitivity sgd: 5", tally([lang, supplement], "results_llm_h100"))

        import supplementary_runs as SR
        import tempfile
        SP = SR.SP
        recorded_design = SP.Design.from_json(SP.read_json(os.path.join("results_supplementary", "design.json"))["design"])
        # The design the printed command starts: its own flags, parsed by its own parser, resolved for a
        # directory that does not exist yet (the printed --out-dir is a fresh one).
        try:
            with tempfile.TemporaryDirectory() as tmp:
                started, stored = SR.resolve_design(SR._parser().parse_args(["--out-dir", "./supplementary_rerun"]),
                                                    os.path.join(tmp, "supplementary_rerun"))
        except SystemExit as e:                          # argparse, or supplementary_runs.Refused
            raise RuntimeError(f"supplementary_runs.py --out-dir ./supplementary_rerun exited: {e.code}") from e
        sel = SP.read_json(os.path.join("results_supplementary", "selection.json"))
        out = "./results_supplementary"
        stages = [("opt_search", SP.opt_search_configs(started, out)),
                  ("sam_search", SP.sam_search_configs(started, out, sel["opt_tuned"])),
                  ("headline", SP.headline_configs(started, out, sel["opt_tuned"], sel["sam_tuned"]))]
        tl = tally([stages], "results_supplementary", skip=("preflight",))
        same = stored is None and started.to_json() == recorded_design.to_json()
        preflight = len(_rows("results_supplementary", "preflight", "index.jsonl"))
        check("the supplementary command (supplementary_runs.py --out-dir ./supplementary_rerun) starts the recorded "
              "design and, with the recorded selections, plans the recorded supplementary run (its 40 preflight "
              "checks aside)",
              "same design; opt_search 2560, sam_search 970, headline 1400: 4930 planned, all recorded; 4930 "
              "recorded, all planned; 40 preflight checks",
              f"{'same design' if same else 'another design'}; {tl}; {preflight} preflight checks")
    finally:
        os.chdir(cwd)


def section3_details():
    print("\n== Search design (Section 3.2, Table 2), Table 3 and Fig. 2 captions, and the bfloat16 grid (footnote) ==")

    def idx(base, study):
        return [json.loads(l) for l in open(os.path.join(ROOT, base, study, "index.jsonl"), encoding="utf-8")
                if l.strip()]

    def hp(r):
        return tuple(sorted((k, repr(v)) for k, v in r.items() if k.startswith(("optimizer.", "sam."))))

    # Section 3.2: "Every optimizer and every sharpness method with hyperparameters draws the same
    # number of search trials". Table 2: Sobol trials per search 32 (vision) and 6 (language), "the
    # same for every optimizer and for every sharpness method" (note a); search runs of 30 epochs and
    # 3 seeds (vision), 4 epochs and 1 seed (language). A trial is one distinct sampled configuration,
    # and every trial must have run on every seed: on one and the same set of seeds, across every
    # search of the domain. Every optimizer and method of the study must have its search (the names
    # searched, copied here from the records, are compared too).
    for base, dom, want, opt_names, sam_names in (
            ("results", "vision", (32, 30, 3), "adamw,kl-shampoo,kl-soap,sgd,soap", "asam,looksam,mesa,msam,saf,sam"),
            ("results_llm_h100", "language", (6, 4, 1), "adamw,kl-shampoo,kl-soap,sgd,soap", "asam,looksam,mesa,msam,sam")):
        opt, sam = idx(base, "opt_search"), idx(base, "sam_search")
        got, names, seed_sets = set(), [], set()
        for key, rows in (("optimizer", opt), ("sam", [r for r in sam if r["sam"] != "erm"])):
            names.append(",".join(sorted({r[key] for r in rows})))
            for name in {r[key] for r in rows}:
                rs = [r for r in rows if r[key] == name]
                trial = collections.defaultdict(set)
                for r in rs:
                    trial[hp(r)].add(r["seed"])
                got.add((len(trial), *sorted({r["epochs"] for r in rs}), *sorted({len(v) for v in trial.values()})))
                seed_sets |= {tuple(sorted(v)) for v in trial.values()}
        check(f"Table 2, {dom}: every optimizer and sharpness method draws {want[0]} trials at {want[1]} epochs and "
              f"{want[2]} seed(s) (each trial on every seed: one seed set for every trial of the domain; the "
              f"optimizers and methods searched)",
              f"{repr({want})}; 1 seed set; {opt_names}; {sam_names}",
              f"{repr(got)}; {len(seed_sets)} seed set{'s' * (len(seed_sets) != 1)}; {'; '.join(names)}")
        check(f"{dom}: '...with hyperparameters': ERM, which has none, runs one configuration in the sharpness search",
              1, len({hp(r) for r in sam if r["sam"] == "erm"}))
        if dom == "language":
            # Table 2, note b: "SGD was searched twice": its superseded first search drew the same budget.
            old = [r for r in idx(base, os.path.join("superseded", "opt_search")) if r["optimizer"] == "sgd"]
            check("Table 2, note b: language SGD searched twice (its superseded search drew 6 trials at 4 epochs and 1 seed too)",
                  "6/4/1", f"{len({hp(r) for r in old})}/{'/'.join(str(e) for e in sorted({r['epochs'] for r in old}))}/"
                  f"{len({r['seed'] for r in old})}")
        # "optimizer hyperparameters on ERM, sharpness hyperparameters on AdamW, both on one
        # reference task (ResNet/CIFAR-10; GPT-2 355M)"
        design = (sorted({(r["model"], r["dataset"]) for r in opt + sam}), sorted({r["sam"] for r in opt}),
                  sorted({r["optimizer"] for r in sam}))
        ref = ("resnet", "cifar10") if dom == "vision" else ("gpt2-medium", "wikitext103")
        check(f"{dom}: one factor at a time on the reference task", repr(([ref], ["erm"], ["adamw"])), repr(design))

    # Table 2, row "Evaluation runs": 50 epochs, 5 seeds (vision); 4 epochs, 3 seeds (language), note c:
    # "Five for ten 774M AdamW and KL-Shampoo cells".
    for base, dom, epochs, seeds in (("results", "vision", 50, 5), ("results_llm_h100", "language", 4, 3)):
        rows = idx(base, "headline")
        cells = collections.defaultdict(set)
        for r in rows:
            cells[(r["model"], r["dataset"], r["optimizer"], r["sam"])].add(r["seed"])
        # The seeds per cell are counted without reference to the stated number: the fewest any cell
        # has (vision: every cell; language: the cells without the seed supplement).
        sizes = sorted({len(v) for v in cells.values()})
        base_seeds = sizes[0]
        got = f"{'/'.join(str(e) for e in sorted({r['epochs'] for r in rows}))}/{base_seeds}"
        stated = f"{epochs}/{seeds}"
        if dom == "vision" and len(sizes) > 1:
            got += f" (cells hold {'/'.join(str(n) for n in sizes)} seeds)"
        if dom == "language":
            # "...4 epochs and 3 (language; 5 for ten 774M AdamW and KL-Shampoo cells)": the seed
            # supplement (the llm-h100 headline restricted to those cells with --seeds 3,4, or
            # run_seed_supplement.py) added seeds 3-4 to exactly those cells.
            # The cells are counted by their seed sets: exactly the evaluation seeds plus 3 and 4, every
            # other cell exactly the evaluation seeds (a supplemented cell that lost a seed shows up).
            three = set(range(base_seeds))
            extra = [k for k, v in cells.items() if v == three | {3, 4}]
            odd = sum(v not in (three, three | {3, 4}) for v in cells.values())
            got += (f"; {len(extra)} cells at 5: " + ",".join(sorted({f"{k[0]}/{k[2]}" for k in extra}))
                    + (f"; {odd} cells with other seed sets" if odd else ""))
            stated += "; 10 cells at 5: gpt2-large/adamw,gpt2-large/kl-shampoo"
            # Section 3's "language seed supplement" command: --only headline --models gpt2-large
            # --optimizers adamw,kl-shampoo --sams erm,sam,asam,msam,mesa --seeds 3,4.
            extra_rows = [r for r in rows if r["seed"] >= base_seeds]
            check("the seed-supplement command's cells and seeds (gpt2-large; adamw,kl-shampoo; erm,sam,asam,msam,mesa; 3,4)",
                  "gpt2-large; adamw,kl-shampoo; asam,erm,mesa,msam,sam; 3,4",
                  "; ".join(",".join(sorted({str(r[k]) for r in extra_rows})) for k in ("model", "optimizer", "sam", "seed")))
        check(f"Table 2, {dom}: evaluation runs at {epochs} epochs and {seeds} seeds"
              + (" (5 for ten 774M AdamW and KL-Shampoo cells)" if dom == "language" else ""), stated, got)

    # Table 3's caption: "Cells average 5 seeds (vision) or 3-5 (language)" -- finite seeds per cell,
    # in both vision columns, counted from the index rows; and the seeds behind the means the table
    # ranks (analysis.select_best's n_seeds), which pools a cell's seeds only when their configuration
    # agrees: a cell split into several configurations, or a count that differs, is reported.
    for base, dom, metric, stated in (("results", "vision", "test_acc_at_best_val", "5"),
                                      ("results_supplementary", "vision, supplementary run", "test_acc_at_best_val", "5"),
                                      ("results_llm_h100", "language", "test_ppl_at_best_val", "3-5")):
        n = collections.Counter()
        for r in idx(base, "headline"):
            v = r.get(metric)
            n[(r["model"], r["dataset"], r["optimizer"], r["sam"])] += (
                isinstance(v, (int, float)) and not isinstance(v, bool) and bool(np.isfinite(v)))
        lo, hi = min(n.values()), max(n.values())
        got = f"{lo}" if lo == hi else f"{lo}-{hi}"
        best = A.select_best(A.load(os.path.join(ROOT, base, "headline", "index.jsonl")), report_metric=metric)
        s_lo, s_hi = int(best["n_seeds"].min()), int(best["n_seeds"].max())
        ranked = f"{s_lo}" if s_lo == s_hi else f"{s_lo}-{s_hi}"
        split = int((best["n_configs"] > 1).sum())
        if ranked != got or split or len(best) != len(n):
            got += (f" (the ranked means: {ranked} seeds over {len(best)} of {len(n)} cells, "
                    f"{split} cell{'s' * (split != 1)} with several configurations)")
        check(f"Table 3: {dom} cells average {stated} seeds (the index rows and the ranked means)", stated, got)

    lm = A.load(os.path.join(ROOT, "results_llm_h100", "headline", "index.jsonl"))
    M = "test_ppl_at_best_val"
    best = A.select_best(lm, report_metric=M)
    # Results, second paragraph: "at 124M and 355M the four non-SGD optimizers sit within about
    # 2% of one another in test perplexity" -- in every sharpness-axis setting (the widest of the
    # twelve spreads is 124M Momentum-SAM's, 2.24%; the ERM cells alone give 1.96% and 1.44%).
    spreads = []
    for model in ("gpt2", "gpt2-medium"):
        for _, e in best[(best["model"] == model) & best["optimizer"].isin(NON_SGD_OPTS)].groupby("sam"):
            e = e[f"{M}_mean"].astype(float)
            spreads.append(100 * (e.max(skipna=False) - e.min(skipna=False)) / e.min(skipna=False))
    spreads, note = _finite(spreads)
    check(f"at 124M and 355M the four non-SGD optimizers sit within about 2% (widest of {len(spreads)} settings)",
          "2", f"{max(spreads):.0f}" + note)
    raw_all = [json.loads(l) for l in open(os.path.join(ROOT, "results_llm_h100", "headline", "index.jsonl"),
                                           encoding="utf-8") if l.strip()]
    # Results, second paragraph: "SGD ranks last at 124M and 355M, third at 774M" -- its rank
    # among the five optimizers in every sharpness-axis setting of each size; a size whose
    # settings disagree would list every rank it takes.
    place = {}
    for (model, _), c in best.groupby(["model", "sam"]):
        r = dict(zip(c["optimizer"], A.rank_cells(c[f"{M}_mean"], lower_is_better=True)))
        place.setdefault(model, set()).add(f"{r['sgd']:g}")
    check("SGD ranks last at 124M and 355M, third at 774M (every sharpness-axis setting)",
          "gpt2:5 gpt2-medium:5 gpt2-large:3",
          " ".join(f"{m}:{'/'.join(sorted(place[m]))}" for m in ("gpt2", "gpt2-medium", "gpt2-large")))
    # Section 3.2: "every method but LookSAM ranks better than ERM" on language (Table 3). The Conclusion's
    # "the best-ranked method, SAM" is the language column's first-ranked sharpness setting (``rank_table``).
    ranks = _rankings(lm, M, True)["sam"]
    check("language: every sharpness method but LookSAM ranks better than ERM (Table 3)",
          "asam,mesa,msam,sam", ",".join(sorted(k for k, v in ranks.items() if v[0] < ranks["erm"][0])))
    # Fig. 2's caption: "Color, normalized per panel, saturates for outliers": the outliers are SGD's
    # off-scale cells. plots.headline_heatmap clamps each panel's
    # worse tail at the most extreme value inside a Tukey fence (Q3 + 1.5 IQR); the cells beyond it
    # are the ones whose colour saturates. They must be SGD cells, and every panel's SGD cells either
    # all inside or all beyond (124M and 355M beyond, 774M inside).
    off = {}
    for model in ("gpt2", "gpt2-medium", "gpt2-large"):
        c = best[best["model"] == model]
        v = c[f"{M}_mean"].astype(float).to_numpy()
        q1, q3 = np.percentile(v, [25, 75])
        out = set(c.loc[v > q3 + 1.5 * (q3 - q1), "optimizer"])
        n_out = int((v > q3 + 1.5 * (q3 - q1)).sum())
        off[model] = ("sgd" if out == {"sgd"} and n_out == int((c["optimizer"] == "sgd").sum())
                      else "none" if not out else ",".join(sorted(out)))
    # Fig. 2's caption: "numbers are unclamped seed means (two 355M SGD cells include collapsed runs)".
    coll = [r for r in raw_all if r["best_val_acc"] < 0.1]   # a NaN is never below 0.1: such runs are reported
    check("Fig. 2: two 355M SGD cells include collapsed runs",
          "gpt2-medium/sgd: 2 cells", ", ".join(sorted({f"{r['model']}/{r['optimizer']}" for r in coll}))
          + f": {len({(r['model'], r['optimizer'], r['sam']) for r in coll})} cells"
          + _finite(raw_all, key=lambda r: r.get("best_val_acc"))[1])
    check("Fig. 2: color saturates for outliers (SGD's whole column at 124M and 355M, nothing at 774M)",
          "gpt2:sgd gpt2-medium:sgd gpt2-large:none",
          " ".join(f"{m}:{off[m]}" for m in ("gpt2", "gpt2-medium", "gpt2-large")))

    # The footnote: perplexities "come in steps of about 0.07% (0.2% at 124M)", the resolution Fig. 2's
    # caption measures its boxed leads against (below), measured by _ppl_resolution as the smallest
    # relative gap between distinct reported values. At 355M neighbouring values are more often two
    # steps (0.136%) apart than one, as a full evaluation batch of 24 moves the mean by two steps; the
    # last, half batch of 12 moves it by one, so the resolution is 0.068%, as at 774M.
    steps = _ppl_resolution()
    for model, stated, nd in (("gpt2-large", "0.07", 2), ("gpt2-medium", "0.07", 2), ("gpt2", "0.2", 1)):
        check(f"footnote: perplexities at {model} come in steps of about {stated}%", stated, f"{steps[model]:.{nd}f}")
    # Fig. 2's caption: "at 124M and 774M its lead over the next-best cell is below the evaluation
    # resolution" -- each panel's lowest cell against the next-best, relative to the next-best (0.08% at
    # 124M, 0.18% at 355M, 0.045% at 774M), against that size's step.
    below = []
    for model in ("gpt2", "gpt2-medium", "gpt2-large"):
        v = sorted(best[best["model"] == model][f"{M}_mean"].astype(float))
        if 100 * (v[1] - v[0]) / v[1] < steps[model]:
            below.append(model)
    check("Fig. 2: the boxed (lowest) cell's margin is below the evaluation resolution at 124M and 774M only",
          "gpt2 gpt2-large", " ".join(below))


def validation_selection():
    """Section 3: "Every configuration is selected on validation accuracy (next-token accuracy for
    language)". For every optimizer and sharpness method that has something searched, in every cell it
    was searched in (the reference task in the main study's two domains; in the supplementary run each
    task for an optimizer and each optimizer for a sharpness method), every evaluation run must use the
    settings of the search trial with the highest mean validation accuracy over the search seeds
    (``best_val_acc`` of the search index, next-token accuracy for language), where a trial that lost
    seeds to divergence wins only if every trial lost at least as many: the rule ``analysis.select_best``
    and the supplementary run's selection apply, recomputed here from the search records without the
    package's selection code. Settings are compared as the records hold them (SAF's as run), on every
    setting the search trial records; every trial must have run once on each seed of its search, and an
    exact tie for the top accepts either trial. The language and supplementary runs freeze their
    selections in ``selection.json`` and reuse them on every launch, so those files are compared with the
    validation-best trials too (on the settings they hold, which must include every setting that varies
    between the trials)."""
    print("\n== Every configuration is selected on validation accuracy (Section 3) ==")
    import math

    def settings(r, prefix):
        return {k[len(prefix):]: v for k, v in r.items() if k.startswith(prefix) and v is not None}

    def best_trials(rows, prefix):
        # (validation-best trials, trials not run exactly once on each seed of the search)
        trials = {}
        for r in rows:
            hp = settings(r, prefix)
            trials.setdefault(json.dumps(hp, sort_keys=True), (hp, collections.defaultdict(list)))[1][r["seed"]].append(
                r.get("best_val_acc"))
        seeds = {r["seed"] for r in rows}
        scored, irregular = [], 0
        for hp, by_seed in trials.values():
            if set(by_seed) != seeds or any(len(v) != 1 for v in by_seed.values()):
                irregular += 1
                continue
            vals = [v[0] for v in by_seed.values()]
            fin = [float(v) for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)]
            if fin:
                scored.append((len(vals) - len(fin), sum(fin) / len(fin), hp))
        if not scored:
            return [], irregular
        fewest = min(s[0] for s in scored)
        top = max(s[1] for s in scored if s[0] == fewest)
        return [s[2] for s in scored if s[0] == fewest and s[1] >= top - 1e-12], irregular

    parts, ties, irregular, off = [], [], 0, []
    for root, label in (("results", "vision"), ("results_llm_h100", "language"), ("results_supplementary", "supplementary")):
        opt, sam = _rows(root, "opt_search", "index.jsonl"), _rows(root, "sam_search", "index.jsonl")
        runs = _rows(root, "headline", "index.jsonl")
        path = os.path.join(ROOT, root, "selection.json")
        frozen = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None
        per_task = root == "results_supplementary"
        cells = []
        for task, name in sorted({((r["model"], r["dataset"]) if per_task else None, r["optimizer"]) for r in opt}, key=repr):
            mine = lambda r: r["optimizer"] == name and (task is None or (r["model"], r["dataset"]) == task)
            held = (frozen["opt_tuned"][f"{task[0]}/{task[1]}"] if per_task else frozen["opt_tuned"]).get(name) if frozen else None
            cells.append(("optimizer.", [r for r in opt if mine(r)], [r for r in runs if mine(r)], held,
                          f"{label} {'/'.join(task) + ' ' if task else ''}{name}"))
        for base, name in sorted({(r["optimizer"], r["sam"]) for r in sam}):
            searched = [r for r in sam if r["sam"] == name and r["optimizer"] == base]
            used = [r for r in runs if r["sam"] == name and (not per_task or r["optimizer"] == base)]
            held = (frozen["sam_tuned"][base] if per_task else frozen["sam_tuned"]).get(name) if frozen else None
            cells.append(("sam.", searched, used, held, f"{label} {name} under {base}"))
        n = used_ok = held_ok = 0
        for prefix, searched, used, held, where in cells:
            best, bad = best_trials(searched, prefix)
            irregular += bad
            if best and not any(best):                    # nothing searched (ERM)
                continue
            n += 1
            if len(best) > 1:
                ties.append(where)
            ok = bool(used) and any(all(_same_value(r.get(prefix + k), v) for r in used for k, v in hp.items()) for hp in best)
            used_ok += ok
            if frozen is not None:
                varying = {k for r in searched for k in settings(r, prefix)
                           if len({json.dumps(settings(x, prefix).get(k)) for x in searched}) > 1}
                frz = held is not None and varying <= set(held) and any(
                    all(k in hp and _same_value(v, hp[k]) for k, v in held.items()) for hp in best)
                held_ok += frz
                ok = ok and frz
            if not ok:
                off.append(where)
        parts.append(f"{label} {used_ok} of {n}" + (f" (selection.json {held_ok} of {n})" if frozen is not None else ""))
    check("every configuration is selected on validation accuracy (next-token accuracy for language): every "
          "evaluation run uses its search's validation-best trial, by mean over the search seeds (selections per "
          "cell; a frozen selection.json names that trial too; exact ties for the top, which accept either trial: "
          "one, the supplementary run's Momentum-SAM under KL-SOAP)",
          "vision 11 of 11; language 10 of 10 (selection.json 10 of 10); supplementary 70 of 70 (selection.json "
          "70 of 70); ties: supplementary msam under kl-soap",
          "; ".join(parts) + f"; ties: {', '.join(ties) or 'none'}"
          + (f"; {irregular} trial{'s' * (irregular != 1)} not run once on each seed" if irregular else "")
          + (f" (e.g. {off[0]})" if off else ""))


def epoch_rule():
    print("\n== Language epochs chosen on validation perplexity instead of accuracy (Section 5) ==")
    # Language runs keep the epoch with the best validation next-token accuracy and report test
    # perplexity there. The Limitations state what changes if the epoch is chosen on validation
    # perplexity instead: recomputed here from each run's per-epoch history (the earliest
    # minimum, compared exactly, as the trainer's strict '>' keeps the earliest maximum of accuracy).
    # Some runs reach their lowest validation perplexity at more than one epoch; the latest of those
    # epochs is taken too, the first two claims must hold either way, and the count of SAM's wins is
    # given for both.
    alt, late, tied, gaps = {}, {}, {}, set()
    for f in glob.glob(os.path.join(ROOT, "results_llm_h100", "headline", "*.json")):
        rid = os.path.basename(f)[:-5]
        h, gap = _finite(json.load(open(f, encoding="utf-8"))["history"], lambda e: e.get("val_ppl"))
        if gap:                                          # an epoch without a finite validation perplexity
            gaps.add(rid)
        if h:
            low = min(e["val_ppl"] for e in h)
            at = [e for e in h if e["val_ppl"] == low]           # every epoch at the lowest
            alt[rid], late[rid], tied[rid] = at[0].get("test_ppl"), at[-1].get("test_ppl"), len(at) > 1
    M = "test_ppl_at_best_val"
    lm = A.load(os.path.join(ROOT, "results_llm_h100", "headline", "index.jsonl"))
    missing = sorted(set(lm["run_id"]) - set(alt))
    if missing:                                          # no silent fallback to the accuracy-selected value
        raise RuntimeError(f"{len(missing)} language headline runs have no per-epoch record: {missing[:3]}")
    # A test perplexity that is not a finite number at an epoch taken would leave its run out of its cell's
    # mean unseen (pandas skips a NaN), and an epoch whose validation perplexity is not one (or is missing)
    # could have been the one taken: such runs are named, so each claim below fails.

    def named(runs, what):
        return (f" ({len(runs)} run{'s' * (len(runs) != 1)} {what}: {', '.join(runs[:2])}"
                + (", ..." if len(runs) > 2 else "") + ")" if runs else "")
    lost = named(sorted(r for r in lm["run_id"] if len(_finite([alt[r], late[r]])[0]) < 2),
                 "without a finite test perplexity at an epoch taken") + \
        named(sorted(r for r in lm["run_id"] if r in gaps),
              "with an epoch whose validation perplexity is not finite or is missing")
    lm_alt = lm.assign(**{M: [alt[r] for r in lm["run_id"]]})
    lm_late = lm.assign(**{M: [late[r] for r in lm["run_id"]]})
    order = {}
    for name, df in (("accuracy", lm), ("perplexity", lm_alt), ("latest", lm_late)):
        out = _rankings(df, M, True)
        first = _at_extreme({k: v[0] for k, v in out["optimizer"].items()})   # a tie for first names them all
        bad = sorted(k for k, v in out["sam"].items() if not np.isfinite(v[0]))   # never ahead, never dropped
        ahead = sorted(k for k, v in out["sam"].items() if round(v[0], 9) < round(out["sam"]["erm"][0], 9))
        order[name] = (first, ",".join(ahead + ([f"not finite: {', '.join(bad)}"] if bad else [])))

    def either(i):                                       # the earliest tied epoch's result; the latest's if it differs
        a, b = order["perplexity"][i], order["latest"][i]
        return a if a == b else f"{a} (the latest tied epochs: {b})"
    # "Choosing the epoch on validation perplexity rather than accuracy keeps KL-SOAP first and
    # every method but LookSAM better ranked than ERM, while SAM beats or ties ERM in 9 of the 12
    # combinations (11 on accuracy)."
    check("on perplexity KL-SOAP stays first on Table 3's language optimizer axis (whichever of a run's epochs at "
          "its lowest validation perplexity is taken)", "kl-soap/kl-soap", f"{order['accuracy'][0]}/{either(0)}" + lost)
    check("...and every sharpness method but LookSAM stays better ranked than ERM (either way)", "asam,mesa,msam,sam",
          either(1) + lost)

    # "Beats or ties" counts a pair as a tie when SAM's mean test perplexity exceeds ERM's by less than a
    # tenth of the evaluation resolution of that size (_ppl_resolution; study_limitations.md §2.10 states
    # the rule): two cell means closer than that are not told apart by the evaluation. On perplexity one
    # pair, 774M KL-SOAP, is such a tie (its means differ by 2e-6, 0.00002%: ERM's three seeds and SAM's
    # sit on points of the 0.068% lattice whose logarithms have the same mean, and the difference comes
    # from averaging perplexities rather than their logarithms); counted only at exact equality it would
    # be a loss, and the count 8. The count is also given at exact equality and for the strict wins, so a
    # change in either shows; the nearest pair to the tolerance is reported too, so a tie rule that
    # decides a pair by a hair would show.
    steps = _ppl_resolution()

    def wins_of(df):
        best = A.select_best(df, report_metric=M)
        wins = exact = strict = cells = 0
        nearest = []
        for model in ("gpt2", "gpt2-medium", "gpt2-large"):
            for opt in NON_SGD_OPTS:
                cell = best[(best["model"] == model) & (best["optimizer"] == opt)]
                v = {r["sam"]: r[f"{M}_mean"] for _, r in cell.iterrows()}
                rel = 100 * (v["sam"] - v["erm"]) / v["erm"]           # SAM's excess over ERM, in percent
                tol = steps[model] / 10
                cells += 1
                wins += rel < tol
                exact += round(v["sam"], 9) <= round(v["erm"], 9)
                strict += rel <= -tol
                nearest.append(abs(abs(rel) - tol) / tol)               # 0 when a pair sits on the tolerance
        return wins, exact, strict, cells, min(nearest)
    (wins, exact, strict, cells, near), (wins_acc, *_, near_acc), (wins_late, *_, near_late) = \
        wins_of(lm_alt), wins_of(lm), wins_of(lm_late)
    near = min(near, near_acc, near_late)
    n_tied = sum(tied[r] for r in lm["run_id"])
    check("...while SAM beats or ties ERM in 9 of the 12 combinations (11 on accuracy), a gap below a tenth of the "
          "size's evaluation resolution counting as a tie (each run at the earliest of its epochs at its lowest "
          "validation perplexity, as the trainer keeps the earliest best epoch; the count at exact equality, the "
          "strict wins, the count at the latest of the tied epochs, and whether any pair lies within half a "
          "tolerance of the tolerance)",
          "9 of 12 (11 on accuracy); 8 at exact equality; 7 strict wins; 16 runs reach their lowest validation "
          "perplexity at more than one epoch, the latest gives 10 of 12; no pair near the tolerance",
          f"{wins} of {cells} ({wins_acc} on accuracy); {exact} at exact equality; {strict} strict wins; {n_tied} runs "
          f"reach their lowest validation perplexity at more than one epoch, the latest gives {wins_late} of {cells}; "
          + ("no pair near the tolerance" if near >= 0.5 else f"a pair within {near:.2f} tolerances of it") + lost)


def _rankings(index_path, metric, lower_is_better):
    """Re-derive the aggregate rank table from the raw run records.

    Table 3 is checked against the *logs*, not against the ``rankings.csv`` that
    ``hpsearch.py`` writes and that could go stale. Both compute the table with
    ``analysis.rank_table`` (complete groups only, average ranks for ties, a 5,000-resample
    percentile bootstrap drawing for all names from one ``default_rng(0)`` stream in the order
    the names first appear), as does ``plots.rank_summary``, so the three agree exactly. The mean
    ranks and group counts are also recomputed without that code (``_plain_mean_ranks``), so a fault
    in it cannot pass for the manuscript's numbers.
    """
    df = A.load(index_path) if isinstance(index_path, str) else index_path
    best = A.select_best(df, report_metric=metric)
    return {by: A.rank_table(best, by, cell, metric, lower_is_better)
            for by, cell in (("sam", ["model", "dataset", "optimizer"]),
                             ("optimizer", ["model", "dataset", "sam"]))}


def _plain_mean_ranks(index_path, metric, lower_is_better):
    """Table 3's mean ranks and group counts straight from an evaluation index, without
    ``optframework.analysis``: each cell's (model, dataset, optimizer, sharpness setting) mean over its
    seeds' finite values; in each group of a column (model, dataset and the other axis) that holds every
    name of the column, the names ranked 1 = best, means compared at nine decimals, ties sharing their
    average rank and a cell without a finite value ranked last; each name's mean over those groups.
    An evaluation cell holds one configuration, so its mean is the selected configuration's; a cell
    holding more, or a duplicated run, would make these ranks differ from ``_rankings``' and fail.
    Returns ``{"optimizer" or "sam": ({name: mean rank}, groups)}``."""
    import math
    values = collections.defaultdict(list)
    for r in (json.loads(l) for l in open(index_path, encoding="utf-8") if l.strip()):
        v = r.get(metric)
        values[(r["model"], r["dataset"], r["optimizer"], r["sam"])].append(
            float(v) if v is not None and math.isfinite(float(v)) else None)
    sign = 1 if lower_is_better else -1                  # a smaller score is a better rank
    score = {}
    for k, vs in values.items():
        fin = [v for v in vs if v is not None]
        score[k] = sign * round(math.fsum(fin) / len(fin), 9) if fin else math.inf
    out = {}
    for kind, axis, other in (("optimizer", 2, 3), ("sam", 3, 2)):
        names = {k[axis] for k in score}
        groups = collections.defaultdict(dict)
        for k, s in score.items():
            groups[(k[0], k[1], k[other])][k[axis]] = s
        ranks = collections.defaultdict(list)
        complete = [g for g in groups.values() if set(g) == names]
        for g in complete:
            for name, s in g.items():
                ranks[name].append(1 + sum(t < s for t in g.values()) + (sum(t == s for t in g.values()) - 1) / 2)
        out[kind] = ({name: math.fsum(rs) / len(rs) for name, rs in ranks.items()}, len(complete))
    return out


def _task_intervals(index_path, metric, lower_is_better, by="optimizer", other="sam"):
    """Mean-rank intervals when whole tasks (model, dataset) are resampled, each carrying all of its
    groups, instead of single groups: 5,000 resamples from ``default_rng(0)``, one draw of tasks per
    resample shared by every name (study_limitations.md §2.9)."""
    df = A.load(index_path) if isinstance(index_path, str) else index_path
    best = A.select_best(df, report_metric=metric)
    names = set(best[by])
    task_of, ranks = [], {}
    for (model, dataset, _), c in best.groupby(["model", "dataset", other]):
        if set(c[by]) < names:
            continue
        for name, r in zip(c[by], A.rank_cells(c[f"{metric}_mean"], lower_is_better)):
            ranks.setdefault(name, []).append(float(r))
        task_of.append((model, dataset))
    tasks = sorted(set(task_of))
    rows = [np.flatnonzero([t == k for t in task_of]) for k in tasks]
    draws = np.random.default_rng(0).integers(0, len(tasks), size=(5000, len(tasks)))
    out = {}
    for name, rs in ranks.items():
        rs = np.asarray(rs, float)
        means = [rs[np.concatenate([rows[k] for k in d])].mean() for d in draws]
        out[name] = tuple(float(x) for x in np.percentile(means, [2.5, 97.5]))
    return out


def rank_table():
    print("\n== Rank table: every mean rank and every CI endpoint, in its three columns (Table 3) ==")
    # (mean rank, CI low, CI high) exactly as printed in the manuscript.
    stated = {
        ("vision", "optimizer"): {
            "soap": (1.37, 1.19, 1.56), "kl-shampoo": (2.93, 2.64, 3.20),
            "kl-soap": (3.45, 3.07, 3.80), "adamw": (3.55, 3.25, 3.86),
            "sgd": (3.71, 3.40, 4.00)},
        ("vision", "sam"): {
            "erm": (2.68, 2.16, 3.21), "msam": (3.35, 2.68, 4.03),
            "mesa": (3.65, 3.10, 4.18), "saf": (3.80, 3.33, 4.30),
            "asam": (4.05, 3.63, 4.46), "sam": (4.18, 3.61, 4.73),
            "looksam": (6.30, 5.88, 6.68)},
        # The supplementary vision run (second column), ranked exactly as the main study.
        ("vision-supp", "optimizer"): {
            "soap": (1.77, 1.57, 1.96), "kl-shampoo": (2.64, 2.39, 2.89),
            "kl-soap": (1.80, 1.61, 2.02), "adamw": (4.21, 4.02, 4.39),
            "sgd": (4.57, 4.43, 4.71)},
        ("vision-supp", "sam"): {
            "erm": (3.65, 3.15, 4.13), "msam": (3.38, 2.65, 4.10),
            "mesa": (3.41, 2.83, 4.01), "saf": (4.10, 3.58, 4.65),
            "asam": (4.05, 3.48, 4.63), "sam": (4.79, 4.15, 5.41),
            "looksam": (4.63, 4.02, 5.23)},
        ("language", "optimizer"): {
            "kl-soap": (1.81, 1.42, 2.22), "soap": (2.56, 2.06, 3.06),
            "kl-shampoo": (2.67, 2.06, 3.28), "adamw": (3.64, 3.08, 4.19),
            "sgd": (4.33, 3.89, 4.78)},
        ("language", "sam"): {
            "sam": (2.73, 2.30, 3.17), "mesa": (2.87, 2.00, 3.80),
            "asam": (3.00, 2.30, 3.73), "msam": (3.80, 3.00, 4.57),
            "erm": (3.90, 3.17, 4.57), "looksam": (4.70, 3.63, 5.60)},
    }
    # The caption: "vision 56 and 40 for optimizer and sharpness axes, language 18 and 15".
    cells = {"vision": (56, 40), "vision-supp": (56, 40), "language": (18, 15)}
    # The bold entry (1 = best) of each column, as printed.
    bold = {"vision": ("soap", "erm"), "vision-supp": ("soap", "msam"), "language": ("kl-soap", "sam")}
    domains = (("vision", "results", "test_acc_at_best_val", False),
               ("vision-supp", "results_supplementary", "test_acc_at_best_val", False),
               ("language", "results_llm_h100", "test_ppl_at_best_val", True))
    import math
    got_all, plain_all = {}, {}
    for domain, path, metric, lower in domains:
        index = os.path.join(ROOT, path, "headline", "index.jsonl")
        got = got_all[domain] = _rankings(index, metric, lower)
        plain = plain_all[domain] = _plain_mean_ranks(index, metric, lower)
        for kind in ("optimizer", "sam"):
            for name, (mr, lo, hi) in stated[(domain, kind)].items():
                g_mr, g_lo, g_hi, _ = got[kind][name]
                p_mr = plain[kind][0].get(name, math.nan)
                # Rounded half up, as Table 3 prints them: a mean rank or CI end can be an exact
                # half (the supplementary run's LookSAM, 4.625, prints 4.63), which Python's round()
                # would take to the even neighbour; the 1e-9 also absorbs floating-point noise. The
                # mean rank compared is the plain recomputation's; should analysis.rank_table, which
                # builds the table and its intervals, give another, the check prints both and fails.
                check(f"{domain}/{kind}/{name} mean rank", f"{mr:.2f}", f"{round(p_mr + 1e-9, 2):.2f}"
                      + ("" if abs(p_mr - g_mr) <= 1e-9 else f" (analysis.rank_table: {g_mr:.4f})"))
                check(f"{domain}/{kind}/{name} CI", f"[{lo:.2f}, {hi:.2f}]",
                      f"[{round(g_lo + 1e-9, 2):.2f}, {round(g_hi + 1e-9, 2):.2f}]")
            n, g_n = plain[kind][1], next(iter(got[kind].values()))[3]
            check(f"{domain} pooled {kind} groups", str(cells[domain][0 if kind == "optimizer" else 1]),
                  f"{n}" + ("" if n == g_n else f" (analysis.rank_table: {g_n})"))
        firsts = tuple(_at_extreme(plain[k][0]) for k in ("optimizer", "sam"))
        check(f"{domain}: the bold (first-ranked) optimizer and sharpness setting", "/".join(bold[domain]), "/".join(firsts))
    # Abstract: "a second-order optimizer has the best mean rank in each domain, overall" (and in
    # the supplementary run); the Conclusion names it: "a second-order optimizer, SOAP or KL-SOAP, has
    # the best mean rank in each domain".
    check("the top-ranked optimizer of every column is second-order, SOAP or KL-SOAP", "3 of 3",
          f"{sum(all(t in SOAP_OR_KL_SOAP for t in _at_extreme(p['optimizer'][0]).split('=')) for p in plain_all.values())} "
          f"of {len(plain_all)}")
    # "...by a wide margin, its 95% rank CI overlapping no other optimizer's".
    g = got_all["vision"]["optimizer"]
    check("SOAP's vision rank CI (over groups) overlaps no other optimizer's", True,
          bool(g["soap"][2] < min(v[1] for k, v in g.items() if k != "soap")), fmt="{}")
    # Section 3.2: in the supplementary run "KL-SOAP draws level with SOAP" -- each one's mean rank lies
    # inside the other's CI.
    sup = got_all["vision-supp"]["optimizer"]
    check(f"supplementary run: KL-SOAP draws level with SOAP (mean ranks {sup['kl-soap'][0]:.2f} and "
          f"{sup['soap'][0]:.2f}, each inside the other's CI)", True,
          bool(sup["soap"][1] <= sup["kl-soap"][0] <= sup["soap"][2]
               and sup["kl-soap"][1] <= sup["soap"][0] <= sup["kl-soap"][2]), fmt="{}")
    # "...even when bootstrapped over whole tasks rather than groups" -- the stricter interval of
    # study_limitations.md §2.9 (SOAP [1.04, 1.87] against KL-Shampoo [2.30, 3.52]), since groups
    # sharing a task are not independent.
    t = _task_intervals(os.path.join(ROOT, "results", "headline", "index.jsonl"), "test_acc_at_best_val", False)
    check("...even when bootstrapped over whole tasks rather than groups",
          True, bool(t["soap"][1] < min(lo for name, (lo, _) in t.items() if name != "soap")), fmt="{}")


def optimizer_ranks():
    """Section 3.2, "A second-order optimizer ranks first in each domain".

    Vision: SOAP's search "also covers its betas, which AdamW's leaves at their defaults, but picks
    SOAP's defaults out of three pairs, and its median vision trial beats every other optimizer's
    best" -- the default betas of SOAP's vision search space, in every SOAP evaluation run; trials
    scored as the search scores them (validation accuracy, mean over the three seeds), on the
    reference task. Language: "The
    language ordering is the weaker: at 124M and 355M the four non-SGD optimizers sit within about 2%
    of one another in test perplexity [section3_details], and KL-Shampoo, not KL-SOAP, ranks first at
    124M"; "At 774M, where 82 of 92 non-SGD runs select their first or second epoch,
    the gain over 355M separates the two KL optimizers and lines up instead with the hyperparameters
    tuned at 355M: AdamW and KL-Shampoo, at the higher learning rates (1.5 and 1.9e-4), gain at most
    0.8%; SOAP and KL-SOAP, both at 1.0e-4 and updating their preconditioners every step, 6-9%; SGD
    overtakes AdamW and KL-Shampoo"; "Without 774M, KL-SOAP still ranks first." A cell's gain is the
    fall of its test perplexity from 355M to 774M as a share of the 355M value, per sharpness-axis
    setting; "6-9%" is the range of SOAP's and KL-SOAP's gains in whole percent. The learning rates
    are those of the 774M runs, in units of 1e-4 (tuned at 355M and reused at every size); the
    every-step updating is checked with the wall-clock premium (``second_order_wall_clock``). "On
    GPT-2, KL-SOAP ranks first overall with its betas unsearched, unlike SOAP's": the rank is
    ``rank_table``'s; the betas are a dimension of SOAP's language search space and not of KL-SOAP's,
    and the language search's trials ran with three pairs for SOAP and one for KL-SOAP.
    """
    print("\n== Optimizer ranks: SOAP's search, and the language sizes (Section 3.2) ==")
    from optframework import search as S
    dims = {k: {p.name for p in v.dims} for k, v in S.OPT_SPACES.items()}
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "results", "opt_search", "index.jsonl"),
                                        encoding="utf-8") if l.strip()]
    adamw_betas = sorted({repr(r.get("optimizer.betas")) for r in rows if r["optimizer"] == "adamw"})
    check("SOAP's vision search covers its betas, AdamW's leaves them at their defaults (0.9, 0.999)",
          "soap searches betas; adamw ['[0.9, 0.999]']",
          f"soap {'searches' if 'betas' in dims['soap'] else 'fixes'} betas; adamw "
          + ("searches betas" if "betas" in dims["adamw"] else str(adamw_betas)))
    space = next(p for p in S.OPT_SPACES["soap"].dims if p.name == "betas")
    default = S._default_value("optimizer", "soap", space)
    used = [r["optimizer.betas"] for r in _rows("results", "headline", "index.jsonl") if r["optimizer"] == "soap"]
    check("...but picks SOAP's defaults out of three pairs (the betas of every SOAP evaluation run)",
          "[0.95, 0.95] of 3: True",
          f"{default} of {len(space.choices)}: {bool(used) and all(_same_value(b, default) for b in used)}")
    trial = collections.defaultdict(list)
    for r in rows:
        key = tuple(sorted((k, repr(v)) for k, v in r.items() if k.startswith("optimizer.")))
        trial[(r["optimizer"], key)].append(r["best_val_acc"])
    per = collections.defaultdict(list)
    for (opt, _), v in trial.items():
        per[opt].append(float(np.mean(v)))
    per = {o: _finite(v) for o, v in per.items()}         # a trial with a seed without a result counts as not finite
    note = "".join(per[o][1] for o in sorted(per))
    median = float(np.median(per["soap"][0]))
    rival = max(max(v) for o, (v, _) in per.items() if o != "soap")
    check(f"...yet its median search trial ({median:.4f}) beats every other optimizer's best ({rival:.4f})",
          "True", f"{median > rival}" + note)

    M = "test_ppl_at_best_val"
    path = os.path.join(ROOT, "results_llm_h100", "headline", "index.jsonl")
    raw = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    big = [r for r in raw if r["model"] == "gpt2-large" and r["optimizer"] in NON_SGD_OPTS]
    check("at 774M 82 of 92 non-SGD runs select their first or second epoch (epochs 0-1)",
          "82 of 92", f"{sum(0 <= r['best_epoch'] <= 1 for r in big)} of {len(big)}")
    lm = A.load(path)
    best = A.select_best(lm, report_metric=M)
    gain = collections.defaultdict(list)
    for opt in NON_SGD_OPTS:
        for sam in sorted(set(best["sam"])):
            v = {m: float(best[(best["model"] == m) & (best["optimizer"] == opt) & (best["sam"] == sam)][f"{M}_mean"].iloc[0])
                 for m in ("gpt2-medium", "gpt2-large")}
            gain[opt].append(100 * (v["gpt2-medium"] - v["gpt2-large"]) / v["gpt2-medium"])
    first, note = _finite(gain["adamw"] + gain["kl-shampoo"])
    check("...AdamW and KL-Shampoo gain at most 0.8% over 355M in any cell", "0.8", f"{max(first):.1f}" + note)
    lr = {o: sorted({r["optimizer.lr"] for r in big if r["optimizer"] == o}) for o in NON_SGD_OPTS}
    check("...AdamW and KL-Shampoo at the higher learning rates (1.5 and 1.9e-4), SOAP and KL-SOAP both at 1.0e-4",
          "1.5/1.9; 1.0/1.0", "; ".join("/".join(f"{x * 1e4:.1f}" for o in pair for x in lr[o])
                                       for pair in (("adamw", "kl-shampoo"), ("soap", "kl-soap"))))
    so, note = _finite(gain["soap"] + gain["kl-soap"])
    check("...SOAP and KL-SOAP by 6-9%", "6-9", f"{min(so):.0f}-{max(so):.0f}" + note)
    behind = set()
    for _, c in best[best["model"] == "gpt2-large"].groupby("sam"):
        v = dict(zip(c["optimizer"], c[f"{M}_mean"].astype(float)))
        behind.add(",".join(sorted(k for k, x in v.items() if x > v["sgd"])))
    check("...and SGD overtakes AdamW and KL-Shampoo (in every sharpness-axis setting)",
          "adamw,kl-shampoo", "/".join(sorted(behind)))
    # "...and KL-Shampoo, not KL-SOAP, ranks first at 124M": the same ranking within the six
    # sharpness-axis groups of the 124M panel alone.
    per = _rankings(lm[lm["model"] == "gpt2"], M, True)["optimizer"]
    check(f"KL-Shampoo, not KL-SOAP, ranks first at 124M (mean ranks {per['kl-shampoo'][0]:.2f} and "
          f"{per['kl-soap'][0]:.2f})", "kl-shampoo", _at_extreme({k: v[0] for k, v in per.items()}))
    small = _rankings(lm[lm["model"] != "gpt2-large"], M, True)["optimizer"]
    check(f"without 774M KL-SOAP still ranks first (mean rank {small['kl-soap'][0]:.2f})", "kl-soap",
          _at_extreme({k: v[0] for k, v in small.items()}))
    # "On GPT-2, KL-SOAP ranks first overall [rank_table] with its betas unsearched, unlike SOAP's": the
    # language search spaces, and the betas the language search's trials ran with.
    trials = _rows("results_llm_h100", "opt_search", "index.jsonl")
    def betas(opt):
        runs = [r for r in trials if r["optimizer"] == opt]
        held = {repr(r["optimizer.betas"]) for r in runs if r.get("optimizer.betas") is not None}
        searched = "betas" in {d.name for d in S.LM_OPT_SPACES[opt].dims}
        lost = sum(r.get("optimizer.betas") is None for r in runs)   # a trial that does not record its betas
        return (f"{opt} {'searched' if searched else 'unsearched'} ({len(held)} pair{'s' if len(held) != 1 else ''} "
                f"in its trials" + (f", {lost} without betas" if lost else "") + ")")
    check("on GPT-2 KL-SOAP's betas are unsearched, unlike SOAP's (language search space; pairs the search's trials ran with)",
          "kl-soap unsearched (1 pair in its trials); soap searched (3 pairs in its trials)",
          f"{betas('kl-soap')}; {betas('soap')}")


def vision_sharpness_gains():
    """Table 4's Momentum-SAM row counts "the 30 pairs" of method and optimizer; this checks that the
    main study has 30 such pairs of 8 tasks each (the row itself is checked in ``both_runs_sharpness``).
    A gain is a method's cell mean minus ERM's on the same task and optimizer, in percentage points of
    accuracy; a pair's gain is the mean over its 8 tasks. Table 4 gives the methods' mean gains, by
    optimizer family and for Momentum-SAM with AdamW, under both protocols (``both_runs_sharpness``).
    """
    print("\n== Vision: sharpness gains over ERM, by optimizer (Section 3.2) ==")
    M = ACC
    best = A.select_best(A.load(os.path.join(ROOT, "results", "headline", "index.jsonl")), report_metric=M)
    gain = {}
    for (model, dataset, opt), c in best.groupby(["model", "dataset", "optimizer"]):
        v = dict(zip(c["sam"], c[f"{M}_mean"].astype(float)))
        gain[(model, dataset, opt)] = {k: 100 * (x - v["erm"]) for k, x in v.items() if k != "erm"}
    methods = sorted(next(iter(gain.values())))
    pairs = {(k, o): [g[k] for (_, _, oo), g in gain.items() if oo == o]
             for o in sorted({k[2] for k in gain}) for k in methods}
    check("30 method--optimizer pairs (6 methods x 5 optimizers), 8 tasks each", "30, 8",
          f"{len(pairs)}, {'/'.join(str(n) for n in sorted({len(v) for v in pairs.values()}))}")


def hessian_probe():
    """Table 4, block "Sharpness probe: final top Hessian eigenvalue", and Section 3.2: "With a
    second-order optimizer SAM still mostly reaches flatter minima than ERM in both runs, though not
    higher mean accuracy" (24 and 20 of the 24 groups; the row "SAM's mean accuracy gain over ERM in
    all 24 groups", a mean over every group in both runs: over the supplementary run's 20 flatter
    groups alone it would be -0.09 [-0.21, 0.02]); Section 5: "The Hessian probe ran only on vision, where sharpness does not order
    generalization consistently (Table 4)": no language run was configured with the probe
    (``hessian_sharpness``, in every language record) and no language evaluation run has a value.

    Sharpness is the final Hessian top eigenvalue. The pooled correlation is taken per task, over the
    task's 175 runs (35 configurations x 5 seeds), because pooling the eight tasks would measure how
    hard each task is; "tracks the optimizer" is the share of the variance of the eigenvalue's ranks
    that lies between optimizers (over half on a task counts); the within-optimizer correlation is
    Spearman's over a group's 35 runs, Benjamini-Hochberg-corrected at 5% over the study's 40
    groups. "Flatter" compares SAM's and ERM's seed-mean eigenvalue in each group of one
    second-order optimizer on one task; "not higher accuracy" is SAM's mean seed-paired gain over
    ERM with the second-order optimizers. A run without a finite eigenvalue is counted by the first
    check; one without a finite accuracy is reported with the pooled correlation of the main study or
    supplementary run that holds it.
    """
    print("\n== The Hessian probe (Table 4, last block; Sections 3.2 and 5) ==")
    from scipy import stats as _st
    H = "final_hessian_lambda_max"
    vis = A.load(os.path.join(ROOT, "results", "headline", "index.jsonl"))
    supp = A.load(os.path.join(SUPP, "headline", "index.jsonl"))
    lm = A.load(os.path.join(ROOT, "results_llm_h100", "headline", "index.jsonl"))
    fin = lambda df: df[np.isfinite(df[H].astype(float))]
    check("the sharpness probe covers the eight vision tasks (tasks with a value; evaluation runs with a value, "
          "main study + supplementary run)", "8 + 8; 1400 + 1400 of 1400 + 1400",
          f"{len(fin(vis).groupby(['model', 'dataset']))} + {len(fin(supp).groupby(['model', 'dataset']))}; "
          f"{len(fin(vis))} + {len(fin(supp))} of {len(vis)} + {len(supp)}")
    lm_cfg = [json.load(open(f, encoding="utf-8"))["config"]
              for root in ("results_llm_h100", "results_calib", "results_rho_tuned", "results_anchor")
              for f in glob.glob(os.path.join(ROOT, root, "**", "sam=*.json"), recursive=True)]   # run records
    lm_h = lm[H].astype(float) if H in lm else np.array([np.nan])
    check("...and ran only on vision (language runs configured with the probe, of every language record; "
          "language evaluation runs with a value)", "0 of 507; 0",
          f"{sum(bool(c.get('hessian_sharpness', True)) for c in lm_cfg)} of {len(lm_cfg)}; "
          f"{int(np.isfinite(np.asarray(lm_h, dtype=float)).sum())}")
    for name, df, ends, tracks, within in (("main study", vis, "-0.89, +0.54", "8 of 8", "1/7 of 40"),
                                           ("supplementary run", supp, "-0.79, +0.77", "7 of 8", "0/4 of 40")):
        rho, share = {}, []
        sign, pval = [], []
        for task, g in df.groupby(["model", "dataset"]):
            s_ = g[H].to_numpy(dtype=float)
            a_ = g[ACC].to_numpy(dtype=float)
            ok = np.isfinite(s_) & np.isfinite(a_)
            rho[task] = _st.spearmanr(s_[ok], a_[ok]).statistic
            r = _st.rankdata(s_[ok])
            by = collections.defaultdict(list)
            for o, x in zip(g["optimizer"].to_numpy()[ok], r):
                by[o].append(x)
            share.append(sum(len(v) * (np.mean(v) - r.mean()) ** 2 for v in by.values()) / ((r - r.mean()) ** 2).sum())
            for _, h in g.groupby("optimizer"):
                hs, ha = h[H].to_numpy(dtype=float), h[ACC].to_numpy(dtype=float)
                m = np.isfinite(hs) & np.isfinite(ha)
                w = _st.spearmanr(hs[m], ha[m])
                sign.append(w.statistic)
                pval.append(w.pvalue)
        rej, sign = _bh_rejected(pval), np.asarray(sign)    # Benjamini-Hochberg over the study's groups
        neg, pos, groups = int((rej & (sign < 0)).sum()), int((rej & (sign > 0)).sum()), len(pval)
        check(f"{name}: rank correlation with test accuracy, pooled across optimizers: lowest and highest of the 8 tasks",
              ends, f"{min(_finite(rho.values())[0]):+.2f}, {max(_finite(rho.values())[0]):+.2f}" + _finite(rho.values())[1]
              + _finite_col(df, ACC))
        check(f"{name}: tasks on which the eigenvalue mostly tracks the optimizer (over half of its rank variance)",
              tracks, f"{sum(x > 0.5 for x in share)} of {len(share)}")
        check(f"{name}: groups in which runs at sharper minima are significantly less / more accurate (Spearman, 5% level, Benjamini-Hochberg over the groups)",
              within, f"{neg}/{pos} of {groups}")
    for name, df, want in (("main study", vis, "24 of 24"), ("supplementary run", supp, "20 of 24")):
        g = df.assign(h=df[H].astype(float)).groupby(["model", "dataset", "optimizer", "sam"])["h"].mean().unstack()
        so = g[g.index.get_level_values("optimizer").isin(SECOND_ORDER)]
        check(f"{name}: groups of one second-order optimizer on one task with SAM's mean eigenvalue below ERM's",
              want, f"{int((so['sam'] < so['erm']).sum())} of {len(so)}")
    out = []
    for name, df, want in (("main study", vis, "-0.13 [-0.22, -0.04]"), ("supplementary run", supp, "-0.05 [-0.16, 0.05]")):
        G = _seed_gains(df)
        g = G[(G["sam"] == "sam") & G["optimizer"].isin(SECOND_ORDER)]["g"].to_numpy(dtype=float)
        pt, lo, hi = A.bootstrap_ci(g, statistic=np.mean, seed=0)
        check(f"{name}: SAM's mean accuracy gain over ERM in all 24 groups", f"{want} over 24 groups",
              f"{pt:+.2f} [{lo:.2f}, {hi:.2f}] over {int(np.isfinite(g).sum())} groups")   # bootstrap_ci drops a NaN
        out.append(float(g.mean()))
    check(f"...though not higher mean accuracy: SAM's mean gain over ERM with the second-order optimizers "
          f"({out[0]:+.2f} and {out[1]:+.2f} points) is not positive in either run", "True/True",
          f"{out[0] <= 0}/{out[1] <= 0}")



def sgd_rerun():
    """Section 5: "SGD's initial search space (the vision study's learning-rate range) contained no
    usable trial, so SGD alone was searched twice ... Three 355M SGD runs (two LookSAM, one MESA)
    collapsed; without them MESA ties SAM for first." Table 2, note b: "SGD was searched twice
    (Section 5); its second search and evaluation ran on an A100." The anchors (three H100 runs
    repeated on the A100: every epoch within 0.41%, a later epoch selected twice, 1.3-1.4% worse)
    have moved to study_limitations.md §2.21, which states them; their three checks went with them."""
    print("\n== The language SGD rerun (Section 5) ==")
    lm_root = os.path.join(ROOT, "results_llm_h100")

    def rows(*parts):
        p = os.path.join(lm_root, *parts, "index.jsonl")
        return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

    # Searched twice, and SGD alone: the superseded runs and the selection log name only SGD.
    old = rows("superseded", "opt_search")
    log = json.load(open(os.path.join(lm_root, "selection.json"), encoding="utf-8")).get("superseded", [])
    names = {r["optimizer"] for r in old + rows("superseded", "headline")} | {e["name"] for e in log}
    check("SGD alone was searched twice (superseded runs and selection log)", "sgd", ",".join(sorted(names)))
    # No usable trial in the first space: each of the six diverged (non-finite test perplexity),
    # collapsed (validation next-token accuracy near the 0.05 of a degenerate model) or peaked at its
    # first epoch (best_epoch 0, the one-epoch peak with which all 54 of its headline runs ranked SGD
    # last everywhere; study_limitations.md §2.21). Which of the three applies is listed too.
    def fate(r):
        if r.get("test_ppl_at_best_val") is None or not np.isfinite(r["test_ppl_at_best_val"]):
            return "diverged"
        return "collapsed" if r["best_val_acc"] < 0.1 else "first-epoch peak" if r["best_epoch"] == 0 else "usable"
    fates = collections.Counter(fate(r) for r in old)
    check("...its first space left no usable trial (each of the six diverged, collapsed or peaked at its first epoch)",
          "6 of 6: 4 diverged, 1 collapsed, 1 first-epoch peak",
          f"{len(old) - fates['usable']} of {len(old)}: "
          + ", ".join(f"{fates[k]} {k}" for k in ("diverged", "collapsed", "first-epoch peak", "usable") if fates[k]))
    # "SGD's initial search space (the vision study's learning-rate range)": the first search's six
    # learning rates are the six the search draws over the vision study's SGD space (Sobol, seed 0, as
    # every search draws its trials). Matching all six fixes both ends of the range: a narrower or
    # shifted range maps the same Sobol points to other values. (Its momenta match the vision space's
    # draws too; its weight decays are ten times the vision space's, a range the text does not state.)
    from optframework import search as S
    lr = next(q for q in S.OPT_SPACES["sgd"].dims if q.name == "lr")
    first = sorted(r["optimizer.lr"] for r in old)
    drawn = sorted(h["lr"] for h in S.OPT_SPACES["sgd"].sobol(len(old), seed=0))
    check(f"...that first space was the vision study's learning-rate range [{lr.lo:g}, {lr.hi:g}] "
          f"(the first search's learning rates are the vision SGD space's Sobol draws)", "6 of 6",
          f"{sum(_same_value(a, b) for a, b in zip(first, drawn))} of {len(first)}")
    # Note b: "its second search and evaluation ran on an A100". SGD's current search trials and all
    # its evaluation (headline) runs name an A100; every language run of the other optimizers, in
    # every study of the language root, the calibration runs and the larger-radius runs, an H100. (The
    # three AdamW anchors in results_anchor/, H100 settings repeated on the A100 for
    # study_limitations.md §2.21, are not runs of the study and are not counted.)
    # (SGD's learning-rate sweep, which the manuscript does not use, holds seven H100 points and the
    # five that the rerun added on the A100.)
    gpus, n_sgd, n_other = collections.defaultdict(set), collections.Counter(), 0
    lang = [p for p in glob.glob(os.path.join(lm_root, "*", "index.jsonl"))]
    lang += [os.path.join(ROOT, "results_calib", "index.jsonl"), os.path.join(ROOT, "results_rho_tuned", "index.jsonl")]
    for p in lang:
        study = os.path.basename(os.path.dirname(p))
        for r in _rows(p):
            if r["optimizer"] == "sgd":
                if study in ("opt_search", "headline"):
                    gpus["sgd"].add(r.get("gpu_name"))
                    n_sgd[study] += 1
            else:
                gpus["other"].add(r.get("gpu_name"))
                n_other += 1
    check("Table 2, note b: SGD's second search and evaluation ran on an A100 (its 6 search trials and 54 "
          "evaluation runs; for contrast, every other language run of the study -- results_llm_h100/, "
          "results_calib/, results_rho_tuned/; the three A100 anchors in results_anchor/ are not study runs -- "
          "ran on an H100)",
          "sgd: 6 search + 54 evaluation, NVIDIA A100 80GB PCIe; other: 372 runs, NVIDIA H100",
          f"sgd: {n_sgd['opt_search']} search + {n_sgd['headline']} evaluation, {'/'.join(sorted(gpus['sgd']))}; "
          f"other: {n_other} runs, {'/'.join(sorted(gpus['other']))}")

    # The collapses: SGD headline runs whose validation next-token accuracy fell to that of a
    # degenerate model (0.05; every other language headline run reaches 0.37 or more).
    collapsed = [r for r in rows("headline") if r["optimizer"] == "sgd" and r["best_val_acc"] < 0.1]
    check("Three 355M SGD runs (two LookSAM, one MESA) collapsed", "gpt2-medium: looksam,looksam,mesa",
          ", ".join(sorted({r["model"] for r in collapsed})) + ": "
          + ",".join(sorted(r["sam"] for r in collapsed))
          + _finite([r for r in rows("headline") if r["optimizer"] == "sgd"], key=lambda r: r.get("best_val_acc"))[1])
    M = "test_ppl_at_best_val"
    lm = A.load(os.path.join(lm_root, "headline", "index.jsonl"))
    kept = lm[~lm["run_id"].isin({r["run_id"] for r in collapsed})]
    ranks = _rankings(kept, M, True)["sam"]
    check("...without them MESA ties SAM for first", "mesa=sam", _at_extreme({k: v[0] for k, v in ranks.items()}))


def looksam_reuse():
    """Section 5: "LookSAM's search accuracy falls with its reuse strength alpha(k-1)/k ... (Spearman
    -0.92)". What the supplementary run's wider range selects is checked in ``supplementary_tuning``.

    The vision search on the reference task (ResNet/CIFAR-10, AdamW): 32 configurations, each
    scored by its mean validation accuracy over three seeds, against the reuse strength
    alpha * (k - 1) / k (the weight given to the stale direction, averaged over a k-step cycle;
    study_limitations.md §2.15).
    """
    print("\n== LookSAM's reuse of the sharpness direction (Section 5) ==")
    from scipy import stats as _st
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "results", "sam_search", "index.jsonl"),
                                        encoding="utf-8") if l.strip()]
    trial = collections.defaultdict(list)
    for r in rows:
        if r["sam"] == "looksam":
            trial[(r["sam.rho"], r["sam.alpha"], r["sam.k"])].append(r["best_val_acc"])
    reuse = [a * (k - 1) / k for _, a, k in trial]
    rs = _st.spearmanr(reuse, [np.mean(v) for v in trial.values()])
    check(f"LookSAM's search accuracy falls with its reuse strength over {len(trial)} configurations, Spearman -0.92 "
          f"({rs.statistic:+.4f})", "-0.92", f"{rs.statistic:.2f}")


def _same_value(a, b, rel=1e-9):
    """Is ``a`` the same searched value as ``b``, allowing a serialization round trip?

    A value read from a run record can differ from the declared search-space constant by an
    ulp (the language SOAP ``betas`` winner is stored as ``[0.9, 0.9500000000000001]``).
    Scalars compare with a relative tolerance, sequences element by element, everything else
    exactly.
    """
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same_value(x, y, rel) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b or a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b or abs(a - b) <= rel * max(abs(a), abs(b))
    return a == b


def _ordered_ends(spec):
    """The two ends of ``spec``'s declared range, or ``None`` if it has no ends.

    A continuous dimension has ``[lo, hi]``. A ``choice`` dimension has ends when its options
    admit a linear order: scalars (the smallest and the largest option, in whatever order they are
    declared), or pairs that move the same way in every component from one option to the next, like the
    vision SOAP ``betas`` ((0.9, 0.9), (0.95, 0.95), (0.99, 0.99)). The language SOAP ``betas``
    ((0.9, 0.95), (0.95, 0.95), (0.9, 0.99)) are in no such order, so their "first" option is
    not an end and landing on it says nothing about whether the range should have been widened.
    """
    if spec.kind != "choice":
        return [spec.lo, spec.hi]
    try:
        vals = [float(c) for c in spec.choices]
        return [spec.choices[vals.index(min(vals))], spec.choices[vals.index(max(vals))]]
    except (TypeError, ValueError):
        pass
    try:
        opts = [[float(x) for x in c] for c in spec.choices]
    except (TypeError, ValueError):
        return None
    if len({len(o) for o in opts}) != 1:
        return None
    steps = [[b - a for a, b in zip(o, q)] for o, q in zip(opts, opts[1:])]
    if all(min(st) >= 0 < max(st) for st in steps) or all(max(st) <= 0 > min(st) for st in steps):
        return [spec.choices[0], spec.choices[-1]]
    return None


def _near_end(spec, val, frac=0.01):
    """Does the continuous ``val`` lie within ``frac`` of its declared range from an end?

    Distance is measured on the scale the range is searched on (``log`` or ``lin``), the
    scale the Sobol trials are spread uniformly over, so 1% means the same thing for a
    learning rate in [1e-4, 3e-3] as for LookSAM's alpha in [0.1, 0.95].
    """
    import math
    if spec.kind == "log":
        pos = math.log(val / spec.lo) / math.log(spec.hi / spec.lo)
    else:
        pos = (val - spec.lo) / (spec.hi - spec.lo)
    return min(pos, 1.0 - pos) <= frac


def _inside(spec, val):
    """Is ``val`` in ``spec``'s declared range: one of its options, or within ``[lo, hi]`` (an end allowing a
    serialization round trip)? A value outside would count as at an end by ``_near_end``, its position
    falling below 0 or above 1."""
    if spec.kind == "choice":
        return any(_same_value(val, c) for c in spec.choices)
    v = float(val)
    return spec.lo <= v <= spec.hi or _same_value(v, spec.lo) or _same_value(v, spec.hi)


def _selected(folder, spaces):
    """The values a study's searches selected, as its evaluation runs hold them: for every optimizer and
    sharpness method in ``spaces`` (pairs of the index column, ``optimizer`` or ``sam``, and the search
    spaces by name) and every dimension its space searches, the one value that all of its evaluation
    runs (``folder/headline/index.jsonl``) carry. Returns ``{(column, name, dimension): (spec, value)}``;
    raises when a name has no evaluation run or its runs disagree."""
    rows = _rows(folder, "headline", "index.jsonl")
    out = {}
    for target, by_name in spaces:
        for name, space in by_name.items():
            runs = [r for r in rows if r[target] == name]
            for spec in space.dims:                  # a value the space pins was never searched
                held = {json.dumps(r.get(f"{target}.{spec.name}")) for r in runs}
                if len(held) != 1 or held == {"null"}:
                    raise RuntimeError(f"{folder}: {name} {spec.name}: no single selected value in the "
                                       f"evaluation runs ({sorted(held)[:3]})")
                out[(target, name, spec.name)] = (spec, json.loads(held.pop()))
    return out


def hyperparameter_boundaries():
    """Section 5: "Fifteen of the main study's 59 selected values sit at or almost at an end of their
    declared range, none of them AdamW's or SGD's; two are SOAP's and KL-SOAP's language learning
    rates." The supplementary run's "five of these vision ranges" are checked in
    ``supplementary_tuning``.

    Fifty-nine, not the sixty of the first language study: SGD's revised language space pins its
    momentum (Param.const), so that value is no longer searched; none of the fifteen was SGD's.

    Counting only values *exactly* equal to an end would leave the continuous dimensions out by
    construction: every continuous dimension is drawn with a scrambled Sobol sequence, whose
    points lie in the open interval almost surely, so the exact rule can only ever count
    ``choice`` parameters. The check therefore also counts a continuous value as *almost at* an
    end when it lies within 1% of its declared range, on the range's search scale (``_near_end``).
    Five do, all at a lower bound and none further than 0.8% of its range from it: the
    language SOAP and KL-SOAP learning rates (1.026e-4 against 1e-4), the language
    KL-Shampoo init_factor (0.010012 against 0.01), and the vision ASAM rho (0.010262)
    and MESA reinforce (0.010358), both against 0.01. The next-nearest continuous value
    sits 4.7% of its range from an end (the vision KL-Shampoo init_factor, 0.805 in
    [0.01, 1]), so any cut-off between 0.8% and 4.7% gives the same five. (At 5% the rule
    gives 17: it also takes in that value and the language ASAM rho, 0.0130 against 0.01;
    neither is "almost at" its end.) A ``choice`` value
    counts only when it *is* an end option: an option between the ends is not an end
    however close its value (MESA's ema_decay 0.999 is the third of four options).

    Two subtleties:

    1. The selected values are read from the evaluation runs' records (``_selected``: the one
       value every evaluation run of an optimizer or method carries), not from the derived
       ``tables/tuned_hyperparameters.csv``. Records and table both carry the LM SOAP ``betas``
       winner as ``[0.9, 0.9500000000000001]``, one unit in the last place from the declared
       choice ``[0.9, 0.95]``, so an exact ``==`` does not recognise it; values are compared
       numerically via ``_same_value``.

    2. Compared numerically, the language ``betas`` would count as sitting at an end, taking
       the exact tally to eleven and seven. It does not sit at an end, because it has none:
       its options are ``([0.9, 0.95], [0.95, 0.95], [0.9, 0.99])`` -- pairs in no order, so
       ``choices[0]`` is only "the one listed first". "At an end of its declared range"
       presupposes a range, and widening a range presupposes a direction to widen in;
       neither exists here, and ``_ordered_ends`` returns
       ``None`` for it, leaving it out of the numerator but in the denominator of fifty-nine,
       which is a count of values *searched*. The vision SOAP ``betas`` options,
       ``([0.9, 0.9], [0.95, 0.95], [0.99, 0.99])``, rise in both components, so they have ends
       (the first and the last pair); the vision selection is the middle pair, at neither. Every
       one of the ten choice hits is a 1-D numeric choice list in sorted order
       (``(1, 2, 5, 10, 20)``, ``(0, 1, 2)``, ``(2, 3, 5, 10)``, ...).

    The values the evaluation runs used are the values the searches drew: the one rule that changes
    a drawn value (SAF starts its penalty no earlier than its look-back) does not bind for the main
    study's SAF selection (start 5, look-back 3; SAF is not in the language study), which the check
    confirms from the records. The supplementary run's tally (``supplementary_tuning``) counts the
    values as drawn too.

    The declared ranges are the package's search spaces (``search.py``). Each selected value must lie
    in its range: one outside would sit "at an end" by ``_near_end``, its position past 0 or 1. That
    the spaces are the ones the study searched is checked in ``printed_commands``, whose dry runs draw
    every search trial from them and find each one recorded (a moved end moves the Sobol draws), and
    for SGD's first language search in ``sgd_rerun``.
    """
    print("\n== Hyperparameter-range boundaries (Section 5) ==")
    from optframework import search as S
    total, inside, at_end = 0, 0, []
    for folder, dom, spaces in (("results", "vis", (("optimizer", S.OPT_SPACES), ("sam", S.SAM_SPACES))),
                                ("results_llm_h100", "lm", (("optimizer", S.LM_OPT_SPACES), ("sam", S.LM_SAM_SPACES)))):
        for (target, name, hp), (spec, val) in _selected(folder, spaces).items():
            total += 1
            inside += _inside(spec, val)
            ends = _ordered_ends(spec)
            if ends is None:          # no order, so no end -- see the docstring
                continue
            hit = any(_same_value(val, e) for e in ends) if spec.kind == "choice" else _near_end(spec, float(val))
            if hit:
                at_end.append((dom, name, hp))
    for f in glob.glob(os.path.join(ROOT, "results", "headline", "*.json")):
        r = json.load(open(f, encoding="utf-8"))
        if r["config"]["sam"] == "saf" and r["metadata"]["effective_sam_hparams"] != r["config"]["sam_hparams"]:
            raise RuntimeError(f"{os.path.basename(f)}: SAF ran other values than the search drew")
    check("fifty-nine selected values were searched (each inside its declared range)", "59, all inside",
          f"{total}, " + ("all inside" if inside == total else f"{total - inside} outside"))
    check("...fifteen of them sit at or almost at an end of their declared range", 15, len(at_end))
    check("...none of them AdamW's or SGD's", "none",
          ",".join(sorted({k[1] for k in at_end} & set(FIRST_ORDER))) or "none")
    check("...two are SOAP's and KL-SOAP's language learning rates (the only learning rates among the fifteen)",
          "lm:kl-soap,lm:soap", ",".join(sorted(f"{k[0]}:{k[1]}" for k in at_end if k[2] == "lr")))


def second_order_wall_clock():
    """Section 5: "On language, SOAP and KL-SOAP update their preconditioners at every step, their
    search's choice, which gives the upper end of the 774M second-order runs' times, 2.4--15 times
    AdamW's (matched on sharpness method and activation checkpointing)". Activation checkpointing is a
    memory saving switched on partway through the 774M runs that lengthens a run and leaves its
    gradients unchanged.

    Like for like (study_limitations.md §6.8). No record stores whether a run used activation
    checkpointing; §6.8 reads it from the runs' time and memory: without it were AdamW's seeds 0-2
    and SOAP's ERM and SAM runs and its ASAM seeds 0-1, with it every other 774M run (AdamW's seeds
    3-4, SOAP's other runs, every KL-SOAP, KL-Shampoo and SGD run). That assignment is encoded in
    ``checkpointed`` below, and three checks confirm it from the records' peak memory: in each cell
    whose seeds it splits, the runs it puts before the switch peak higher than those after it; a SAM
    run peaks about 3 GB above its ERM run without checkpointing and at exactly its memory with it;
    and every method's peak above its optimizer's ERM-level run is the same for every optimizer in the
    same setting (with the count of cells: the ERM-level baselines and the cells measured against
    them). Each second-order optimizer and method is then set against the median of AdamW's runs with
    the same method and setting, wherever AdamW has such runs (LookSAM, with no AdamW run under
    checkpointing, has none): sixteen ratios. A run without a finite peak memory or training time is
    reported.
    """
    print("\n== Second-order wall-clock premium at GPT-2 Large (Section 5) ==")
    import statistics
    lm = _rows("results_llm_h100", "headline", "index.jsonl")
    big = [r for r in lm if r["model"] == "gpt2-large"]
    # A run without a finite peak memory or training time is reported: statistics.median, min and max
    # would place a NaN anywhere.
    no_mem = len(big) - len(_finite(big, key=lambda r: r.get("gpu_peak_mem_allocated_gb"))[0])
    no_time = len(big) - len(_finite(big, key=lambda r: r.get("total_train_seconds"))[0])

    def checkpointed(r):                                 # study_limitations.md §6.8; no record stores it
        if r["optimizer"] == "adamw":
            return r["seed"] >= 3
        if r["optimizer"] == "soap":
            return not (r["sam"] in ("erm", "sam") or (r["sam"] == "asam" and r["seed"] <= 1))
        return True
    peak = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in big:
        peak[(r["optimizer"], r["sam"])][checkpointed(r)].append(r["gpu_peak_mem_allocated_gb"])
    groups = [v for d in peak.values() for v in d.values() if v]
    uniform = sum(max(v) - min(v) < 0.1 for v in groups)
    split = [k for k, v in peak.items() if v.get(True) and v.get(False)]
    apart = sum(min(peak[k][False]) - max(peak[k][True]) >= 1 for k in split)
    check("the checkpointing assignment (§6.8) agrees with the runs' memory: the runs of a 774M cell in one setting "
          "peak within 0.1 GB of one another, and in every cell whose seeds it splits (AdamW with ERM, SAM, ASAM, "
          "Momentum-SAM and MESA; SOAP with ASAM) the runs it puts before the switch peak at least 1 GB above "
          "those after it", "36 of 36 uniform; 6 of 6 apart", f"{uniform} of {len(groups)} uniform; {apart} of {len(split)} apart"
          + (f" ({no_mem} of {len(big)} runs without a finite peak memory)" if no_mem else ""))
    sig = []
    for o in sorted({k[0] for k in peak}):
        for ck in (False, True):
            if peak[(o, "erm")][ck] and peak[(o, "sam")][ck]:
                d = statistics.median(peak[(o, "sam")][ck]) - statistics.median(peak[(o, "erm")][ck])
                sig.append(f"{o} {'with' if ck else 'without'} {d:+.1f}".replace("-0.0", "+0.0"))
    check("...and a SAM run peaks about 3 GB above its ERM run without checkpointing, at its memory with it "
          "(SAM's peak minus ERM's, seed medians, GB)",
          "adamw without +3.1; adamw with +0.0; kl-shampoo with +0.0; kl-soap with +0.0; sgd with +0.0; "
          "soap without +3.1", "; ".join(sig))
    # Whole cells: a method holds the same memory above its optimizer's ERM-level run in a setting,
    # whatever the optimizer (the model is the same), so a cell put in the wrong setting stands out. The
    # ERM-level run is the optimizer's ERM cell in that setting; with checkpointing, where SAM and ASAM
    # peak at ERM's memory (above), its SAM or ASAM cell when it has no ERM cell (SOAP). The ERM-level
    # cells are the baselines and are not measured against themselves; every other cell in each of
    # its settings must be measured: one put where its optimizer has no ERM-level run (a KL-SOAP,
    # KL-Shampoo or SGD cell moved to "without") is counted as not measured.
    def level(o, ck):
        for s in ("erm",) + (("sam", "asam") if ck else ()):
            v = peak.get((o, s), {}).get(ck)
            if v:
                return s, statistics.median(v)
    excess = collections.defaultdict(list)
    unmeasured, baselines = [], 0
    for (o, s), d in sorted(peak.items()):
        for ck, v in d.items():
            if not v:
                continue
            lv = level(o, ck)
            if lv is None:
                unmeasured.append(f"{o}/{s} {'with' if ck else 'without'}")
            elif lv[0] == s:
                baselines += 1
            else:
                excess[(ck, s)].append(statistics.median(v) - lv[1])
    spread = max(max(x) - min(x) for x in excess.values())
    check("...and every method's peak above its optimizer's ERM-level run is the same for every optimizer in the same "
          "setting (GB, median over optimizers; the largest spread between optimizers; the cells of a setting: "
          "ERM-level baselines, cells measured against their optimizer's baseline there)",
          "with: asam +0.0, looksam +3.1, mesa +3.2, msam +3.2, sam +0.0; without: asam +3.1, looksam +9.3, "
          "mesa +8.2, msam +6.3, sam +3.1; spread under 0.2; 36 cells: 7 baselines, 29 measured",
          "; ".join(("with: " if ck else "without: ") + ", ".join(f"{s} {statistics.median(x):+.1f}".replace("-0.0", "+0.0")
                                                                 for (c, s), x in sorted(excess.items()) if c == ck)
                    for ck in (True, False))
          + f"; spread {'under 0.2' if spread < 0.2 else f'{spread:.1f}'}; {len(groups)} cells: {baselines} baselines, "
          f"{sum(map(len, excess.values()))} measured" + (f", {len(unmeasured)} not ({', '.join(unmeasured)})" if unmeasured else ""))
    secs = collections.defaultdict(list)
    for r in big:
        secs[(r["optimizer"], r["sam"], checkpointed(r))].append(r["total_train_seconds"])
    ratios = [(statistics.median(v) / statistics.median(secs[("adamw", sam, ck)]), o, sam, ck)
              for (o, sam, ck), v in secs.items() if o in SECOND_ORDER and ("adamw", sam, ck) in secs]
    check("the 774M second-order runs take 2.4-15 times AdamW's (matched on sharpness method and activation "
          f"checkpointing; {len(ratios)} like-for-like ratios)", "2.4-15; 16",
          f"{min(ratios)[0]:.1f}-{max(ratios)[0]:.0f}; {len(ratios)}"
          + (f" ({no_time} of {len(big)} runs without a finite training time)" if no_time else ""))
    fin = [t for t in ratios if np.isfinite(t[0])]
    hi = max((t[0] for t in fin), default=float("nan"))
    tops = sorted(t for t in fin if round(t[0], 9) == round(hi, 9))   # a tie for the upper end lists every one
    at = "; ".join(f"{o}/{k}, {'with' if ck else 'without'} checkpointing" for _, o, k, ck in tops)
    check(f"...the upper end ({hi:.1f}, {at}) is SOAP's or KL-SOAP's", True,
          bool(tops) and all(o in ("soap", "kl-soap") for _, o, _, _ in tops) if len(fin) == len(ratios)
          else f"{len(ratios) - len(fin)} ratios not finite", fmt="{}")
    freq = collections.defaultdict(set)
    for r in lm:
        if r["optimizer"] in SECOND_ORDER:
            freq[r["optimizer"]].add(r["optimizer.precondition_frequency"])
    check("on language SOAP and KL-SOAP update their preconditioners at every step (every language evaluation run; "
          "KL-Shampoo for contrast)",
          "kl-shampoo:5 kl-soap:1 soap:1", " ".join(f"{k}:{'/'.join(str(v) for v in sorted(freq[k]))}" for k in sorted(freq)))
    sel = json.load(open(os.path.join(ROOT, "results_llm_h100", "selection.json"), encoding="utf-8"))["opt_tuned"]
    check("...the setting their search selected", "1/1",
          f"{sel['soap']['precondition_frequency']}/{sel['kl-soap']['precondition_frequency']}")


def kl_routing():
    """Table 2, row "Weights preconditioned" and notes d and e; Sections 2.1-2.2. The main study's
    records keep no parameter groups, so the shares are computed on the package's models and
    optimizers as they are now (``build_model``; the KL builders, ``OPTIMIZERS["kl-soap"]`` and
    ``["kl-shampoo"]``, at the default routing the main study's KL runs leave in place; SOAP with the
    study's settings, which the records' effective hyperparameters show); the first check ties those
    models and that routing to the records, each vision task's model having the parameter count its
    runs report. Every routing claim, the supplementary run's and the language column's included, goes
    through the builders themselves, with stand-ins for the fetched KL optimizer, the AdamW fallback and
    the hybrid wrapper that record the tensors they are given (so ``_kl.py`` is not needed); the
    supplementary run's shares, read from its records, are checked in ``supplementary_protocol``.
    Needs PyTorch."""
    print("\n== KL routing and SOAP preconditioning shares (Table 2, row 'Weights preconditioned', notes d and e; Sections 2.1-2.2) ==")
    _need("torch")
    import torch
    import optframework.optimizers as O
    from optframework.models import build_model
    from optframework.optimizers import OPTIMIZERS
    given = {}

    class Recorder:                                      # stands in for the fetched KL optimizer
        def __init__(self, params, **kwargs):
            given["kl"] = list(params)

    def routed(params, opt, **kw):
        """The tensors the KL builder OPTIMIZERS[opt] hands the KL optimizer (a matrix view counted as the
        tensor it views, which the builder pairs with it for the hybrid wrapper) and the AdamW fallback.
        Every tensor given must go to exactly one of them."""
        params = list(params)
        saved = O._import_kl, O._build_adamw, O.HybridOptimizer
        O._import_kl = lambda: Recorder
        O._build_adamw = lambda params, **kwargs: given.__setitem__("rest", list(params))
        O.HybridOptimizer = lambda subs, views=(): given.__setitem__("views", list(views))
        given.clear()
        try:
            OPTIMIZERS[opt](params, lr=1e-3, **kw)
        finally:
            O._import_kl, O._build_adamw, O.HybridOptimizer = saved
        base = {id(q): p for p, q in given.get("views", [])}
        kl, rest = [base.get(id(q), q) for q in given.get("kl", [])], given.get("rest", [])
        if sorted(map(id, kl + rest)) != sorted(map(id, params)):
            raise RuntimeError(f"{opt}'s builder does not route each tensor given to exactly one optimizer")
        return kl, rest

    def to_kl(tensors):
        """For each tensor, whether the KL builders at their default routing hand it to the KL optimizer
        (both builders must agree)."""
        tensors = list(tensors)
        answers = {}
        for opt in KL_OPTS:
            ids = {id(q) for q in routed(tensors, opt)[0]}
            answers[opt] = tuple(id(t) in ids for t in tensors)
        if len(set(answers.values())) != 1:
            raise RuntimeError("the two KL builders route the same tensors differently")
        return list(answers[KL_OPTS[0]])
    # SOAP's settings as its vision evaluation runs hold them (main study and supplementary run): one
    # value each for the preconditioner size limit, 1-D preconditioning and merging of dimensions.
    soap_settings = {(r.get("optimizer.max_precond_dim"), r.get("optimizer.precondition_1d"), r.get("optimizer.merge_dims"))
                     for root in ("results", "results_supplementary")
                     for r in _rows(root, "headline", "index.jsonl") if r["optimizer"] == "soap"}
    if len(soap_settings) != 1 or None in next(iter(soap_settings)):
        raise RuntimeError(f"SOAP's vision evaluation runs hold no single max_precond_dim, precondition_1d and "
                           f"merge_dims: {sorted(soap_settings, key=repr)[:3]}")
    max_precond_dim, precondition_1d, merge_dims = soap_settings.pop()
    got, soap, built = {}, [], {}
    for name in ("mlp", "cnn", "resnet", "vit"):
        sh = []
        for ds, ch, sz in (("cifar10", 3, 32), ("fashionmnist", 1, 28)):
            m = build_model(name, in_channels=ch, num_classes=10, image_size=sz)
            ps = list(m.parameters())
            tot = built[(name, ds)] = sum(p.numel() for p in ps)
            sh.append(100 * sum(p.numel() for p, k in zip(ps, to_kl(ps)) if k) / tot)
            # "whereas SOAP preconditions 94-99% of every vision model's weights": SOAP's own
            # bookkeeping after one step with the study's settings (read above from the records:
            # max_precond_dim 10,000, no 1-D preconditioning, dimensions not merged) -- a tensor counts
            # when SOAP keeps a preconditioner matrix for at least one of its sides.
            opt = OPTIMIZERS["soap"](ps, lr=1e-3, max_precond_dim=max_precond_dim,
                                     precondition_1d=precondition_1d, merge_dims=merge_dims)
            for p in ps:
                p.grad = torch.ones_like(p)
            opt.step()
            soap.append(100 * sum(p.numel() for p in ps
                                  if any(not isinstance(g, list) for g in opt.state[p].get("GG", []))) / tot)
        got[name] = (min(sh), max(sh))
    held = collections.defaultdict(set)
    for root in ("results", "results_supplementary"):
        for r in _rows(root, "headline", "index.jsonl"):
            held[(r["model"], r["dataset"])].add(r["num_parameters"])
    # The builders' default kernel_view, read from their signatures; a run that does not set it, or sets
    # it to that default, is routed as computed here.
    import inspect
    kdefault = "/".join(sorted({str(inspect.signature(OPTIMIZERS[o]).parameters["kernel_view"].default) for o in KL_OPTS}))
    kview_main = collections.Counter()
    for f in glob.glob(os.path.join(ROOT, "results", "headline", "*.json")):
        c = json.load(open(f, encoding="utf-8"))["config"]
        if c["optimizer"] in KL_OPTS:
            kview_main[(c.get("optimizer_hparams") or {}).get("kernel_view", kdefault)] += 1
    check("the shares are computed on the study's models and routing: build_model gives each vision task the parameter "
          "count its evaluation runs report (main study and supplementary run); the main study's KL evaluation runs "
          "leave kernel_view at the builders' default (their signatures), 'none', the routing computed here",
          "8 of 8 tasks; 560 of 560 runs; default none",
          f"{sum(held.get(k) == {v} for k, v in built.items())} of {len(built)} tasks; "
          f"{kview_main[kdefault]} of {sum(kview_main.values())} runs; default {kdefault}")
    up = lambda x: round(x + 1e-9)                       # halves round up, as in rank_table
    check("KL-routed share on mlp is 98-99%", "98-99", f"{up(got['mlp'][0]):.0f}-{up(got['mlp'][1]):.0f}")
    check("KL-routed share on vit is 42-93%", "42-93", f"{up(got['vit'][0]):.0f}-{up(got['vit'][1]):.0f}")
    lo = min(got["cnn"][0], got["resnet"][0])
    hi = max(got["cnn"][1], got["resnet"][1])
    check("KL-routed share on cnn and resnet is only 1.6-6.2%", "1.6-6.2",
          f"{round(lo + 1e-9, 1):.1f}-{round(hi + 1e-9, 1):.1f}")
    # Section 2.1: the KL optimizers get "no tensor with a side over 10,000, where SOAP leaves only that side
    # unpreconditioned": SOAP's size cap, as its runs hold it (read above), is that 10,000, and a tensor
    # with one side over it keeps a preconditioner for its other side alone (SOAP's own bookkeeping).
    t = torch.nn.Parameter(torch.zeros(max_precond_dim + 1, 2))
    opt = OPTIMIZERS["soap"]([t], lr=1e-3, max_precond_dim=max_precond_dim,
                             precondition_1d=precondition_1d, merge_dims=merge_dims)
    t.grad = torch.ones_like(t)
    opt.step()
    sides = ["kept" if not isinstance(g, list) else "none" for g in opt.state[t].get("GG", [])]
    check("SOAP preconditions 94-99% of every vision model's weights (Table 2's supplementary column, 'SOAP: as in "
          "the main study': SOAP's evaluation runs hold one setting in both runs, read above, on the models of the "
          "first check); SOAP's size cap is the KL optimizers' 10,000, where it leaves only the side over it "
          "unpreconditioned (a tensor of sides cap+1 and 2: preconditioner per side)",
          "94-99; cap 10000; none/kept", f"{up(min(soap)):.0f}-{up(max(soap)):.0f}; cap {max_precond_dim}; {'/'.join(sides)}")
    # Section 2.1: "In the supplementary run the KL optimizers take convolution kernels as matrices, leaving
    # AdamW only vectors": every supplementary KL run's configuration sets kernel_view "matrix"; the KL
    # builders themselves (OPTIMIZERS["kl-soap"] and ["kl-shampoo"]), given each task's model and the
    # kernel_view its runs set, leave to the AdamW fallback only tensors with one axis (size-one axes
    # dropped) and hand the KL optimizer the share its runs' parameter groups record. The builders run
    # with the fetched KL optimizer, the AdamW fallback and the hybrid wrapper replaced by stand-ins that
    # record the tensors they are given, so the routing is the package's own and _kl.py is not needed.
    rec, kview = collections.defaultdict(set), collections.defaultdict(set)
    for f in glob.glob(os.path.join(SUPP, "headline", "*.json")):
        d = json.load(open(f, encoding="utf-8"))
        if d["config"]["optimizer"] in KL_OPTS:
            task = (d["config"]["model"], d["config"]["dataset"], d["config"]["optimizer"])
            kview[task].add((d["config"].get("optimizer_hparams") or {}).get("kernel_view", "none"))
            g, eff = d["metadata"]["optimizer_param_group_sizes"], d["metadata"]["effective_optimizer_param_groups"]
            rec[task] |= {g[i]["parameters"] for i, e in enumerate(eff) if "precondition_frequency" in e}
    as_matrix = vectors = shares = 0
    for name, ds, opt in sorted(kview):
        ch, sz = (3, 32) if ds == "cifar10" else (1, 28)
        m = build_model(name, in_channels=ch, num_classes=10, image_size=sz)
        views = kview[(name, ds, opt)]
        as_matrix += views == {"matrix"}
        if len(views) == 1:                              # runs that disagree count as failing both
            kl, rest = routed(list(m.parameters()), opt, kernel_view=next(iter(views)))
            vectors += bool(rest) and all(p.squeeze().dim() <= 1 for p in rest)
            shares += rec[(name, ds, opt)] == {sum(p.numel() for p in kl)}
    check("in the supplementary run the KL optimizers take convolution kernels as matrices, leaving AdamW only "
          "vectors (task and KL optimizer pairs whose runs set kernel_view 'matrix'; pairs whose builder, given "
          "that setting, leaves AdamW only vectors; pairs whose KL share is the one their runs' parameter groups "
          "record)", "16 of 16; 16 of 16; 16 of 16",
          f"{as_matrix} of {len(kview)}; {vectors} of {len(kview)}; {shares} of {len(kview)}")
    # Note d: "The reference task's share is 1.6%" (resnet, three-channel CIFAR-10 input), and "first-layer
    # kernels are routed differently for one- and three-channel inputs".
    ps = list(build_model("resnet", in_channels=3, num_classes=10, image_size=32).parameters())
    check("the reference task's (ResNet/CIFAR-10) KL-routed share is 1.6%", "1.6",
          f"{round(100 * sum(p.numel() for p, k in zip(ps, to_kl(ps)) if k) / sum(p.numel() for p in ps) + 1e-9, 1):.1f}")
    first = {}
    for ds, ch, sz in (("fashionmnist", 1, 28), ("cifar10", 3, 32)):
        ps = list(build_model("cnn", in_channels=ch, num_classes=10, image_size=sz).parameters())
        first[ds] = to_kl(ps)[next(i for i, p in enumerate(ps) if p.dim() == 4)]
    check("...a first-layer kernel goes to the KL optimizer with one input channel but not with three",
          "True/False", f"{first['fashionmnist']}/{first['cifar10']}")
    # "GPT-2's token-embedding table, whose roughly 50,000 rows exceed the size cap (8% of the
    # weights at 774M, just under a third at 124M)": GPT-2's 50,257-token vocabulary times each
    # size's width (gpt.LM_MODELS), over the parameter count the records report.
    from optframework.gpt import LM_MODELS
    n_par = {}
    for l in open(os.path.join(ROOT, "results_llm_h100", "headline", "index.jsonl"), encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            n_par[r["model"]] = r["num_parameters"]
    emb = {m: 100 * 50257 * LM_MODELS[m]["n_embd"] / n_par[m] for m in ("gpt2", "gpt2-large")}
    # Note e's "limit of 10,000 per tensor side" (Section 2.1: "no tensor with a side over 10,000"):
    # a tensor with a side of 10,000 is routed to the KL optimizer, one with a side of 10,001 is not.
    cap = "/".join(str(k) for k in to_kl(torch.empty((side, 2), device="meta") for side in (10000, 10001)))
    # "just under a third": at least 30% and below a third.
    third = "just under a third" if 30 <= emb["gpt2"] < 100 / 3 else f"{emb['gpt2']:.1f}%"
    check("the token-embedding table (50,257 rows > the 10,000 cap) is 8% of the weights at 774M, "
          "just under a third at 124M (the cap: a side of 10,000 routed, one of 10,001 not)",
          "8; just under a third; True/False", f"{up(emb['gpt2-large']):.0f}; {third}; {cap}")
    # Table 2, language column: "KL optimizers: all but the bias and normalization vectors and the
    # token-embedding table". GPT-2's parameter tensors (Hugging Face layout, lm_head tied to wte), as
    # shapes from gpt.LM_MODELS; their sum must equal the parameter count the records report, and the
    # KL builders must route every weight matrix and the position embedding to the KL optimizer, and
    # neither the token embedding nor any bias or normalization vector (counted per kind of tensor).
    kinds = ("w", "wpe", "wte", "ln", "b")
    out = []
    for name in ("gpt2", "gpt2-medium", "gpt2-large"):
        d, n_layer = LM_MODELS[name]["n_embd"], LM_MODELS[name]["n_layer"]
        shapes = [("wte", (50257, d)), ("wpe", (1024, d))]
        for _ in range(n_layer):
            shapes += [("ln", (d,)), ("ln", (d,)), ("w", (d, 3 * d)), ("b", (3 * d,)), ("w", (d, d)), ("b", (d,)),
                       ("ln", (d,)), ("ln", (d,)), ("w", (d, 4 * d)), ("b", (4 * d,)), ("w", (4 * d, d)), ("b", (d,))]
        shapes += [("ln", (d,)), ("ln", (d,))]
        total = sum(int(np.prod(sh)) for _, sh in shapes)
        taken = collections.Counter(kind for (kind, _), k in zip(shapes, to_kl(torch.empty(sh, device="meta") for _, sh in shapes)) if k)
        count = collections.Counter(kind for kind, _ in shapes)
        part = lambda k: "all" if taken[k] == count[k] else "none" if not taken[k] else f"{taken[k]} of {count[k]}"
        out.append(f"{total == n_par[name]}:" + ",".join(f"{k} {part(k)}" for k in kinds))
    check("GPT-2: the KL optimizers take every tensor but the bias and normalization vectors and the "
          "token-embedding table (per size, shapes summing to the records' parameter count, then the tensors routed "
          "to them of each kind: weight matrices, position embedding, token embedding, normalization vectors, biases)",
          "/".join(["True:w all,wpe all,wte none,ln none,b none"] * 3), "/".join(out))
    # Table 2: in the supplementary run "SOAP's betas" are "fixed at their defaults" -- the run's value
    # (supplementary_protocol) is SOAP's own default, as (0.9, 0.999) is AdamW's.
    import inspect
    from optframework._soap import SOAP
    check("SOAP's default betas, and AdamW's", "(0.95, 0.95)/(0.9, 0.999)",
          f"{inspect.signature(SOAP.__init__).parameters['betas'].default}/"
          f"{torch.optim.AdamW([torch.zeros(1)]).defaults['betas']}")


def augmentation():
    """Section 2.2: "Weights are fitted on a training split (images randomly cropped and, for CIFAR,
    flipped); test results are reported from the epoch with the highest validation accuracy": the data
    loaders the trainer builds (``data.build_dataloaders``) with the settings of every vision evaluation
    run (augmentation on and a validation fraction of 0.1, as their index rows hold them) crop both
    datasets' training images at random and flip CIFAR-10's alone, and give the validation images (a
    slice of the official training split) and the test images (the official test split) neither. Each
    loader's transforms are listed in full but for the two that turn an image into a normalized tensor,
    so a transform of any other kind, random or not, shows. The torchvision dataset classes are
    replaced by a stand-in that records the split and the transforms each loader's dataset receives,
    so nothing is downloaded or read. Needs PyTorch (torchvision)."""
    print("\n== Training-image augmentation (Section 2.2) ==")
    _need("torch", "torchvision")
    import torchvision.datasets as tvd
    from optframework import data as D
    settings = {(r["augment"], r["val_fraction"]) for root in ("results", "results_supplementary")
                for r in _rows(root, "headline", "index.jsonl") if r["dataset"] != "wikitext103"}
    if len(settings) != 1:
        raise RuntimeError(f"the vision evaluation runs hold no single augmentation and validation fraction: {settings}")
    augment, val_fraction = settings.pop()

    class Recorded:                                      # stands in for a torchvision dataset
        def __init__(self, root, train, transform, download):
            self.official = "train" if train else "test"
            self.transform = transform

        def __len__(self):
            return 1000

    def describe(loader):
        ds = loader.dataset.base                         # IndexedDataset around the dataset or a Subset of it
        ds = getattr(ds, "dataset", ds)
        ops = "+".join(type(o).__name__ for o in ds.transform.transforms
                       if type(o).__name__ not in ("ToTensor", "Normalize")) or "none"
        return f"{ops} ({ds.official} split)"
    saved = {n: getattr(tvd, n) for n in ("CIFAR10", "FashionMNIST")}
    got = []
    try:
        for n in saved:
            setattr(tvd, n, Recorded)
        for ds in ("cifar10", "fashionmnist"):
            tr, va, te, _ = D.build_dataloaders(ds, augment=augment, download=False, val_fraction=val_fraction)
            got.append(f"{ds}: training {describe(tr)}, validation {describe(va)}, test {describe(te)}")
    finally:
        for n, cls in saved.items():
            setattr(tvd, n, cls)
    check("images randomly cropped and, for CIFAR, flipped; validation and test images neither (the transforms of "
          "each split's loader, with every vision evaluation run's settings: "
          f"augmentation {'on' if augment else 'off'}, validation fraction {val_fraction:g})",
          "cifar10: training RandomCrop+RandomHorizontalFlip (train split), validation none (train split), "
          "test none (test split); fashionmnist: training RandomCrop (train split), validation none (train split), "
          "test none (test split)", "; ".join(got))


def test_suite():
    """Section 2.2: "more than 590 tests cover the registries, ..." -- the test suite as pytest collects
    it (``pytest --collect-only``, the repository's pytest options set aside). The tests need pytest
    and the packages of requirements.txt (PyTorch and matplotlib among them). A test module that
    cannot be imported drops out of the count, and a conftest.py that cannot be imported stops the
    collection, so when every collection error is a missing package that requirements.txt or
    requirements-llm.txt lists (and that is not installed) the group is skipped, naming it; any other
    collection error, a missing module of this repository or a misspelt import among them, fails the
    claim."""
    print("\n== The test suite (Section 2.2) ==")
    _need("pytest")
    import re
    import subprocess
    res = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                          "-o", "addopts="], cwd=ROOT, capture_output=True, text=True)
    out = res.stdout + res.stderr
    errors = re.findall(r"^ERROR (\S+)", out, re.M)
    listed = _listed_packages()                          # the packages the tests may lack
    missing, other = set(), []
    parts = re.split(r"^_+ ERROR collecting (\S+) _+$", out, flags=re.M)
    # A conftest.py that cannot be imported (conftest.py imports PyTorch) stops the collection before
    # any test module, with pytest's "ImportError while loading conftest" and exit status 4.
    conftest = re.split(r"^ImportError while loading conftest '([^']+)'.*$", out, flags=re.M)
    for name, body in list(zip(parts[1::2], parts[2::2])) + list(zip(conftest[1::2], conftest[2::2])):
        # the module the import failed on, from the exception line pytest prints ("E   ..."), not
        # from source lines the traceback quotes; an import refused by a None in sys.modules too
        tops = {m.split(".")[0] for m in
                re.findall(r"^E\s+(?:ModuleNotFoundError|ImportError): No module named '([^']+)'", body, re.M)
                + re.findall(r"^E\s+(?:ModuleNotFoundError|ImportError): import of (\S+) halted; None in sys\.modules",
                             body, re.M)}
        if tops and all(t.lower() in listed and _absent(t) for t in tops):
            missing |= tops
        else:
            other.append(name)
    if (errors or len(conftest) > 1) and missing and not other:
        raise _Skip("the tests need " + ", ".join(sorted(missing)))
    total = re.search(r"(\d+) tests? collected", out)
    n = int(total.group(1)) if total else sum(bool(re.match(r"\S+\.py::\S", l)) for l in res.stdout.splitlines())
    clean = res.returncode == 0 and not errors
    check(f"more than 590 tests (pytest collects {n})", "more than 590, collected without errors",
          ("more than 590" if n > 590 else str(n)) + (", collected without errors" if clean else
          f", collection failed (exit {res.returncode}; errors in {', '.join(errors) or 'none listed'})"))


# --------------------------------------------------------------------------------------------
# The groups below came with the 4,000-word text. Their computations are ported from the scripts
# that checked that text when it was written, which this file does not import.

def software_and_setup():
    """Sections 1-3: the size of the package, the grid, the learning-rate schedule and the language
    data. "about 8,500 lines of Python" counts ``optframework/*.py`` without the fetched KL file
    (``_kl.py``, absent from a fresh checkout; the "9,000 with the fetched KL optimizers" is
    not checked here). "four-epoch runs end at 15% of the peak": the learning rate of a language run's
    fourth epoch over that of its first (no warmup, so the first is the peak). SAF's store: one
    float32 output per vocabulary entry for every training token, per stored epoch. Section 5: the
    language study "fine-tunes models at least four orders of magnitude larger" -- the smallest GPT-2
    against the largest vision model, by the records' parameter counts."""
    print("\n== The package, the grid, the schedule and the language data (Sections 1-3) ==")
    n = sum(len(open(f, encoding="utf-8").read().splitlines())
            for f in glob.glob(os.path.join(ROOT, "optframework", "*.py")) if os.path.basename(f) != "_kl.py")
    check("about 8,500 lines of Python (optframework/*.py without the fetched _kl.py, nearest 500, halves up)",
          8500, (n + 250) // 500 * 500, fmt="{:.0f}")
    vis = _frame("results", "headline", "index.jsonl")
    lm = _frame("results_llm_h100", "headline", "index.jsonl")
    check("a 7x5 grid of sharpness-axis settings x optimizers (6x5 for language, SAF excepted)",
          "7x5; 6x5 without saf",
          f"{vis['sam'].nunique()}x{vis['optimizer'].nunique()}; {lm['sam'].nunique()}x{lm['optimizer'].nunique()} "
          + ("without saf" if "saf" not in set(lm["sam"]) else "with saf"))
    check("the main study: four tiny models on CIFAR-10 and Fashion-MNIST, three GPT-2 sizes on WikiText-103",
          "cnn,mlp,resnet,vit; cifar10,fashionmnist; 3 on wikitext103",
          f"{','.join(sorted(set(vis['model'])))}; {','.join(sorted(set(vis['dataset'])))}; "
          f"{lm['model'].nunique()} on {','.join(sorted(set(lm['dataset'])))}")
    n_par = lm.groupby("model")["num_parameters"].first()
    check("GPT-2 in its 124M, 355M and 774M sizes (the records' parameter counts, in millions)", "124/355/774",
          "/".join(f"{n_par[m] / 1e6:.0f}" for m in ("gpt2", "gpt2-medium", "gpt2-large")))
    check("the language study fine-tunes models at least four orders of magnitude larger (the smallest GPT-2 "
          "against the largest vision model)", True, bool(n_par.min() >= 1e4 * vis["num_parameters"].max()),
          fmt="{}")
    ends, cfg = set(), []
    for f in glob.glob(os.path.join(ROOT, "results_llm_h100", "headline", "*.json")):
        d = json.load(open(f, encoding="utf-8"))
        ends.add(round(100 * d["history"][-1]["lr"] / d["history"][0]["lr"]))
        cfg.append(d["config"])
    check(f"four-epoch runs end at 15% of the peak (every one of the {len(cfg)} language evaluation runs)", "15",
          "/".join(str(x) for x in sorted(ends)))
    # Section 2.2: "Four tested modules form the study layer's core: search ..., studies ..., analysis
    # ... plots ...": each is a module of the package that a test module of tests/ imports.
    import re
    tests = "".join(open(f, encoding="utf-8").read() for f in glob.glob(os.path.join(ROOT, "tests", "test_*.py")))
    core = ("search", "studies", "analysis", "plots")
    tested = [m for m in core if os.path.exists(os.path.join(ROOT, "optframework", f"{m}.py"))
              and re.search(rf"(from optframework import [^\n]*\b{m}\b|from optframework\.{m} import|"
                            rf"import optframework\.{m}\b|from optframework import \([^)]*\b{m}\b)", tests)]
    check("four tested modules form the study layer's core: search, studies, analysis, plots (modules of the "
          "package that the tests import)", "search,studies,analysis,plots", ",".join(tested))
    # Section 2.1: KL-Shampoo and KL-SOAP "are fetched by a one-time command from one fixed,
    # checksum-verified revision" -- optframework/fetch_kl.py pins a full commit hash and the SHA-256 of
    # the upstream file. (The revision's date, which the paper gives, is not in the repository and is not checked.)
    fk = open(os.path.join(ROOT, "optframework", "fetch_kl.py"), encoding="utf-8").read()
    pin = len(re.findall(r'^PINNED_COMMIT = "[0-9a-f]{40}"$', fk, re.M))
    sha = len(re.findall(r'^UPSTREAM_SHA256 = "[0-9a-f]{64}"$', fk, re.M))
    check("the KL optimizers are fetched from one fixed, checksum-verified revision (pinned commit; SHA-256)",
          "1; 1", f"{pin}; {sha}")
    # GPT-2's vocabulary size, read from optframework/text_data.py without importing it (that module
    # imports PyTorch, and this group runs without it).
    import ast
    src = open(os.path.join(ROOT, "optframework", "text_data.py"), encoding="utf-8").read()
    GPT2_VOCAB = next(ast.literal_eval(n.value) for n in ast.parse(src).body
                      if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "GPT2_VOCAB" for t in n.targets))
    blocks = sorted({c["max_train_blocks"] for c in cfg})
    window = sorted({c["block_size"] for c in cfg})
    check("perplexity over 1,024-token windows (every language evaluation run)", "1024", "/".join(str(w) for w in window))
    check("a fixed 15M-token subset of WikiText-103 (training windows x window length)", "15M",
          "/".join(f"{b * window[0] / 1e6:.0f}M" for b in blocks))
    tb = blocks[0] * window[0] * GPT2_VOCAB * 4 / 1e12
    check(f"SAF's per-token output store would need more than 3 TB per epoch (float32, GPT-2's vocabulary: "
          f"{tb:.2f} TB)", True, bool(tb > 3), fmt="{}")


def supplementary_protocol():
    """Table 2, the supplementary run's column and the general note under it; Section 3.2: "With
    that later code, the ten runs that repeat main-study settings (mlp, SGD, ERM) reproduce the
    original results exactly, which we attribute to this configuration's deterministic GPU operations;
    repeated ResNet runs differ." The ten are counted over all 1,400 pairs of a supplementary and a main-study
    evaluation run of the same model, dataset, optimizer, method and seed; the attribution is an
    interpretation and is not checked. The repeated ResNet runs are the ERM configurations of the
    reference task that a study ran twice, in its optimizer search and again in its sharpness
    search. Run-hours are the sum of ``total_seconds`` (the measure behind the main study's
    1,498). "Wider for all but SGD, SAM and Momentum-SAM": the supplementary search spaces the package
    declares (``SUPP_OPT_SPACES``, ``SUPP_SAM_SPACES``; ``printed_commands`` shows that they re-plan the
    run's trials) against the main study's, per optimizer and method, and the values the supplementary
    searches drew that lie outside the main study's ranges. The KL optimizers' share is read from each
    run's parameter groups: the group with a preconditioning frequency is the KL group, the other
    AdamW's fallback. The records' source digest is pinned. "No run uses warmup": every run record
    of every results directory (search, evaluation, superseded, calibration, larger-radius, anchor
    and preflight runs), a record without the field counting as a run with warmup."""
    print("\n== The supplementary run's protocol (Table 2, Section 3.2) ==")
    import re
    import pandas as pd
    from optframework import search as S
    O, SS, H = (_frame("results_supplementary", st, "index.jsonl") for st in ("opt_search", "sam_search", "headline"))
    M = _frame("results", "headline", "index.jsonl")
    allr = (O, SS, H)
    check("4,930 runs (optimizer search + sharpness search + evaluation)", "2560+970+1400=4930",
          f"{len(O)}+{len(SS)}+{len(H)}={len(O) + len(SS) + len(H)}")
    secs = pd.concat([pd.to_numeric(d["total_seconds"], errors="coerce") for d in allr]).astype(float)
    untimed = int((~np.isfinite(secs)).sum())             # a run without a finite time is reported, not dropped
    hours = float(secs[np.isfinite(secs)].sum()) / 3600
    check("about 860 run-hours (nearest ten, halves up)", "860",
          f"{int(hours / 10 + 0.5) * 10}" + (f" ({untimed} runs without a finite time)" if untimed else ""))
    check("...all on H100 GPUs", "NVIDIA H100", "/".join(sorted(set().union(*(set(d["gpu_name"]) for d in allr)))))
    t1 = O.groupby(["model", "dataset", "optimizer"]).apply(
        lambda d: d[[c for c in d.columns if c.startswith("optimizer.")]].astype(str).drop_duplicates().shape[0])
    check("optimizers tuned under ERM on each task, 32 Sobol trials per search", "erm; 40 searches, 32 trials",
          f"{'/'.join(sorted(set(O['sam'])))}; {len(t1)} searches, {'/'.join(str(v) for v in sorted(set(t1)))} trials")
    sm = SS[SS["sam"] != "erm"]
    t2 = sm.groupby(["optimizer", "sam"]).apply(
        lambda d: d[[c for c in d.columns if c.startswith("sam.")]].astype(str).drop_duplicates().shape[0])
    check("sharpness methods tuned under each optimizer on the reference task, 16 trials per search",
          "30 searches, 16 trials; resnet/cifar10",
          f"{len(t2)} searches, {'/'.join(str(v) for v in sorted(set(t2)))} trials; "
          + "/".join(sorted(set(SS["model"] + "/" + SS["dataset"]))))
    ss, hs = sorted({int(x) for d in (O, SS) for x in d["seed"]}), sorted({int(x) for x in H["seed"]})
    check("search runs: 50 epochs, 2 seeds not used in evaluation; evaluation runs: 50 epochs, the main study's 5 seeds",
          "50, [10, 11]; 50, [0, 1, 2, 3, 4]; shared 0; main's: True",
          f"{'/'.join(str(int(e)) for e in sorted(set(O['epochs']) | set(SS['epochs'])))}, {ss}; "
          f"{'/'.join(str(int(e)) for e in sorted(set(H['epochs'])))}, {hs}; shared {len(set(ss) & set(hs))}; "
          f"main's: {hs == sorted({int(x) for x in M['seed']})}")
    betas = lambda o: sorted({tuple(b) for d in allr for b in d[d["optimizer"] == o]["optimizer.betas"]})
    check("SOAP's betas kept not searched (like AdamW's): the same pair in every SOAP run of the three stages",
          "[(0.95, 0.95)]; [(0.9, 0.999)]", f"{betas('soap')}; {betas('adamw')}")
    check("...searched in the main study (SOAP's vision and language spaces both declare betas)", "True/True",
          f"{'betas' in {q.name for q in S.OPT_SPACES['soap'].dims}}/{'betas' in {q.name for q in S.LM_OPT_SPACES['soap'].dims}}")
    share = collections.defaultdict(set)
    for f in glob.glob(os.path.join(SUPP, "headline", "*.json")):
        r = json.load(open(f, encoding="utf-8"))
        c, md = r["config"], r["metadata"]
        if c["optimizer"] in KL_OPTS:
            g, eff = md["optimizer_param_group_sizes"], md["effective_optimizer_param_groups"]
            kl = [i for i, e in enumerate(eff) if "precondition_frequency" in e]   # the other group is AdamW's
            if len(g) != len(eff) or len(kl) != 1:
                raise RuntimeError(f"{os.path.basename(f)}: no single KL parameter group")
            share[(c["model"], c["dataset"])].add(100 * g[kl[0]]["parameters"] / sum(x["parameters"] for x in g))
    allv = sorted(v for s_ in share.values() for v in s_)
    check("the KL optimizers precondition 93-99% of every model (from the runs' parameter groups)", "8 tasks, 93-99",
          f"{len(share)} tasks, {round(allv[0] + 1e-9):.0f}-{round(allv[-1] + 1e-9):.0f}")      # halves up
    check("...convolution kernels routed as matrices (kernel_view of the KL runs; no other run sets it)", "matrix/none",
          f"{'/'.join(sorted(set(H[H['optimizer'].isin(KL_OPTS)]['optimizer.kernel_view'])))}/"
          f"{'none' if H[~H['optimizer'].isin(KL_OPTS)]['optimizer.kernel_view'].isna().all() else 'some'}")
    check("on the reference task the KL optimizers now precondition 98% of the weights", "98",
          "/".join(f"{round(v + 1e-9):.0f}" for v in sorted(share[("resnet", "cifar10")])))
    four = ("adamw", "soap", "kl-soap", "kl-shampoo")
    hi = lambda sp, o: next(q for q in sp[o].dims if q.name == "lr").hi
    check("non-SGD learning rates up to 0.1 (0.03 in the main study): declared ceilings of AdamW, SOAP and the KL optimizers",
          "0.1/0.03", f"{'/'.join(sorted({format(hi(S.SUPP_OPT_SPACES, o), 'g') for o in four}))}/"
          f"{'/'.join(sorted({format(hi(S.OPT_SPACES, o), 'g') for o in four}))}")
    drawn = {o: pd.to_numeric(O[O["optimizer"] == o]["optimizer.lr"]).max() for o in four}
    # A cross-check of the claim above, not a statement of the text: the raised ceiling was used.
    check("cross-check: the searches drew learning rates between 0.03 and 0.1 for each of the four (each "
          "optimizer's highest drawn rate)", "4 of 4",
          f"{sum(0.03 < drawn[o] < 0.1 for o in four)} of 4")
    check("...SGD's learning-rate range is the same in both runs (up to 1)", "1/1",
          f"{format(hi(S.SUPP_OPT_SPACES, 'sgd'), 'g')}/{format(hi(S.OPT_SPACES, 'sgd'), 'g')}")

    def outside(df, target, spaces):
        bad = collections.Counter()
        for name, g in df.groupby(target):
            if name == "erm":
                continue
            for q in spaces[name].dims:
                col = f"{target}.{q.name}"
                if col not in g:
                    continue
                for v in g[col].dropna():
                    if q.kind in ("log", "lin"):
                        ok = q.lo * (1 - 1e-9) <= v <= q.hi * (1 + 1e-9)
                    else:
                        ok = any(_same_value(list(c) if isinstance(c, tuple) else c, v) for c in q.choices)
                    bad[name] += not ok
            bad[name] += 0
        return bad
    out = outside(O, "optimizer", S.OPT_SPACES) + outside(SS, "sam", S.SAM_SPACES)
    names = sorted(set(O["optimizer"]) | (set(SS["sam"]) - {"erm"}))

    def compare(sup, main):
        # "same" when the two spaces declare the same dimensions and ranges; "wider" when a range or a
        # list of choices of the supplementary space reaches beyond the main study's
        dims = lambda sp: [(q.name, q.kind, getattr(q, "lo", None), getattr(q, "hi", None),
                            repr(getattr(q, "choices", None))) for q in sp.dims]
        if dims(sup) == dims(main):
            return "same"
        m = {q.name: q for q in main.dims}
        for q in sup.dims:
            p_ = m.get(q.name)
            if p_ is None or (q.lo < p_.lo or q.hi > p_.hi if q.kind in ("log", "lin")
                              else bool({repr(c) for c in q.choices} - {repr(c) for c in p_.choices})):
                return "wider"
        return "other"
    kind = {k: compare(S.SUPP_OPT_SPACES[k], S.OPT_SPACES[k]) if k in S.SUPP_OPT_SPACES
            else compare(S.SUPP_SAM_SPACES[k], S.SAM_SPACES[k]) for k in names}
    check("search ranges wider for all but SGD, SAM and Momentum-SAM (the declared supplementary spaces against "
          "the main study's; the methods with no drawn value outside the main study's ranges)",
          "same: msam,sam,sgd; wider: adamw,asam,kl-shampoo,kl-soap,looksam,mesa,saf,soap; none drawn outside: msam,sam,sgd",
          "; ".join(f"{v}: " + ",".join(k for k in names if kind[k] == v) for v in ("same", "wider", "other")
                    if v != "other" or "other" in kind.values())
          + "; none drawn outside: " + ",".join(k for k in names if out[k] == 0))
    cv = sorted(set().union(*(set(d["code_version"]) for d in allr)))
    meta = [json.load(open(f, encoding="utf-8")).get("metadata", {})
            for st in ("opt_search", "sam_search", "headline") for f in glob.glob(os.path.join(SUPP, st, "*.json"))]
    versions = all(m.get(k) for m in meta for k in ("framework_version", "torch_version", "python_version"))
    check("the records carry the package, PyTorch and Python versions and a digest of the package sources",
          "4930 records: versions; 1 digest, src:85c1a1b4ae84", f"{len(meta)} records: "
          f"{'versions' if versions else 'versions missing'}; {len(cv)} digest, {', '.join(cv)}")
    launch = _rows("results_supplementary", "launches.jsonl")
    log = open(os.path.join(SUPP, "launcher.log"), encoding="utf-8").read()
    done = re.search(r"study complete in ([0-9.]+) h of this launch", log)
    check("one command, 27.7 hours on four H100 GPUs, 32 runs at a time", "1 launch, no arguments, 4 x NVIDIA H100, 27.7 h, 32",
          f"{len(launch)} launch, {'no arguments' if launch[0]['argv'] == [] else launch[0]['argv']}, "
          f"{len(launch[0]['gpus'])} x {launch[0]['gpus'][0]}, {done.group(1)} h, {launch[0]['workers']}")

    def erm_runs(d):
        out_ = {}
        for f in glob.glob(os.path.join(d, "*.json")):
            r = json.load(open(f, encoding="utf-8"))
            c = r.get("config", {})
            if (c.get("model"), c.get("optimizer"), c.get("sam")) == ("mlp", "sgd", "erm"):
                out_[(c["dataset"], c["seed"])] = r
        return out_
    rm, rs = erm_runs(os.path.join(ROOT, "results", "headline")), erm_runs(os.path.join(SUPP, "headline"))
    fields = ("train_loss", "val_loss", "test_loss", "train_acc", "val_acc", "test_acc", "grad_norm",
              "sharpness", "hessian_lambda_max", "hessian_trace")
    epochs = same = 0
    for k in sorted(rs):
        ha, hb = rm[k]["history"], rs[k]["history"]
        epochs += max(len(ha), len(hb))                  # an epoch only one run has counts as a difference
        same += sum(all(a_.get(x) is not None and a_.get(x) == b_.get(x) for x in fields) for a_, b_ in zip(ha, hb))
    check("with that later code, the ten runs that repeat main-study settings (mlp, SGD, ERM) reproduce the original "
          "results exactly (every loss, accuracy and probe value, epoch by epoch)", "10 runs, 500 of 500 epochs",
          f"{len(rs)} runs, {same} of {epochs} epochs")

    def settings(c):
        # what a run was trained with: its configuration without the output directory, floats to nine
        # significant digits (the main study's records store a selected value to twelve)
        norm = lambda v: (float(f"{v:.9g}") if isinstance(v, float) else {k: norm(x) for k, x in v.items()}
                          if isinstance(v, dict) else [norm(x) for x in v] if isinstance(v, list) else v)
        return json.dumps(norm({k: v for k, v in c.items() if k != "out_dir"}), sort_keys=True)

    def headline(root):
        out_ = {}
        for f in glob.glob(os.path.join(ROOT, root, "headline", "*.json")):
            c = json.load(open(f, encoding="utf-8"))["config"]
            out_[(c["model"], c["dataset"], c["optimizer"], c["sam"], c["seed"])] = c
        return out_
    hm, hs = headline("results"), headline("results_supplementary")
    hp = lambda c: settings({k: c.get(k) for k in ("optimizer_hparams", "sam_hparams", "epochs", "batch_size")})
    shared = sorted(k for k in hs if k in hm and hp(hs[k]) == hp(hm[k]))
    check("...and they are the only ones: evaluation runs of the supplementary run with a main-study run of the same "
          "model, dataset, optimizer, method and seed; those among them with the same hyperparameters (to nine "
          "significant digits), epochs and batch size", "1400; 10: mlp/sgd/erm",
          f"{sum(k in hm for k in hs)}; {len(shared)}: " + " ".join(sorted({f'{k[0]}/{k[2]}/{k[3]}' for k in shared})))

    pairs = []
    for root in ("results", "results_supplementary"):
        seen = {}
        for stage in ("opt_search", "sam_search"):
            for f in glob.glob(os.path.join(ROOT, root, stage, "*.json")):
                r = json.load(open(f, encoding="utf-8"))
                c = r.get("config", {})
                if (c.get("model"), c.get("sam")) == ("resnet", "erm") and "history" in r:
                    seen.setdefault(settings(c), {})[stage] = r
        pairs += [(root, v["opt_search"], v["sam_search"]) for v in seen.values() if len(v) == 2]
    equal = sum(len(a["history"]) == len(b["history"])
                and all(a_.get(x) == b_.get(x) for a_, b_ in zip(a["history"], b["history"]) for x in fields)
                for _, a, b in pairs)
    apart = [100 * abs(a["summary"]["test_acc_at_best_val"] - b["summary"]["test_acc_at_best_val"]) for _, a, b in pairs]
    check("repeated ResNet runs differ: ERM configurations of the reference task run twice with the same seed and "
          "settings, in a study's optimizer search and in its sharpness search (main study + supplementary run); "
          "those that reproduce; those whose test accuracy differs",
          "3 + 10; 0; 13",
          f"{sum(r_ == 'results' for r_, _, _ in pairs)} + {sum(r_ != 'results' for r_, _, _ in pairs)}; {equal}; "
          f"{sum(d > 0 for d in apart)}")
    # The general note of Table 2: "No run uses warmup, gradient clipping or the deterministic GPU mode."
    # Every run record of every results directory (search, evaluation, superseded, calibration,
    # larger-radius, anchor and preflight runs) and every index row: warmup_epochs 0 (a record or row
    # without the field counts as a run with warmup); the deterministic option off, or absent from a
    # record or row that predates it.
    idx = [r for root in RUN_ROOTS
           for f in sorted(glob.glob(os.path.join(ROOT, root, "**", "index.jsonl"), recursive=True)) for r in _rows(f)]
    # Gradient clipping: no call of torch's clip_grad_norm_ or clip_grad_value_ in the package's source as
    # checked out (the fetched _kl.py is not part of it), and no setting for it -- no field of the run
    # configuration, and no key of any run record's configuration or effective optimizer and
    # sharpness-method settings, that names clipping or a gradient-norm limit.
    import dataclasses
    from optframework.config import ExperimentConfig

    def keys(obj):                                       # every key, at any depth, in lists too
        if isinstance(obj, dict):
            for k, v in obj.items():
                yield str(k)
                yield from keys(v)
        elif isinstance(obj, list):
            for v in obj:
                yield from keys(v)

    def clip_word(k):                                    # clipping, or a limit on the norm (of the gradient)
        w = re.sub(r"[^a-z]", "", k.lower())
        return "clip" in w or "maxnorm" in w or ("grad" in w and "norm" in w and any(x in w for x in ("max", "limit", "cap", "thresh")))
    options = {f.name for f in dataclasses.fields(ExperimentConfig) if clip_word(f.name)}
    cfgs = []
    for _, _, d in _run_records():
        cfgs.append(d["config"])
        options |= {k for part in (d["config"], d["metadata"].get("effective_optimizer_hparams"),
                                   d["metadata"].get("effective_sam_hparams")) for k in keys(part or {}) if clip_word(k)}
    warm = sum(c.get("warmup_epochs", "missing") != 0 for c in cfgs) + sum(r.get("warmup_epochs", "missing") != 0 for r in idx)
    mode = lambda c: "on" if c.get("deterministic", False) is not False else "off" if "deterministic" in c else "predating"
    det, det_rows = collections.Counter(map(mode, cfgs)), collections.Counter(map(mode, idx))
    src = "".join(open(f, encoding="utf-8").read() for f in glob.glob(os.path.join(ROOT, "optframework", "*.py"))
                  if os.path.basename(f) != "_kl.py")
    check("no run uses warmup, gradient clipping or the deterministic GPU mode (run records and index rows with "
          "warmup; clip_grad calls in the package's source, clipping settings in the configuration and the run "
          "records; the deterministic mode on, off, and predating the option, in the run records and the index rows)",
          "0 of 8428 records and 8428 rows; 0 calls, no setting; records 0 on, 4970 off, 3458 predating, rows 0 on, "
          "4970 off, 3458 predating",
          f"{warm} of {len(cfgs)} records and {len(idx)} rows; {src.count('clip_grad')} calls, "
          + (f"settings {sorted(options)}" if options else "no setting")
          + f"; records {det['on']} on, {det['off']} off, {det['predating']} predating, "
          f"rows {det_rows['on']} on, {det_rows['off']} off, {det_rows['predating']} predating")
    # "GPT-2 trains with the default dropout of its Hugging Face configuration (0.1), so a two-pass method
    # draws a fresh mask for each pass, as in the SAM implementation that the package follows [davda54/sam];
    # the vision models have none." The value 0.1 is the Hugging Face default and is not checked; the code: two
    # forward passes in SAM's step and no random state reset, no dropout set in the GPT-2 module, none in the
    # vision models.
    read = lambda name: open(os.path.join(ROOT, "optframework", name), encoding="utf-8").read()
    body = read("sam.py")[read("sam.py").index("class SAM(SharpnessMethod):"):]
    body = body[:body.index("\nclass ", 10)]
    check("SAM's step: forward passes, random-state resets; 'drop' in gpt.py; 'dropout' in models.py", "2, 0; 0; 0",
          f"{body.count('self.model(x)')}, {body.count('set_rng_state') + body.count('manual_seed')}; "
          f"{read('gpt.py').lower().count('drop')}; {read('models.py').lower().count('dropout')}")


def table2_notes():
    """Table 2, note a and the row "Search ranges" of the main study: every value the main study's
    searches drew lies inside the space the package's ``search`` module declares for its domain. This
    shows only that the declared ranges contain the draws; that they are the ranges the study used
    (not wider ones) follows from ``printed_commands``, whose dry runs regenerate every search trial
    from the declared spaces and find each one recorded."""
    print("\n== Table 2: search ranges as declared ==")
    from optframework import search as S

    def drawn(res, domain):
        n = out = 0
        for sub, target in (("opt_search", "optimizer"), ("sam_search", "sam")):
            d = _frame(res, sub, "index.jsonl")
            for name, g in d.groupby(target):
                if name == "erm":
                    continue
                for q in S.space_for(target, name, domain).params:
                    for v in g[f"{target}.{q.name}"].dropna():
                        n += 1
                        if q.kind in ("log", "lin"):
                            ok = q.lo * (1 - 1e-9) <= v <= q.hi * (1 + 1e-9)
                        elif q.choices is not None:
                            ok = any(_same_value(list(c) if isinstance(c, tuple) else c, v) for c in q.choices)
                        else:
                            ok = _same_value(list(q.value) if isinstance(q.value, tuple) else q.value, v)
                        out += not ok
        return f"{n} values, {out} outside"
    check("search ranges as declared in the package's search module for each domain (main study: vision; language)",
          "3072 values, 0 outside; 168 values, 0 outside",
          f"{drawn('results', 'vision')}; {drawn('results_llm_h100', 'lm')}")


def both_runs_optimizers():
    """Table 4, block "Second- against first-order optimizers"; Section 3.2, "By mean rank a second-order
    optimizer leads for every sharpness-aware method" and "Both findings hold on vision under stricter
    tuning"; the abstract's "overall and for every sharpness-aware method". A lead is the
    best second-order cell's seed mean minus the best first-order cell's, per task and sharpness-axis
    setting (in percent of the first-order test perplexity on GPT-2, per size and method). The CI is
    ``analysis.bootstrap_ci`` over the 48 combinations without ERM (its defaults), as Table 4
    prints it. The 336 comparisons are the seed-paired t-tests of each second- with each
    first-order optimizer in each of the 56 combinations, Benjamini-Hochberg-corrected at 5%
    together. A seed value that is not finite is reported with the first claim of the main study or
    supplementary run that holds it, and with GPT-2's claim (pandas' means and maxima would skip it)."""
    print("\n== Second- against first-order optimizers, both vision runs and GPT-2 (Table 4, Section 3.2) ==")
    from scipy import stats as _st
    M = _frame("results", "headline", "index.jsonl")
    Sp = _frame("results_supplementary", "headline", "index.jsonl")
    for name, df, w56, w48, w_med, w_ci, w_bh in (
            ("main study", M, "54 of 56", "46 of 48", "1.6", "1.6 [1.3, 1.9]", "186/67 of 336"),
            ("supplementary run", Sp, "56 of 56", "48 of 48", "1.6", "1.6 [1.1, 1.8]", "290/0 of 336")):
        cm = df.groupby(["model", "dataset", "sam", "optimizer"])[ACC].mean().unstack() * 100
        lead = cm[list(SECOND_ORDER)].max(axis=1) - cm[list(FIRST_ORDER)].max(axis=1)
        meth = lead[lead.index.get_level_values("sam") != "erm"]
        check(f"{name}: combinations of task and sharpness method in which the best second-order optimizer leads",
              w56, f"{int((lead > 0).sum())} of {len(lead)}" + _finite_col(df, ACC))
        check(f"{name}: the same count without ERM (combinations of method and vision task)", w48,
              f"{int((meth > 0).sum())} of {len(meth)}")
        check(f"{name}: median lead over the method-task combinations (percentage points of accuracy)", w_med, f"{meth.median():.1f}")
        a = meth.to_numpy(dtype=float)
        p, lo, hi = A.bootstrap_ci(a, statistic=np.median, seed=0)
        n_fin = int(np.isfinite(a).sum())                # bootstrap_ci leaves a non-finite value out
        check(f"{name}: median margin over these 48 combinations, in percentage points of accuracy [95% bootstrap CI over the 48]",
              w_ci, f"{p:.1f} [{lo:.1f}, {hi:.1f}]" + ("" if n_fin == len(a) == 48 else f" over {n_fin} of {len(a)}"))
        pv = df.pivot_table(index=["model", "dataset", "sam", "seed"], columns="optimizer", values=ACC) * 100
        mu, ps = [], []
        for so in SECOND_ORDER:
            for fo in FIRST_ORDER:
                for _, x in (pv[so] - pv[fo]).groupby(level=[0, 1, 2]):
                    n, m_, se = x.count(), x.mean(), x.std() / np.sqrt(x.count())
                    mu.append(m_)
                    ps.append(2 * _st.t.sf(abs(m_ / se), n - 1))
        rej = _bh_rejected(ps)
        mu = np.asarray(mu)
        check(f"{name}: seed-paired comparisons significant for / against the second-order optimizer (BH, 5%)",
              w_bh, f"{int((rej & (mu > 0)).sum())}/{int((rej & (mu < 0)).sum())} of {len(mu)}")
    lm = _frame("results_llm_h100", "headline", "index.jsonl")
    c = lm.groupby(["model", "dataset", "sam", "optimizer"])[PPL].mean().unstack()
    d = 100 * (c[list(FIRST_ORDER)].min(axis=1) - c[list(SECOND_ORDER)].min(axis=1)) / c[list(FIRST_ORDER)].min(axis=1)
    d = d[d.index.get_level_values("sam") != "erm"]
    check("GPT-2: a method's best second-order pairing beats its best first-order one in all 15 (median, % of test perplexity)",
          "15 of 15, 1.2", f"{int((d > 0).sum())} of {len(d)}, {d.median():.1f}" + _finite_col(lm, PPL))
    for name, path, metric, lower, want in (("vision, main study", "results", ACC, False, "6 of 6"),
                                            ("vision, supplementary run", "results_supplementary", ACC, False, "6 of 6"),
                                            ("language", "results_llm_h100", PPL, True, "5 of 5")):
        df = A.load(os.path.join(ROOT, path, "headline", "index.jsonl"))
        tops = []
        for m in sorted(set(df["sam"]) - {"erm"}):
            r = _rankings(df[df["sam"] == m], metric, lower)["optimizer"]
            tops.append(all(t in SOAP_OR_KL_SOAP for t in _at_extreme({k: v[0] for k, v in r.items()}).split("=")))
        check(f"{name}: a second-order optimizer, SOAP or KL-SOAP, has the best mean rank for every "
              f"sharpness-aware method", want, f"{sum(tops)} of {len(tops)}")
    best = A.select_best(A.load(os.path.join(SUPP, "headline", "index.jsonl")), report_metric=ACC)
    # Ranked as analysis.rank_values does: means compared at nine decimals, ties at their average
    # rank, a cell without a finite mean last.
    best = best.assign(m9=best[f"{ACC}_mean"].astype(float).round(9))
    best = best.assign(rank=best.groupby(["model", "dataset", "sam"])["m9"].rank(ascending=False, na_option="bottom"))
    pm = best.groupby(["model", "optimizer"])["rank"].mean().unstack()
    check("supplementary run: both KL optimizers outrank AdamW and SGD by mean rank on every model", "4 of 4",
          f"{int((pm[list(KL_OPTS)].max(axis=1) < pm[list(FIRST_ORDER)].min(axis=1)).sum())} of {len(pm)}")
    # Section 3.2: "the supplementary run fixes the betas, and SOAP still outranks AdamW there on every model".
    check("supplementary run: SOAP still outranks AdamW by mean rank on every model", "4 of 4",
          f"{int((pm['soap'] < pm['adamw']).sum())} of {len(pm)}")
    ref = Sp[(Sp["model"] == "resnet") & (Sp["dataset"] == "cifar10")].groupby(["optimizer", "sam"])[ACC].mean()
    so_ = ref[[i for i in ref.index if i[0] in SECOND_ORDER]]
    fo_ = ref[[i for i in ref.index if i[0] in FIRST_ORDER]]
    check("supplementary run, reference task: every second-order configuration beats every first-order one",
          "21 against 14: True", f"{len(so_)} against {len(fo_)}: {bool(so_.min() > fo_.max())}")


def both_runs_sharpness():
    """Table 4, block "Sharpness methods against ERM"; Section 3.2 on the supplementary run; the
    Conclusion's "on vision at most 0.02 percentage points on average" (the average is over optimizers
    and tasks). A gain is a method's cell mean minus ERM's (same task and optimizer), in percentage
    points of accuracy. The brackets are
    ``analysis.bootstrap_ci`` over the groups a value summarizes (40 task-optimizer groups for a
    method; 16 and 24 for the first- and second-order means of the six methods; 8 tasks for the pair);
    a "-0.00" end prints as 0.00. The 240 are the seed-paired t-tests of every method against ERM in
    each group, Benjamini-Hochberg-corrected at 5%. A seed value that is not finite is reported with
    the first claim of the main study or supplementary run that holds it (pandas' means would skip
    it). A tie for the lowest or highest mean gain, or among the first three mean ranks, is named in
    the recomputed value, so the claim fails rather than taking whichever name comes first."""
    print("\n== Sharpness methods against ERM, both vision runs (Table 4, Section 3.2, Conclusion) ==")
    z = lambda x, d=2: ("%.*f" % (d, x)).replace("-0.00", "0.00")
    T = ["model", "dataset"]

    def ci(v, n, point=None):
        # bootstrap_ci leaves non-finite values out: a value over another number of groups than the
        # label's n says so, and fails
        a = v.to_numpy(dtype=float)
        p, lo, hi = A.bootstrap_ci(a, statistic=np.mean, seed=0)
        return f"{point or '%+.2f' % p} [{z(lo)}, {z(hi)}]" + (
            "" if np.isfinite(a).sum() == len(a) == n else f" over {int(np.isfinite(a).sum())} of {len(a)} groups")
    stated = {"main study": ("-0.51 [-0.64, -0.38]", "-0.06 [-0.18, 0.06]", "-0.13 [-0.22, -0.03]",
                             "-0.20 [-0.28, -0.13]", "+0.23 [0.08, 0.38]"),
              "supplementary run": ("-0.22 [-0.41, -0.06]", "+0.015 [-0.03, 0.06]", "-0.08 [-0.26, 0.06]",
                                    "-0.06 [-0.12, 0.00]", "+0.37 [0.17, 0.65]")}
    frames = {"main study": _frame("results", "headline", "index.jsonl"),
              "supplementary run": _frame("results_supplementary", "headline", "index.jsonl")}
    seven, shape = {}, {}
    for name, df in frames.items():
        cell = (df.groupby(T + ["optimizer", "sam"])[ACC].mean() * 100).unstack()
        gain = cell.drop(columns="erm").sub(cell["erm"], axis=0)
        by = gain.mean()
        first = gain.index.get_level_values("optimizer").isin(FIRST_ORDER)
        lo_m, hi_m, f_, s_, pair = stated[name]
        # the lowest and the highest method by mean gain: a tie at nine decimals is named, and fails
        named = lambda names, idx, end: "" if names == idx else f" ({end}: {names})"
        check(f"{name}: mean gain, lowest of the six methods [CI over 40 groups]", lo_m,
              ci(gain[by.idxmin()], 40) + _finite_col(df, ACC) + named(_at_extreme(by), by.idxmin(), "lowest"))
        point = "%+.3f" % by.max() if name == "supplementary run" else None
        check(f"{name}: mean gain, highest of the six methods [CI over 40 groups]", hi_m,
              ci(gain[by.idxmax()], 40, point) + named(_at_extreme(by, last=True), by.idxmax(), "highest"))
        check(f"{name}: mean gain with first-order optimizers [CI over 16 groups]", f_, ci(gain[first].mean(axis=1), 16))
        check(f"{name}: mean gain with second-order optimizers [CI over 24 groups]", s_, ci(gain[~first].mean(axis=1), 24))
        check(f"{name}: Momentum-SAM with AdamW, mean gain [CI over 8 tasks]", pair,
              ci(gain["msam"].xs("adamw", level="optimizer"), 8))
        G = _seed_gains(df)
        check(f"{name}: seed-paired differences from ERM significant after BH correction", "0 of 240",
              f"{int(_bh_rejected(G['p']).sum())} of {len(G)}")
        check(f"{name}: over all tasks, no sharpness method gains more than 0.02 points over ERM on average", True,
              bool(by.max() <= 0.02), fmt="{}")
        pos = G.assign(pos=G["g"] > 0).groupby(["sam", "optimizer"])["pos"].agg(["sum", "size"])
        seven[name] = {f"{k[0]}/{k[1]}" for k, v in pos.iterrows() if v["sum"] >= 7}
        shape[name] = f"{len(pos)} pairs x {'/'.join(str(n) for n in sorted(set(pos['size'])))} tasks"
    check("Momentum-SAM with AdamW is the only one of the 30 method-optimizer pairs with a gain on at least 7 of the 8 "
          "tasks in both runs (each run's pairs and tasks counted)",
          "msam/adamw; main study 30 pairs x 8 tasks; supplementary run 30 pairs x 8 tasks",
          ",".join(sorted(seven["main study"] & seven["supplementary run"]))
          + "".join(f"; {name} {v}" for name, v in shape.items()))
    best = A.select_best(A.load(os.path.join(SUPP, "headline", "index.jsonl")), report_metric=ACC)
    r = A.rank_table(best, "sam", ["model", "dataset", "optimizer"], ACC)
    check("supplementary run: Momentum-SAM and MESA now rank narrowly better than ERM (the first three mean ranks, in "
          "Table 3's order)",
          "msam,mesa,erm", _ranked({k: v[0] for k, v in r.items()}, 3))


def cost():
    """Table 4, block "Cost", and Section 3.2: "a second-order training step takes 2.3-2.7 times
    AdamW's under ERM" on the reference task. Timings: ``results_supplementary/timing/timing.jsonl``,
    each configuration timed alone on one GPU (the launcher's log says so), with its cell's evaluated
    batch size and settings. Recorded times: each evaluation run's ``total_train_seconds`` over its
    epochs x steps per epoch, median over seeds, under ERM (a second-order or AdamW run without a finite
    recorded time is reported). The main study's column reads "not timed": it holds no timing file.
    Note a: the main study's vision evaluation runs ran on two GPU types."""
    print("\n== Cost of a training step (Table 4, Section 3.2) ==")
    t = _frame("results_supplementary", "timing", "timing.jsonl")
    H = _frame("results_supplementary", "headline", "index.jsonl")
    key = ["model", "dataset", "optimizer", "sam"]
    cells = set(map(tuple, H[key].to_numpy().tolist()))
    timed = set(map(tuple, t[key].to_numpy().tolist()))
    sps, spe = t["seconds_per_step"].astype(float), t["steps_per_epoch"].astype(float)
    finite = bool((np.isfinite(sps) & (sps > 0) & np.isfinite(spe) & (spe > 0) & t["finite"].astype(bool)).all())
    main = sorted(os.path.relpath(f, ROOT) for f in glob.glob(os.path.join(ROOT, "results", "**", "timing*"), recursive=True))
    # A timing is of its cell's evaluated configuration: its batch size and its optimizer's and sharpness
    # method's settings are those of the cell's evaluation runs (which hold one configuration).
    norm = lambda c: (c["batch_size"], json.dumps(c.get("optimizer_hparams") or {}, sort_keys=True),
                      json.dumps(c.get("sam_hparams") or {}, sort_keys=True))
    evaluated = collections.defaultdict(set)
    for f in glob.glob(os.path.join(SUPP, "headline", "sam=*.json")):
        c = json.load(open(f, encoding="utf-8"))["config"]
        evaluated[tuple(c[k] for k in key)].add(norm(c))
    as_run = sum(evaluated.get(tuple(r[k] for k in key)) == {norm(r)} for r in t.to_dict("records"))
    # Table 4's main-study column reads "not timed" in both timing rows: the main study holds no timing file.
    check("each configuration timed (one finite timing for each of the 280 evaluation cells, of the cell's evaluated "
          "configuration); the main study not timed (timing rows; distinct cells among them; evaluation cells timed; "
          "timings with the batch size and settings of their cell's evaluation runs; every time finite and positive; "
          "the main study's timing files)", "280; 280; 280 of 280; 280 of 280; True; none",
          f"{len(t)}; {t[key].drop_duplicates().shape[0]}; {len(cells & timed)} of {len(cells)}; {as_run} of {len(t)}; "
          f"{finite}; {', '.join(main) or 'none'}")
    # The ranges below take NaN into account (skipna=False): a cell without a time would print nan.
    e = t[t["sam"] == "erm"].pivot_table(index=["model", "dataset"], columns="optimizer", values="seconds_per_step", dropna=False)
    r = e[list(SECOND_ORDER)].div(e["adamw"], axis=0)
    check("second-order training step against AdamW's under ERM, timed alone on a GPU", "2.3-6.3",
          f"{r.min(skipna=False).min(skipna=False):.1f}-{r.max(skipna=False).max(skipna=False):.1f}")
    ref = r.loc[("resnet", "cifar10")]
    check("...on the reference task 2.3-2.7 times", "2.3-2.7", f"{ref.min(skipna=False):.1f}-{ref.max(skipna=False):.1f}")
    steps = t.groupby("dataset")["steps_per_epoch"].first()
    h = H.assign(rec=H["total_train_seconds"] / (H["epochs"] * H["dataset"].map(steps)))
    erm = h[h["sam"] == "erm"]
    rec = erm.groupby(["model", "dataset", "optimizer"])["rec"].median().unstack()
    rr = rec[list(SECOND_ORDER)].div(rec["adamw"], axis=0)
    used = erm[erm["optimizer"].isin(SECOND_ORDER + ("adamw",))]        # the runs behind these ratios
    lost = len(used) - len(_finite(used["rec"].tolist())[0])   # the median over seeds would skip a NaN: reported
    check("the same from the runs' recorded training times (median over seeds)", "1.1-4.1",
          f"{rr.min(skipna=False).min(skipna=False):.1f}-{rr.max(skipna=False).max(skipna=False):.1f}"
          + (f" ({lost} of {len(used)} second-order and AdamW ERM runs without a finite recorded time)" if lost else ""))
    launch = _rows("results_supplementary", "launches.jsonl")
    check("...eight runs per GPU", "8", f"{launch[0]['workers'] // len(launch[0]['gpus'])}")
    log = open(os.path.join(SUPP, "launcher.log"), encoding="utf-8").read()
    check("...each configuration timed alone on its GPU (the launcher's log)", True,
          "measuring 280 (4 at a time, each alone on its GPU)" in log, fmt="{}")
    s = t.pivot_table(index=["model", "dataset", "optimizer"], columns="sam", values="seconds_per_step", dropna=False)
    ratio = s["sam"] / s["erm"]
    so = ratio.index.get_level_values("optimizer").isin(SECOND_ORDER)
    check("SAM's step against ERM's on the same optimizer, timed alone: second- / first-order", "1.2-1.6 / 1.9-2.7",
          f"{ratio[so].min(skipna=False):.1f}-{ratio[so].max(skipna=False):.1f} / "
          f"{ratio[~so].min(skipna=False):.1f}-{ratio[~so].max(skipna=False):.1f}")
    M = _frame("results", "headline", "index.jsonl")
    check("note a: the main study's runs are spread over two GPU types", 2, M["gpu_name"].nunique(), fmt="{:.0f}")


def supplementary_tuning():
    """Section 5: "The supplementary run widens five of these vision ranges: its searches then mostly
    pick ASAM and MESA settings nearer to plain ERM, and 35 of its 203 selected values sit at an end.
    ... with a wider range, the supplementary search selects less reuse, and LookSAM is no longer last."
    "These" are the ranges at whose end a main-study value was selected; the five are the vision ones
    whose end is movable: an end that is not a limit of the method (a preconditioner refreshed every step, MESA's
    penalty from the first epoch, LookSAM's k = 2), by the rule of ``hyperparameter_boundaries``.
    "Nearer to plain ERM": ASAM's radius and MESA's KL weight selected below the main study's floors.
    The main study's selected values are its evaluation runs' (``_selected``). The 203 are the
    supplementary run's selected values that have a range with ends (``selection.json``; every
    dimension of ``SUPP_OPT_SPACES`` and ``SUPP_SAM_SPACES``, per task for an optimizer and per
    optimizer for a method), each taken as its search drew it -- the configuration of the selected
    trial in the search records -- and counted at an end by the rule of ``hyperparameter_boundaries``.
    The runs used those values but for one rule: SAF starts its penalty no earlier than its look-back,
    so under AdamW and SGD, whose searches drew a start of 1 (an end of 1, 2, 5, 10), it ran from 2
    (not an end); counting the values the runs used gives 33. In the main study the two coincide."""
    print("\n== The supplementary run's ranges and selections (Section 5) ==")
    import math
    from optframework import search as S
    par = lambda sp, m, n: next((q for q in sp[m].params if q.name == n), None)
    limit = lambda n_, h_, v_: (h_ == "precondition_frequency" and float(v_) == 1) or \
        (n_ == "mesa" and h_ == "kl_start_epoch" and float(v_) == 0) or (n_ == "looksam" and h_ == "k" and float(v_) == 2)
    main = _selected("results", (("optimizer", S.OPT_SPACES), ("sam", S.SAM_SPACES)))
    vis = []
    for (target, name, hp), (spec, val) in main.items():
        if _ordered_ends(spec) is None:
            continue
        hit = any(_same_value(val, e) for e in _ordered_ends(spec)) if spec.kind == "choice" else _near_end(spec, float(val))
        if hit and not limit(name, hp, val):
            vis.append(f"{name} {hp}")
    # A cross-check of the next claim, not a statement of the text: the movable ends, by the limits listed
    # above, are the five ranges that the supplementary run's spaces widen.
    check("cross-check: the main study's vision ranges with a selected value at an end that is not a limit of the "
          "method (hand-listed: a preconditioner refreshed every step, MESA's penalty from the first epoch, "
          "LookSAM's k = 2) are the five that the next claim finds widened",
          "asam rho, mesa ema_decay, mesa reinforce, saf kl_start_epoch, saf lookback", ", ".join(sorted(vis)))
    pub = S.SAM_SPACES
    supp_spaces = {"optimizer": S.SUPP_OPT_SPACES, "sam": S.SUPP_SAM_SPACES}

    def reaches_past(spec, val, q):
        # does the supplementary dimension q reach beyond the end of spec at which val sits? (A choice
        # of pairs, ordered in every component (_ordered_ends), is placed by the sum of its components.)
        if not getattr(q, "is_dim", False):
            return False
        if spec.kind == "choice":
            at = lambda c: sum(map(float, c)) if isinstance(c, (list, tuple)) else float(c)
            lo_c, hi_c = _ordered_ends(spec)
            end, other = (at(lo_c), at(hi_c)) if _same_value(val, lo_c) else (at(hi_c), at(lo_c))
            return q.kind == "choice" and any((at(c) - end) * (other - end) < 0 for c in q.choices)
        lower = (math.log(val / spec.lo) / math.log(spec.hi / spec.lo) if spec.kind == "log"
                 else (val - spec.lo) / (spec.hi - spec.lo)) <= 0.5
        return q.kind == spec.kind and (q.lo < spec.lo if lower else q.hi > spec.hi)
    ends, wider = [], []
    for (target, name, hp), (spec, val) in main.items():
        if _ordered_ends(spec) is None:
            continue
        if any(_same_value(val, e) for e in _ordered_ends(spec)) if spec.kind == "choice" else _near_end(spec, float(val)):
            ends.append(f"{name} {hp}")
            if reaches_past(spec, val, par(supp_spaces[target], name, hp)):
                wider.append(f"{name} {hp}")
    check("...the supplementary run widens five of these vision ranges (of the main study's vision ranges with a "
          "selected value at an end, those whose supplementary range reaches past that end)",
          "5 of 8: asam rho, mesa ema_decay, mesa reinforce, saf kl_start_epoch, saf lookback",
          f"{len(wider)} of {len(ends)}: {', '.join(sorted(wider))}")
    sel = json.load(open(os.path.join(SUPP, "selection.json"), encoding="utf-8"))["sam_tuned"]
    a = sum(sel[o]["asam"]["rho"] < par(pub, "asam", "rho").lo for o in sel)
    b = sum(sel[o]["mesa"]["reinforce"] < par(pub, "mesa", "reinforce").lo for o in sel)
    check("...its searches then mostly pick ASAM and MESA settings nearer to plain ERM (radius and KL weight "
          "below the main study's floors, under each of the five optimizers)", "5 of 5; 4 of 5",
          f"{a} of {len(sel)}; {b} of {len(sel)}")
    chosen = json.load(open(os.path.join(SUPP, "selection.json"), encoding="utf-8"))
    trials = collections.defaultdict(list)            # (task or optimizer, name) -> (values run, values drawn)
    for stage, target in (("opt_search", "optimizer"), ("sam_search", "sam")):
        for f in glob.glob(os.path.join(SUPP, stage, "*.json")):
            r = json.load(open(f, encoding="utf-8"))
            c = r["config"]
            key = (f"{c['model']}/{c['dataset']}", c["optimizer"]) if target == "optimizer" else (c["optimizer"], c["sam"])
            eff = r["metadata"][f"effective_{target}_hparams"]
            trials[(stage, key)].append(({k: eff.get(k, v) for k, v in c[f"{target}_hparams"].items()}, c[f"{target}_hparams"]))

    def drawn(stage, key, values):
        # the configuration the search drew for the selected trial: the trial whose values as run are
        # the selected ones (both of its seeds, which must agree)
        hits = {json.dumps(d, sort_keys=True) for run, d in trials[(stage, key)]
                if all(_same_value(run.get(k), v) for k, v in values.items())}
        if len(hits) != 1:
            raise RuntimeError(f"{stage} {key}: {len(hits)} drawn configurations match the selection")
        return json.loads(hits.pop())
    at_end = lambda spec, v: (any(_same_value(v, e) for e in _ordered_ends(spec)) if spec.kind == "choice"
                              else _near_end(spec, float(v)))
    n_values, n_drawn, n_run, n_inside, moved_by_rule = 0, 0, 0, 0, []
    for stage, space_of, items in (
            ("opt_search", S.SUPP_OPT_SPACES, [((cell, o), o, v) for cell, opts in chosen["opt_tuned"].items() for o, v in opts.items()]),
            ("sam_search", S.SUPP_SAM_SPACES, [((o, m), m, v) for o, ms in chosen["sam_tuned"].items() for m, v in ms.items()])):
        for key, name, values in items:
            specs_ = [q for q in space_of[name].dims if _ordered_ends(q) is not None]
            if not specs_:
                continue
            d = drawn(stage, key, values)
            for q in specs_:
                n_values += 1
                n_inside += _inside(q, d[q.name])
                n_drawn += at_end(q, d[q.name])
                n_run += at_end(q, values[q.name])
                if not _same_value(d[q.name], values[q.name]):
                    moved_by_rule.append(f"{name} {q.name} under {key[0]}")
    check(f"...and 35 of its 203 selected values sit at an end (each as its search drew it, inside its declared range; "
          f"the values the runs used give {n_run}, as {', '.join(moved_by_rule) or 'no value'} ran otherwise)",
          "35 of 203", f"{n_drawn} of {n_values}" + ("" if n_inside == n_values else f" ({n_values - n_inside} outside)"))
    ml = {hp: v for (target, name, hp), (_, v) in main.items() if name == "looksam"}
    reuse = lambda a_, k_: a_ * (k_ - 1) / k_
    less = sum(reuse(sel[o]["looksam"]["alpha"], sel[o]["looksam"]["k"]) < reuse(ml["alpha"], ml["k"]) for o in sel)
    check("with a wider range, the supplementary search selects less LookSAM reuse (under each optimizer)",
          "5 of 5", f"{less} of {len(sel)}")
    order = {}
    for name, root in (("main", "results"), ("supp", "results_supplementary")):
        b_ = A.select_best(A.load(os.path.join(ROOT, root, "headline", "index.jsonl")), report_metric=ACC)
        r = A.rank_table(b_, "sam", ["model", "dataset", "optimizer"], ACC)
        order[name] = _at_extreme({k: v[0] for k, v in r.items()}, last=True)
    check("...and LookSAM is no longer last (last by mean rank: main study, supplementary run)", "looksam, sam",
          f"{order['main']}, {order['supp']}")


def fig2_seed_sd():
    """Fig. 2, the line in each panel: "pooled seed SD of the non-SGD cells: ...% of the cell mean" --
    per GPT-2 size, the root of the mean over the non-SGD cells of each cell's seed variance (n - 1)
    over its squared mean, each cell weighted by its degrees of freedom as a pooled variance is; all
    seeds (3, or 5 in ten 774M cells, the only panel in which the weights differ: unweighted, its
    value is 1.35%, which an earlier version of the figure printed as 1.3%).
    ``paper/make_figures.py`` draws the same three numbers into the figure."""
    print("\n== Fig. 2: pooled seed SD per panel ==")
    import math
    rows = _rows("results_llm_h100", "headline", "index.jsonl")
    out = []
    for m in ("gpt2", "gpt2-medium", "gpt2-large"):
        c = collections.defaultdict(list)
        for r in rows:
            if r["model"] == m and r["optimizer"] in NON_SGD_OPTS:
                c[(r["optimizer"], r["sam"])].append(r[PPL])
        dof = np.array([len(v) - 1 for v in c.values()], dtype=float)
        rel = np.array([np.var(v, ddof=1) / np.mean(v) ** 2 for v in c.values()])
        out.append(100 * math.sqrt(float((dof * rel).sum() / dof.sum())))
    check("pooled seed SD of the non-SGD cells, % of the cell mean: 124M / 355M / 774M", "0.1/0.3/1.5",
          "/".join(f"{x:.1f}" for x in out))


# Every group of claims, in the order a run checks them, with the number of claims it checks. A full
# run checks EXPECTED_CLAIMS claims, the number README.md, ENVIRONMENT.md, requirements-lock.txt,
# study_limitations.md and SUPPLEMENTARY_RUNS.md quote; keep the counts in step when a check is added or
# removed (a group that checks another number is reported as a harness error, as are a group function
# missing from GROUPS or listed in it twice, and counts in GROUPS that do not add up to EXPECTED_CLAIMS).
GROUPS = (
    (records_agree, 1), (study_totals, 6), (run_records, 3), (vision_no_overfitting, 3), (language_does_overfit, 4),
    (sharpness_margin, 5), (section3_details, 22), (validation_selection, 1), (software_and_setup, 11), (supplementary_protocol, 22), (table2_notes, 1),
    (rank_table, 83), (optimizer_ranks, 11), (both_runs_optimizers, 17), (both_runs_sharpness, 16),
    (vision_sharpness_gains, 1), (cost, 8), (hessian_probe, 13), (fig2_seed_sd, 1), (sgd_rerun, 6),
    (hyperparameter_boundaries, 4), (supplementary_tuning, 6), (looksam_reuse, 1), (second_order_wall_clock, 7),
    (epoch_rule, 3), (seed_supplement, 1), (mesa_replicates_and_noise, 5), (language_radius_selection, 7),
    (lm_batch_transfer, 2),
    (printed_commands, 5),       # needs PyTorch (hpsearch.py and run.py import it)
    (kl_routing, 11),            # needs PyTorch
    (augmentation, 1),           # needs PyTorch (torchvision)
    (test_suite, 1),             # needs pytest and the packages the tests import (PyTorch among them)
)
EXPECTED_CLAIMS = 289


def main(argv=None) -> int:
    if _status is None:                                  # imported (or no child process): the calling process
        _claims_pid[:] = [os.getpid()]
    _stop_forked_copy()                                  # the child process: a copy forked while the package was imported
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--allow-skips", action="store_true",
                    help="exit 0 when the only shortfall is a group skipped for a missing optional package "
                         "(PyTorch, pytest or a package the tests import); by default such a partial run "
                         "exits 2. A failed claim, a crashed group or a harness error always exits 1")
    try:
        args = ap.parse_args(argv)
    except SystemExit as e:                              # --help exits 0; a usage error exits 1, not argparse's
        return 0 if e.code in (0, None) else 1           # 2, which here means that a group was skipped
    print(__doc__.split("\n")[0])
    _results.clear()                                     # a second call in one process counts its own claims only
    skipped, crashed, harness = [], [], []
    not_run = 0
    # GROUPS must list every group of this file once: every public function defined here but check and
    # main. One left out would never run; one listed twice would run and count twice.
    import inspect
    names = [g.__name__ for g, _ in GROUPS]
    defined = [n for n, f in globals().items() if inspect.isfunction(f) and f.__module__ == __name__
               and not n.startswith("_") and n not in ("check", "main")]
    for n in sorted(set(defined) - set(names)):
        print(f"  [HARNESS ERROR] {n} is a group function that GROUPS does not list")
        harness.append(f"{n} is not in GROUPS")
    for n, k in sorted(collections.Counter(names).items()):
        if k > 1:
            print(f"  [HARNESS ERROR] GROUPS lists {n} {k} times")
            harness.append(f"GROUPS lists {n} {k} times")
    if sum(n for _, n in GROUPS) != EXPECTED_CLAIMS:
        msg = f"the counts in GROUPS add up to {sum(n for _, n in GROUPS)}, EXPECTED_CLAIMS is {EXPECTED_CLAIMS}"
        print(f"  [HARNESS ERROR] {msg}")
        harness.append(msg)
    for group, n in GROUPS:
        before = len(_results)
        try:
            group()
        except _Skip as e:
            _stop_forked_copy()
            ran = len(_results) - before
            if ran == 0:
                print(f"  [SKIP] {group.__name__}: its {n} claim{'s' * (n != 1)} did not run ({e})")
                skipped.append(f"{group.__name__}, {n} claim{'s' * (n != 1)} ({e})")
                not_run += n
                continue
            print(f"  [CRASH] {group.__name__} stopped after {ran} of its {n} claims ({e})")
            crashed.append(f"{group.__name__} (stopped after {ran} of its {n} claims: {e})")
            not_run += max(n - ran, 0)
            continue
        except (Exception, SystemExit):                  # SystemExit: argparse and the commands' own errors
            _stop_forked_copy()
            ran = len(_results) - before
            print(f"  [CRASH] {group.__name__} raised after {ran} of its {n} claims:")
            print("    " + traceback.format_exc().rstrip().replace("\n", "\n    "))
            crashed.append(f"{group.__name__} (traceback above)")
            not_run += max(n - ran, 0)
            continue
        _stop_forked_copy()
        if len(_results) - before != n:
            print(f"  [HARNESS ERROR] {group.__name__} checked {len(_results) - before} claims; GROUPS gives {n}")
            harness.append(f"{group.__name__} checked {len(_results) - before}, GROUPS gives {n}")
    bad = [c for ok, c in _results if not ok]
    # The claims counted: those checked and those that did not run. Only a harness error makes this
    # differ from EXPECTED_CLAIMS, and then the line says so (it never prints more passes than claims).
    total = len(_results) + not_run
    notes = ([f"{len(bad)} failed"] if bad else []) + ([f"{not_run} did not run"] if not_run else []) + \
            ([f"{len(crashed)} group{'s' * (len(crashed) != 1)} crashed"] if crashed else []) + \
            ([f"{len(harness)} harness error{'s' * (len(harness) != 1)}"] if harness else []) + \
            ([f"{EXPECTED_CLAIMS} expected"] if total != EXPECTED_CLAIMS else [])
    print(f"\n{len(_results) - len(bad)}/{total} claims reproduce"
          + (f" ({', '.join(notes)})" if notes else "") + ".")
    for c in bad:
        print(f"  FAILED: {c}")
    for line in crashed:
        print(f"  CRASHED: {line}")
    for line in harness:
        print(f"  HARNESS ERROR: {line}")
    for line in skipped:
        print(f"  SKIPPED: {line}")
    if bad or crashed or harness or total != EXPECTED_CLAIMS:
        print("  " + ("A claim failed" if bad else "A group crashed or the harness found an error")
              + ", so this run does not verify the manuscript.")
        return 1
    if skipped:
        if args.allow_skips:
            print("  --allow-skips: accepting a run without the skipped groups.")
            return 0
        print("  Not every claim was checked, so this run does not verify the manuscript "
              "(pass --allow-skips to accept a run without the optional packages).")
        return 2
    return 0


if __name__ == "__main__":                               # the child process that _supervised starts (see the top)
    if _status is None:                                  # no interpreter to start a child with (an embedded Python)
        print("(no interpreter path: the claims run in this process, without the child process's guard)")
        raise SystemExit(main())
    try:
        _code = main()
    except BaseException:                                # one main() does not catch (Ctrl-C): a forked copy
        _stop_forked_copy()                              # ends silently, the child shows it and exits 1
        raise
    if os.getpid() == _claims_pid[0]:                    # not a forked copy of the child
        with open(_status, "w", encoding="utf-8") as _f:
            _f.write(f"exit {_code}")
    raise SystemExit(_code)
