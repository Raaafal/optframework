"""Fetch the KL-Shampoo/KL-SOAP reference implementation from its upstream repository.

The upstream repository (github.com/yorkerlin/KL-Methods; Lin et al., ICLR 2026)
specifies no license, so this project does not redistribute its ``optim/kl_opt.py``.
Instead, this script downloads that file directly from the authors' public
repository -- pinned to commit ``85adeb8`` (14 February 2026), whose file, after the
first transform below, is the one the published experiments used, and
checksum-verified -- applies the small local changes documented in
``THIRD_PARTY_NOTICES.md`` (section A) and in the resulting file's docstring, and
writes the result to ``optframework/_kl.py``. Every stage is checksum-verified: the
upstream bytes, the first transform (exactly the file the published results used,
``RESULT_SHA256_V1``) and the current file (``RESULT_SHA256``), which differs from
it only in the guard for a non-finite gradient on the very first step (and in the
docstring line describing it) -- a path that crashed and that no published run
took. An existing earlier file is upgraded in place without downloading anything.

Usage::

    python -m optframework.fetch_kl [--force]

Uses only the Python standard library (importing it does not import torch). See
``THIRD_PARTY_NOTICES.md`` section A for the upstream license status.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import re
import sys

UPSTREAM_REPO = "yorkerlin/KL-Methods"
UPSTREAM_PATH = "optim/kl_opt.py"
# The upstream commit the fetched file is pinned to (verified 2026-07-18).
PINNED_COMMIT = "85adeb8abe5792f45ae1a4df9f756f722203a8f7"
RAW_URL = f"https://raw.githubusercontent.com/{UPSTREAM_REPO}/{PINNED_COMMIT}/{UPSTREAM_PATH}"
# SHA-256 of the upstream file at the pinned commit (LF line endings, as served).
UPSTREAM_SHA256 = "442d743e516f7ed453e60d0502460ffdc744b8e1708dbdac56d4aef0929a9c1a"
# SHA-256 of the first transform's result (LF-normalized) -- the file the published runs used.
RESULT_SHA256_V1 = "0461b09058b570176bd01abc588a6beca05c86717daf417eeb8f6b5b61144990"
# SHA-256 of the current result: the first one with the first-step guard (upgrade()).
RESULT_SHA256 = "9b228eb624318397f13ee3886a8d5a1d39f631e274410ca928aeb5394920c17d"

DEFAULT_DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_kl.py")

HEADER_V1 = '''"""KL-Shampoo and KL-SOAP optimizers.

Vendored from the official reference implementation accompanying
"Understanding and Improving Shampoo and SOAP via Kullback-Leibler Minimization"
(Lin et al., ICLR 2026): https://github.com/yorkerlin/KL-Methods (optim/kl_opt.py).

Three changes were made, none of which alters the math on any finite-gradient
step:
  * the ``@torch.compile`` decorators were removed (Triton/inductor is unavailable
    on Windows and the decorators are a pure speed optimization);
  * the informational ``print`` statements in ``__init__`` were removed;
  * a guard at the top of ``update_preconditioner`` skips the preconditioner
    update when the incoming gradient is non-finite, so a single overflow step
    cannot poison the preconditioner state.

Note: ``KLOpt`` only supports parameters that squeeze to 2D or 3D tensors; the
framework's optimizer registry routes other shapes (1D, 4D) to AdamW via
``HybridOptimizer``.
"""
'''

GUARD_V1 = (
    "        if not torch.isfinite(grad).all():\n"
    "            # A diverged step (NaN/Inf gradients, e.g. a too-high LR trial): skip the curvature\n"
    "            # update so the accumulators stay finite and the eigendecomposition cannot crash on a\n"
    "            # NaN matrix (cuSOLVER raises). The run then completes and records its NaN loss like\n"
    "            # every first-order optimizer does, instead of dying without a result row.\n"
    "            return\n"
)

# The current file: the first-step guard. On the first step there is no eigenbasis yet, so the
# early return left state['Q'] = None and the next step failed on it; now the half-initialised
# state is dropped and the next finite gradient initialises the preconditioner as a first step.
HEADER = HEADER_V1.replace(
    "  * a guard at the top of ``update_preconditioner`` skips the preconditioner\n"
    "    update when the incoming gradient is non-finite, so a single overflow step\n"
    "    cannot poison the preconditioner state.\n",
    "  * a guard at the top of ``update_preconditioner`` skips the preconditioner\n"
    "    update when the incoming gradient is non-finite, so a single overflow step\n"
    "    cannot poison the preconditioner state; on the very first step it leaves\n"
    "    the preconditioner to be initialised by the next finite gradient.\n")

GUARD = GUARD_V1.replace(
    "            return\n",
    "            # On the first step there is no eigenbasis yet: drop the half-initialised state so\n"
    "            # the next finite gradient initialises the preconditioner as a normal first step.\n"
    "            if state['Q'] is None:\n"
    "                del state['Q']\n"
    "            return\n")


def kl_available() -> bool:
    """True once ``optframework/_kl.py`` is present and importable."""
    return importlib.util.find_spec("optframework._kl") is not None


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def transform(upstream_text: str) -> str:
    """Apply the three documented changes to the checksum-verified upstream source: the result
    is the file the published runs used (``RESULT_SHA256_V1``)."""
    t = upstream_text
    # 1. Remove the @torch.compile decorators (pure speed optimization; no Triton on Windows).
    t = re.sub(r"(?m)^[ \t]*@torch\.compile[ \t]*\n", "", t)
    # 2. Remove the __init__ console logging: the class-name helper that only feeds the
    #    prints, the two print-only if/else blocks (the damping one folds into a single
    #    assignment), and the trailing prints.
    t = re.sub(r"(?m)^[ \t]*class_name = .*\n[ \t]*if self\.using_klsoap:\n"
               r"[ \t]*class_name = .*\n", "", t)
    t = re.sub(r"(?m)^[ \t]*if self\.using_clamping:\n[ \t]*print\(.*\n"
               r"[ \t]*else:\n[ \t]*print\(.*\n", "", t)
    t = re.sub(r"(?m)^([ \t]*)if using_damping:\n[ \t]*print\(.*\n[ \t]*self\.damping = eps\n"
               r"[ \t]*else:\n[ \t]*print\(.*\n[ \t]*self\.damping = 0\.0\n",
               lambda m: m.group(1) + "self.damping = eps if using_damping else 0.0\n", t)
    t = re.sub(r"(?m)^[ \t]*print\(.*\n", "", t)
    # 3. Insert the non-finite-gradient guard right after update_preconditioner's docstring.
    t = re.sub(r"(?m)^(    def update_preconditioner\(self, grad, state\):\n(?:.*\n){3})",
               lambda m: m.group(1) + GUARD_V1, t, count=1)
    return HEADER_V1 + t


def upgrade(v1_text: str) -> str:
    """The current file from the first transform's result: the first-step guard and the header
    line describing it. Raises ``ValueError`` if the text is not shaped like that result."""
    if not v1_text.startswith(HEADER_V1) or v1_text.count(GUARD_V1) != 1:
        raise ValueError("not the first fetch_kl result; cannot upgrade it")
    return HEADER + v1_text[len(HEADER_V1):].replace(GUARD_V1, GUARD)


def prepare(upstream_text: str) -> str:
    """The current ``_kl.py`` from the upstream source: :func:`transform`, then :func:`upgrade`."""
    return upgrade(transform(upstream_text))


def _write_atomically(dest: str, text: str) -> None:
    """Write ``text`` to ``dest`` through a temporary file and a rename, so an interrupted write
    never leaves a truncated ``_kl.py`` behind."""
    tmp = dest + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dest)


def fetch(dest: str = DEFAULT_DEST, force: bool = False) -> int:
    if os.path.exists(dest) and not force:
        with open(dest, "rb") as f:
            current = f.read().replace(b"\r\n", b"\n")
        digest = _sha256(current)
        if digest == RESULT_SHA256:
            print(f"{dest} is already present and checksum-valid; nothing to do.")
            return 0
        if digest == RESULT_SHA256_V1:
            new = upgrade(current.decode("utf-8"))
            if _sha256(new.encode("utf-8")) != RESULT_SHA256:
                print("Upgrade produced an unexpected checksum; refusing to write. Please "
                      "report this.", file=sys.stderr)
                return 1
            _write_atomically(dest, new)
            print(f"Upgraded {dest} in place to the current version (first-step guard; checksum "
                  f"verified). Every finite-gradient step computes as before.")
            return 0
        print(f"{dest} exists but does not match the expected checksum.\n"
              f"Re-run with --force to overwrite it.", file=sys.stderr)
        return 1

    from urllib.request import Request, urlopen

    print(f"Downloading {UPSTREAM_PATH} from {UPSTREAM_REPO} at commit "
          f"{PINNED_COMMIT[:12]} ...")
    try:
        req = Request(RAW_URL, headers={"User-Agent": "optframework-fetch-kl"})
        with urlopen(req, timeout=60) as r:
            raw = r.read()
    except Exception as e:
        print(f"Download failed ({e}).\nCheck your network connection, or fetch the file "
              f"manually from\n  {RAW_URL}\nand re-run this script.", file=sys.stderr)
        return 1

    raw = raw.replace(b"\r\n", b"\n")
    got = _sha256(raw)
    if got != UPSTREAM_SHA256:
        print(f"Upstream checksum mismatch: expected {UPSTREAM_SHA256}, got {got}.\n"
              f"The upstream file changed even at the pinned commit URL; refusing to "
              f"continue. Please report this.", file=sys.stderr)
        return 1

    first = transform(raw.decode("utf-8"))
    got = _sha256(first.encode("utf-8"))
    if got != RESULT_SHA256_V1:
        print(f"Transformed-file checksum mismatch: expected {RESULT_SHA256_V1}, got {got}.\n"
              f"Refusing to write. Please report this.", file=sys.stderr)
        return 1
    result = upgrade(first)
    got = _sha256(result.encode("utf-8"))
    if got != RESULT_SHA256:
        print(f"Transformed-file checksum mismatch: expected {RESULT_SHA256}, got {got}.\n"
              f"Refusing to write. Please report this.", file=sys.stderr)
        return 1

    _write_atomically(dest, result)
    print(f"Wrote {dest} (checksum verified). The kl-soap and kl-shampoo optimizers "
          f"are now available.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m optframework.fetch_kl",
        description="Download and prepare the KL-Shampoo/KL-SOAP optimizer "
                    "(not redistributable; fetched from the authors' repository).")
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing (possibly modified) _kl.py")
    ap.add_argument("--dest", default=DEFAULT_DEST, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    return fetch(dest=args.dest, force=args.force)


if __name__ == "__main__":
    raise SystemExit(main())
