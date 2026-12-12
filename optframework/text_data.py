"""Language-modeling data: WikiText-103, tokenised once and served as fixed-length blocks.

WikiText-103 is the standard word-level language-modeling benchmark. We tokenise it once with the
GPT-2 BPE (``tiktoken``) into flat ``uint16`` token files (the nanoGPT layout) and memory-map them,
so each of the hundreds of search runs starts instantly and never re-tokenises. Each dataset item
is ``(index, x, y)`` where ``x`` is a ``block_size`` window of tokens and ``y`` is the same window
shifted by one (next-token targets) -- the same ``(index, input, target)`` triple shape the vision
loaders use, so the trainer and the per-sample-index machinery are reused verbatim.

Perplexity is reported on the full validation/test splits whenever ``max_eval_blocks`` is 0,
which is what every published run used; the search presets set it non-zero to cap evaluation
(see ``config.py``), and the training split can be capped independently
(``max_train_blocks``) to bound the per-run cost of a search while keeping evaluation honest. A
small, fully synthetic :class:`SyntheticTextDataset` (a low-entropy Markov stream) lets the whole
LM stack and its tests run offline with no downloads.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

GPT2_VOCAB = 50257

# Declared LM datasets. ``hf`` is the HuggingFace ``load_dataset`` spec; ``vocab`` the tokenizer
# vocabulary (== num "classes"). ``lm-synthetic`` is offline-only (no ``hf``).
LM_DATASETS = {
    "wikitext103": dict(hf=("Salesforce/wikitext", "wikitext-103-raw-v1"), vocab=GPT2_VOCAB),
    "wikitext2":   dict(hf=("Salesforce/wikitext", "wikitext-2-raw-v1"), vocab=GPT2_VOCAB),
    "lm-synthetic": dict(hf=None, vocab=256),
}


def is_lm_dataset(name: str) -> bool:
    return name in LM_DATASETS


@dataclass
class LMSpec:
    """Minimal spec for an LM dataset (mirrors DatasetSpec's fields used by the trainer/logging)."""
    name: str
    vocab_size: int
    block_size: int


# --------------------------------------------------------------------------------------------
# Tokenisation -> memmapped uint16 token files (built once, then reused by every run)
# --------------------------------------------------------------------------------------------
def _bin_paths(data_root: str, name: str) -> dict:
    d = os.path.join(data_root, name)
    return {sp: os.path.join(d, f"{sp}.bin") for sp in ("train", "validation", "test")} | {"dir": d}


# Hosts the first preparation of a language corpus contacts: the Hugging Face hub (the corpus)
# and the tiktoken GPT-2 BPE files. Pretrained GPT-2 weights also come from the hub.
LM_NETWORK_HOSTS = ("huggingface.co", "us.aws.cdn.hf.co", "openaipublic.blob.core.windows.net")

# Optional pins, read when the corpus is first prepared and when pretrained weights are loaded:
# a Hugging Face revision (commit hash, tag or branch) for the corpus and for the GPT-2 weights.
# The published runs used the revisions current when they were prepared (not recorded at the
# time); every run now records the corpus manifest and the weights' commit (see train.py).
WIKITEXT_REVISION_ENV = "OPTFRAMEWORK_WIKITEXT_REVISION"


def prepare_lm_corpus(name: str, data_root: str = "./data", download: bool = True) -> dict:
    """Ensure the ``{train,validation,test}.bin`` token files exist; build them if missing.

    Returns the path dict. Idempotent and safe to call from every run (it no-ops once built).
    Tokenisation uses the GPT-2 BPE via ``tiktoken``; the corpus text comes from HuggingFace
    ``datasets``. Both are imported lazily so importing this module stays dependency-light.
    With ``download=False`` a missing corpus is an error instead of a download, as for the
    image datasets. Building also writes ``manifest.json`` (:func:`corpus_manifest`).
    """
    if name not in LM_DATASETS or LM_DATASETS[name]["hf"] is None:
        raise KeyError(f"{name!r} has no downloadable corpus (offline/synthetic only)")
    paths = _bin_paths(data_root, name)
    if all(os.path.exists(paths[sp]) for sp in ("train", "validation", "test")):
        return paths
    if not download:
        raise FileNotFoundError(
            f"the {name} corpus is not prepared under {paths['dir']}; pass --download to fetch and "
            f"tokenise it once (it needs network access to {', '.join(LM_NETWORK_HOSTS)})")
    os.makedirs(paths["dir"], exist_ok=True)
    # Keep the large HF download/arrow cache off the quota-limited home directory: default it to a
    # cache beside the tokenised data (same large volume) unless the caller already set HF_HOME.
    os.environ.setdefault("HF_HOME", os.path.abspath(os.path.join(data_root, ".hf_cache")))

    try:
        import tiktoken
        from datasets import load_dataset
    except ImportError as e:
        raise ImportError(f"preparing {name} needs the language-model extras: "
                          f"pip install -r requirements-llm.txt ({e})") from e

    hf_name, hf_config = LM_DATASETS[name]["hf"]
    revision = os.environ.get(WIKITEXT_REVISION_ENV) or None
    try:
        enc = tiktoken.get_encoding("gpt2")
        ds = load_dataset(hf_name, hf_config, **({"revision": revision} if revision else {}))
    except Exception as e:
        raise RuntimeError(
            f"could not download or tokenise {name} ({type(e).__name__}: {e}). The first preparation "
            f"needs network access to {', '.join(LM_NETWORK_HOSTS)}; later runs read the token "
            f"files under {paths['dir']} offline.") from e
    # One end-of-text token terminates each split file; the articles within a split are joined
    # with newlines rather than separated by eot, so a block_size window can span an article
    # boundary. That is uniform across every split, method and optimizer, so it biases no
    # comparison in this study, but it does mean absolute perplexities are not directly
    # comparable to work that inserts a document separator (the manuscript scopes them as
    # indicative for exactly this reason).
    eot = enc.eot_token
    for split in ("train", "validation", "test"):
        text = "\n".join(t for t in ds[split]["text"] if t)
        ids = enc.encode_ordinary(text)
        ids.append(eot)
        arr = np.asarray(ids, dtype=np.uint16)
        tmp = paths[split] + f".tmp.{os.getpid()}"  # pid-unique: two cold-start runs can race
        arr.tofile(tmp)
        os.replace(tmp, paths[split])  # atomic: a half-written file is never observed
    import datasets as _datasets

    source = {"hf_dataset": f"{hf_name}/{hf_config}", "requested_revision": revision,
              "datasets_version": _datasets.__version__, "tiktoken_version": tiktoken.__version__,
              "encoding": "gpt2", "hf_fingerprints": {sp: getattr(ds[sp], "_fingerprint", None)
                                                      for sp in ("train", "validation", "test")}}
    corpus_manifest(name, data_root, source=source)
    return paths


def _sha256_file(path: str) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def corpus_manifest(name: str, data_root: str = "./data", source: dict | None = None) -> dict:
    """The provenance of a prepared corpus: the token count and SHA-256 of each split's token
    file, plus how it was built (``source``: the dataset id, the revision asked for, library
    versions and the Hugging Face fingerprints), cached in ``<corpus>/manifest.json``. The
    hashes identify the exact tokens every run trained and was evaluated on, whatever the hub
    serves later. A corpus prepared before manifests existed gets one with ``source`` unknown;
    the manifest is rewritten if a token file no longer matches it."""
    paths = _bin_paths(data_root, name)
    mpath = os.path.join(paths["dir"], "manifest.json")
    import json

    files = {sp: paths[sp] for sp in ("train", "validation", "test")}
    sizes = {sp: os.path.getsize(p) for sp, p in files.items()}
    if os.path.exists(mpath) and source is None:
        try:
            with open(mpath) as f:
                man = json.load(f)
            if all(man["splits"][sp]["bytes"] == sizes[sp] for sp in files):
                return man
        except Exception:
            pass
    man = {"corpus": name,
           "splits": {sp: {"tokens": sizes[sp] // 2, "bytes": sizes[sp],
                           "sha256": _sha256_file(p)} for sp, p in files.items()},
           "source": source or {"note": "prepared before manifests were recorded; how it was "
                                        "built is unknown, the hashes identify the tokens"}}
    tmp = f"{mpath}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(man, f, indent=2)
    os.replace(tmp, mpath)
    return man


# --------------------------------------------------------------------------------------------
# Block datasets
# --------------------------------------------------------------------------------------------
class LMBlockDataset(Dataset):
    """Non-overlapping ``block_size`` windows over a flat token file (memory-mapped).

    Item ``i`` is ``(i, tokens[i*S : i*S+S], tokens[i*S+1 : i*S+S+1])`` -- input and
    next-token target. ``max_blocks`` caps the number of blocks (e.g. to subsample the training
    split for a search); ``0`` uses them all.
    """

    def __init__(self, bin_path: str, block_size: int, max_blocks: int = 0):
        self.bin_path, self.block_size = bin_path, int(block_size)
        self._data = None  # memmap opened lazily, per-worker (memmaps don't survive forking)
        n_tokens = os.path.getsize(bin_path) // np.dtype(np.uint16).itemsize
        n_blocks = max(0, (n_tokens - 1) // self.block_size)
        self.n_blocks = min(n_blocks, max_blocks) if max_blocks else n_blocks
        if self.n_blocks < 1:
            raise ValueError(f"{bin_path}: too few tokens ({n_tokens}) for block_size {block_size}")

    def _tokens(self):
        if self._data is None:
            self._data = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        return self._data

    def __len__(self):
        return self.n_blocks

    def __getitem__(self, i):
        s = i * self.block_size
        chunk = self._tokens()[s:s + self.block_size + 1].astype(np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return i, x, y


class SyntheticTextDataset(Dataset):
    """A deterministic low-entropy token stream (order-1 Markov chain) for offline tests.

    Each token strongly predicts the next via a fixed random permutation plus a little noise, so a
    tiny language model's perplexity must fall well below the uniform ``vocab`` baseline as it
    learns -- enough to validate the whole LM training path end-to-end without any download.
    """

    def __init__(self, n_blocks, block_size, vocab=256, seed=0, noise=0.05):
        g = torch.Generator().manual_seed(1234)
        self.next_tok = torch.randperm(vocab, generator=g)  # fixed transition map
        gg = torch.Generator().manual_seed(seed)
        n = n_blocks * block_size + 1
        toks = torch.empty(n, dtype=torch.long)
        toks[0] = 0
        for t in range(1, n):
            if torch.rand(1, generator=gg).item() < noise:
                toks[t] = torch.randint(0, vocab, (1,), generator=gg)
            else:
                toks[t] = self.next_tok[toks[t - 1]]
        self.toks, self.block_size, self.n_blocks = toks, block_size, n_blocks

    def __len__(self):
        return self.n_blocks

    def __getitem__(self, i):
        s = i * self.block_size
        chunk = self.toks[s:s + self.block_size + 1]
        return i, chunk[:-1].clone(), chunk[1:].clone()


# --------------------------------------------------------------------------------------------
# Loader factory (returns the same (train, val, test, spec) tuple shape as build_dataloaders)
# --------------------------------------------------------------------------------------------
def build_lm_dataloaders(name, batch_size=8, data_root="./data", block_size=1024,
                         max_train_blocks=0, max_eval_blocks=0, num_workers=0,
                         val_batch_size=None, seed=0, download=True, **_):
    """Build ``(train_loader, val_loader, test_loader, LMSpec)`` for an LM dataset."""
    if name not in LM_DATASETS:
        raise KeyError(f"Unknown LM dataset '{name}'. Available: {sorted(LM_DATASETS)}")
    vocab = LM_DATASETS[name]["vocab"]
    eval_bs = val_batch_size or 2 * batch_size

    def _loader(ds, shuffle, bs):
        return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=num_workers,
                          drop_last=shuffle)

    if LM_DATASETS[name]["hf"] is None:  # offline synthetic stream
        train = SyntheticTextDataset(max_train_blocks or 64, block_size, vocab, seed=seed)
        val = SyntheticTextDataset(max_eval_blocks or 16, block_size, vocab, seed=seed + 1)
        test = SyntheticTextDataset(max_eval_blocks or 16, block_size, vocab, seed=seed + 2)
    else:
        paths = prepare_lm_corpus(name, data_root, download=download)
        train = LMBlockDataset(paths["train"], block_size, max_blocks=max_train_blocks)
        val = LMBlockDataset(paths["validation"], block_size, max_blocks=max_eval_blocks)
        test = LMBlockDataset(paths["test"], block_size, max_blocks=max_eval_blocks)

    spec = LMSpec(name=name, vocab_size=vocab, block_size=block_size)
    return (_loader(train, True, batch_size), _loader(val, False, eval_bs),
            _loader(test, False, eval_bs), spec)
