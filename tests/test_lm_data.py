"""Offline tests of the real language-model data path -- the token files, the block dataset and
the corpus preparation -- with stand-ins for ``datasets`` and ``tiktoken``, plus the
fetch_kl transform on a synthetic upstream file."""
import os
import sys
import types

import numpy as np
import pytest
import torch

from optframework import fetch_kl
from optframework import text_data as TD


def _bin(path, tokens):
    np.asarray(tokens, dtype=np.uint16).tofile(path)


def test_block_dataset_windows_and_targets(tmp_path):
    p = str(tmp_path / "train.bin")
    _bin(p, range(23))
    ds = TD.LMBlockDataset(p, block_size=5)
    assert len(ds) == 4                                   # (23 - 1) // 5 full windows
    i, x, y = ds[2]
    assert i == 2 and x.tolist() == [10, 11, 12, 13, 14] and y.tolist() == [11, 12, 13, 14, 15]
    assert x.dtype == torch.int64
    assert len(TD.LMBlockDataset(p, block_size=5, max_blocks=3)) == 3
    with pytest.raises(ValueError, match="too few tokens"):
        TD.LMBlockDataset(p, block_size=50)


@pytest.fixture
def fake_hub(monkeypatch):
    """Stand-ins for datasets.load_dataset and tiktoken (characters as tokens)."""
    calls = []

    class Split(dict):
        _fingerprint = "fp"

    def load_dataset(name, config, revision=None):
        calls.append((name, config, revision))
        text = {"train": ["hello world"] * 40, "validation": ["held out"] * 10,
                "test": ["test text"] * 10}
        return {sp: Split(text=t + [""]) for sp, t in text.items()}

    class Enc:
        eot_token = 0

        def encode_ordinary(self, s):
            return [ord(c) for c in s]

    monkeypatch.setitem(sys.modules, "datasets",
                        types.SimpleNamespace(load_dataset=load_dataset, __version__="x.y"))
    monkeypatch.setitem(sys.modules, "tiktoken",
                        types.SimpleNamespace(get_encoding=lambda n: Enc(), __version__="t.v"))
    return calls


def test_prepare_corpus_tokenises_once_and_records_a_manifest(tmp_path, fake_hub, monkeypatch):
    monkeypatch.setenv(TD.WIKITEXT_REVISION_ENV, "abc123")
    paths = TD.prepare_lm_corpus("wikitext103", str(tmp_path))
    train = np.fromfile(paths["train"], dtype=np.uint16)
    assert train[-1] == 0 and train[:11].tolist() == [ord(c) for c in "hello world"]
    assert fake_hub == [("Salesforce/wikitext", "wikitext-103-raw-v1", "abc123")]
    man = TD.corpus_manifest("wikitext103", str(tmp_path))
    assert man["source"]["requested_revision"] == "abc123"
    assert man["source"]["datasets_version"] == "x.y" and man["splits"]["train"]["tokens"] == len(train)
    TD.prepare_lm_corpus("wikitext103", str(tmp_path))     # idempotent: no second download
    assert len(fake_hub) == 1
    tr, va, te, spec = TD.build_lm_dataloaders("wikitext103", batch_size=2, block_size=8,
                                               data_root=str(tmp_path), download=False)
    idx, x, y = next(iter(tr))
    assert x.shape == (2, 8) and torch.equal(x[:, 1:], y[:, :-1])
    assert spec.vocab_size == TD.GPT2_VOCAB


def test_failed_download_names_the_hosts(tmp_path, monkeypatch):
    def broken(*a, **k):
        raise ConnectionError("unreachable")

    monkeypatch.setitem(sys.modules, "datasets",
                        types.SimpleNamespace(load_dataset=broken, __version__="x"))
    monkeypatch.setitem(sys.modules, "tiktoken",
                        types.SimpleNamespace(get_encoding=lambda n: None, __version__="t"))
    with pytest.raises(RuntimeError, match="openaipublic.blob.core.windows.net"):
        TD.prepare_lm_corpus("wikitext103", str(tmp_path))


UPSTREAM = '''import torch

class KLOpt(torch.optim.Optimizer):
    def __init__(self, params, using_klsoap=False, using_clamping=True, using_damping=False,
                 eps=1e-8):
        class_name = "KLShampoo"
        if self.using_klsoap:
            class_name = "KLSOAP"
        if self.using_clamping:
            print("clamping on")
        else:
            print("clamping off")
        if using_damping:
            print("damping on")
            self.damping = eps
        else:
            print("damping off")
            self.damping = 0.0
        print(class_name)

    @torch.compile
    def update_preconditioner(self, grad, state):
        """
        Updates the preconditioner.
        """
        traces = []
        if state['Q'] is None:
            state['Q'] = 1
'''


def test_fetch_kl_transform_applies_the_documented_changes():
    out = fetch_kl.transform(UPSTREAM)
    assert out.startswith(fetch_kl.HEADER_V1)
    body = out[len(fetch_kl.HEADER_V1):]
    assert "@torch.compile" not in body and "print(" not in body and "class_name" not in body
    assert "self.damping = eps if using_damping else 0.0" in body
    assert body.count(fetch_kl.GUARD_V1) == 1
    assert body.index('"""\n' + fetch_kl.GUARD_V1) > body.index("def update_preconditioner")
    current = fetch_kl.prepare(UPSTREAM)
    assert current.startswith(fetch_kl.HEADER) and fetch_kl.GUARD in current
    assert "del state['Q']" in current and fetch_kl.GUARD_V1 not in current
