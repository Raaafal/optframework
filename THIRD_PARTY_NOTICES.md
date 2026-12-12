# Third-Party Notices

The MIT `LICENSE` covers this repository's own code. `optframework/_soap.py` is
vendored, and the SAM/ASAM and SAF/MESA code in `optframework/sam.py` is adapted;
both stay under their upstream licenses. This file also lists where each
sharpness method departs from its paper or from the public implementation it
follows. It and `licenses/` ship with every sdist and wheel.

| Component | Upstream | License | Status |
|---|---|---|---|
| `optframework/_soap.py` | github.com/nikhilvyas/SOAP (`soap.py` at commit a1e5535) | MIT (© 2024 Nikhil Vyas) | vendored with one local change; notice and change in the file header |
| `optframework/_soap.py` (parts, per its upstream header) | PyTorch's AdamW (the passages match GaLore's copy of the Hugging Face Transformers AdamW, Apache-2.0: §C); GaLore's `galore_projector.py` (github.com/jiaweizzhao/GaLore) | BSD-3-Clause (© Facebook, Inc. and the other holders in PyTorch's `LICENSE`); Apache-2.0 | `licenses/PyTorch-LICENSE.txt`, `licenses/Apache-2.0.txt` (§C) |
| `optframework/_kl.py` | github.com/yorkerlin/KL-Methods | **none specified** | **not distributed; fetched by a one-time command (§A)** |
| `optframework/sam.py` (SAM, ASAM, BatchNorm helpers) | github.com/davda54/sam | MIT (© 2021 David Samuel) | adapted; notice below |
| `optframework/sam.py` (Momentum-SAM) | github.com/MarlonBecker/MSAM | **GPL-3.0** | independent re-implementation; no code copied (§B) |
| `optframework/sam.py` (LookSAM) | Liu et al., CVPR 2022 (Algorithm 1) | paper; conventions from MSAM's `optimizer/looksam.py` (**GPL-3.0**) | no code copied (§B) |
| `optframework/sam.py` (SAF, MESA) | github.com/AngusDujw/SAF | Apache-2.0 | adapted; changes in §D; `licenses/Apache-2.0.txt` |

## MIT notice of davda54/sam

The notice of github.com/davda54/sam:

```
MIT License

Copyright (c) 2021 David Samuel

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

`SAM` and `ASAM` in `optframework/sam.py` follow davda54/sam's two-pass step, and
the helpers that freeze BatchNorm statistics follow its
`example/utility/bypass_bn.py`. ASAM perturbs by `rho * w**2 * g / ||w * g||`
over every parameter: Kwon et al.'s element-wise operator `T_w = |w|` without its
additive constant `eta`, also applied to biases and normalization parameters
(Kwon et al. compare both choices for biases and run their remaining experiments
without bias normalization), so a weight that is exactly zero is never perturbed.

davda54/sam is unofficial. The SAM authors' JAX code
(github.com/google-research/sam) differs from it and from this framework in four
ways that affect the update: both passes of a step draw the same dropout masks
(this framework draws a fresh mask per pass); weight decay is an L2 term in the
loss and so enters the perturbation; the perturbation is per device unless
`sync_perturbations` is set; and gradients are clipped at norm 5 by default.
The ASAM authors' code (github.com/SamsungLabs/ASAM) was not compared.

## §A KL-Shampoo / KL-SOAP: unlicensed upstream, fetched by a one-time command

`github.com/yorkerlin/KL-Methods` has no license file in any commit (up to
`3519675`, 7 November 2026), so its `optim/kl_opt.py` is all rights reserved
and is not distributed: `optframework/_kl.py` is git-ignored, absent from
every commit of the published branches `final_code` and
`final_code_main_runs`, and kept out of sdists and wheels (`setup.py`,
`MANIFEST.in`). `python -m optframework.fetch_kl` downloads the file from the
authors' repository at commit `85adeb8` (14 February 2026), checks its
SHA-256, and makes three changes: it removes the `@torch.compile` decorators
and the `print` calls in `__init__`, and adds a guard that skips the
preconditioner update on a non-finite gradient. That result is the file the
supplementary run used, and the main study's, whose records name no code
revision (`study_limitations.md` §2.29); the current file extends the guard to
a non-finite first gradient. Each stage is checksum-verified (`fetch_kl.py`),
and the optimizer registry checks the file before importing it. Without the
fetch, `kl-soap` and `kl-shampoo` raise an explanatory error and their tests
skip. Upstream has since revised the file (October and November 2026: only
two-dimensional tensors, changed defaults, and two constructor arguments that
this framework passes removed); the pin keeps the February revision
(`study_limitations.md` §6.3).

## §B GPL-3.0 (Momentum-SAM), and LookSAM

`github.com/MarlonBecker/MSAM` (commit 780fa4f) is GPL-3.0: code copied from it
could be distributed only under GPL-3.0, not under this repository's MIT
license. No code from it was copied into this repository.

**Momentum-SAM** in `optframework/sam.py` re-implements the published algorithm
(Becker et al.). Its test (`tests/test_method_reference.py`) compares two steps
with updates derived by hand; the sign of its look-ahead was checked against
upstream's `move_back_from_momentumAscent`. A side-by-side comparison of the
`MSAM` and `LookSAM` classes with upstream's `optimizer/msam.py` and
`optimizer/looksam.py` finds no shared line beyond
`if p.grad is not None:` and `else:`, and no longer passage in common.
Beyond generic Python and PyTorch names, `MSAM` shares with `msam.py` only the
class name and the hyperparameter names `rho` and `momentum`; `LookSAM` shares
with `looksam.py` the class name, the hyperparameter names `rho`, `alpha` and
`k`, and davda54/sam's helper name `_grad_norm`. Upstream's classes are
SGD-variant optimizers that keep their state in the optimizer; the framework's
wrap any base optimizer. Differences from upstream Momentum-SAM that matter
when comparing results:

- the perturbation follows the framework's own buffer of raw gradients, decayed
  by Momentum-SAM's searched `momentum`; upstream's SGD `MSAM` perturbs along
  its own momentum buffer, which also folds in its weight decay;
- upstream's `AdamW_MSAM` (`optimizer/adamW_msam.py`) perturbs along AdamW's
  first-moment estimate; with AdamW as the base, the framework's buffer points
  the same way only when `momentum` equals AdamW's `beta1`. With SOAP or the KL
  optimizers as the base, Momentum-SAM is this framework's extension of the
  method (`study_limitations.md` §2.7);
- upstream's training script keeps the weights at the perturbed point between
  steps (moving them there at the start of each epoch and back before
  evaluation) and, except for ViT, ends with a forward-only epoch that
  recomputes the BatchNorm statistics; the framework restores the weights
  within each step;
- upstream accepts only one parameter group.

**LookSAM.** The code repository the LookSAM paper links
(github.com/yong-6/LookSAM) holds only a README. `LookSAM.step` implements its
Algorithm 1 (Liu et al., CVPR 2022) with global norms and, where the
pseudocode leaves details open, the conventions of the unofficial
`optimizer/looksam.py` in MarlonBecker/MSAM:

- the first step ascends, as upstream's does (its counter starts at k; the
  framework's starts at 0, to the same effect); the paper's loop (`for t = 1..T`,
  ascending when `t % k = 0`) would reuse a direction not yet computed on steps
  1 to k-1;
- the orthogonal component g_v is stored at unit global norm and rescaled by
  `alpha * ||g||` on each reuse step, which equals the paper's
  `alpha * (||g|| / ||g_v||) * g_v`;
- the projection onto the clean gradient g uses global inner products, with
  1e-12 added to `||g||^2` (the framework also adds 1e-12 to `||g_v||`).

## §C `_soap.py`: derivation chain

The upstream header kept in `optframework/_soap.py` says that parts of it
modify PyTorch's AdamW and GaLore's `galore_torch/galore_projector.py`. The
AdamW passages (the `correct_bias` option, the "fixed version" weight-decay
comment) match GaLore's `galore_torch/adamw.py`, which is marked as copied from
Hugging Face Transformers (Apache-2.0); PyTorch's `torch/optim/adamw.py` has
neither. `licenses/` holds the texts of both licences.

## §D Apache-2.0 component (SAF / MESA): statement of changes

The trajectory-KL logic of `SAF` and `MESA` in `optframework/sam.py` is adapted
from `SAF_train.py` and `MESA_train.py` of `github.com/AngusDujw/SAF`
(Apache-2.0); the module docstring says so and points here (§4(b)). Changes:

- rewritten as `SharpnessMethod` subclasses that wrap any base optimizer,
  instead of upstream's standalone training scripts; SAF's per-example output
  buffer is indexed through the framework's `IndexedDataset`;
- the KL term starts at `epoch >= kl_start_epoch`, where upstream's gate is
  `epoch > kl_start_epoch`, and upstream's `kl_end_epoch` has no counterpart;
  SAF also never starts before epoch `lookback`, so it never reads a slot not
  yet written;
- MESA's teacher is a deep copy of the model whose parameters and
  floating-point buffers follow an EMA; integer buffers (`num_batches_tracked`)
  are copied, where upstream's timm `ModelEmaV2` averages every entry;
- defaults: SAF temperature 2 (upstream 5), look-back 1 epoch (3) and start
  epoch 1 (5); MESA start epoch 0 (5) and EMA decay 0.999 (upstream's
  `--model-ema-decay` default, 0.9998). The searches (`optframework/search.py`;
  SAF on vision only) include upstream's SAF values, but not MESA's start epoch
  or EMA decay (they reach 2 and 0.9995).

Neither AngusDujw/SAF nor GaLore ships a `NOTICE` file, so §4(d) adds nothing;
`licenses/Apache-2.0.txt` meets §4(a). The only copyright notice in
`SAF_train.py` and `MESA_train.py` is that of timm, on which they are built,
"Hacked together by / Copyright 2020 Ross Wightman
(https://github.com/rwightman)", and upstream's `LICENSE` names "Copyright 2019
Ross Wightman"; both are retained here (§4(c)).
