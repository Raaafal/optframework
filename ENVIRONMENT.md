# Reproduction environment for the published results

Extracted from the `metadata` block of the published run records (every run
JSON logs `torch_version`, `python_version`, `platform`, and hardware facts).
**All 3,377 main-study runs used the same framework, Python, PyTorch, CUDA and cuDNN versions:**

| Component | Recorded value |
|---|---|
| Framework | `optframework` 0.1.0 (the version at the time; this branch's package is 1.0.0) |
| Python | 3.11.11 |
| PyTorch | 2.9.0+cu128 |
| CUDA | 12.8 |
| cuDNN | 9.10.2 (`91002`) |
| OS | Linux kernel 4.18 (EL8 host, two builds), glibc 2.35 (the runs' userland, not EL8's own), x86_64 |

Hardware per study (recorded per run):

| Study | GPU | Host CPU | Runs |
|---|---|---|---|
| Vision headline (`results/headline`) | NVIDIA H100 (1,291) + A100 80GB PCIe (109) | AMD EPYC 9334 / Intel Xeon (Icelake) | 1,400 |
| Vision search, sensitivity and interaction | A100 80GB PCIe (1,543) + H100 (8) | mostly Intel Xeon (Icelake) | 1,551 |
| Language (`results_llm_h100/`, `results_calib/`) | NVIDIA H100 94GB (CC 9.0) | AMD EPYC 9334, 64 cores, 811 GB RAM | 361 |
| Language SGD rerun (`results_llm_h100/`) | A100 80GB PCIe (CC 8.0) | Intel Xeon (Icelake), 42 cores, 79 GB RAM | 65 |

Memory sizes in the records are in units of 10^9 bytes. The GPU memory a record gives
(`total_memory_gb`) is the device total that CUDA reports, not memory the run allocated: 99.95 for
the H100 94GB (93.1 GiB) and 85.09 for the A100 80GB (79.2 GiB).

Totals across the runs the study counts: 3,377 runs (1,660 on H100, 1,717 on A100), about 1,498
run-hours and 1.0x10^20 logged training FLOPs (the models' arithmetic only). The 1,690 headline
runs are 1,400 vision + 290 language. The runs outside these totals recorded the same versions.
They are the 60 language SGD runs that the rerun superseded (H100, 35 run-hours; kept under
`results_llm_h100/superseded/`), the three A100 anchor runs of `run_anchor.py` (`results_anchor/`),
which repeat committed H100 runs (`study_limitations.md` §2.21), and the 18 larger-radius language
runs of `run_rho_tuned.py` (`results_rho_tuned/`; on the hardware of the language row, 18.5
run-hours; `study_limitations.md` §2.22).

## The supplementary vision run

The supplementary vision run (`results_supplementary/`) recorded the same software (Python
3.11.11, PyTorch 2.9.0+cu128, CUDA 12.8) and ran on one node with four NVIDIA H100 94GB GPUs
(CC 9.0) and an AMD EPYC 9334 host (64 cores, 811 GB RAM). Its 4,970 run records
are the 4,930 runs of the study and 40 two-epoch check runs (`preflight/`). Unlike the main
study's records, these also log the exact library versions (numpy 1.26.4, scipy 1.12.0, pandas
2.0.3, matplotlib 3.8.3, torchvision 0.24.0, transformers 4.57.6, datasets 4.8.4, tiktoken
0.12.0, psutil 7.2.2). They are not in the totals above.

## Pinned versions now

The cluster environment above was not frozen at the time, so its full package
list cannot be recovered. The `requirements.txt` the runs used gave lower bounds
only (e.g. `numpy>=1.24`), which do not fix the versions installed. Two things
replace that:

- `requirements-lock.txt` pins the exact versions of the environment (CPython 3.13,
  Linux x86_64) in which the full test suite passed, every table and figure was
  regenerated from the committed run records, and all 289 claims of
  `paper/verify_claims.py` reproduce. It is the reference environment for the analysis;
  it is not the training environment above.
- Every new run records, in its metadata, the versions of numpy, scipy, pandas,
  torchvision, transformers, datasets, tiktoken, matplotlib and psutil, as far as
  installed (`library_versions`), the code it ran (`code_version`: git commit,
  dirty flag and a SHA-256 of the package sources), and for the language
  benchmark the corpus manifest (token counts and SHA-256 of each split's token
  file) and the Hugging Face commit of the pretrained weights
  (`study_limitations.md` §5 names a limit of `code_version`'s commit and one of
  the corpus checksum). `OPTFRAMEWORK_WIKITEXT_REVISION` and
  `OPTFRAMEWORK_GPT2_REVISION` pin the corpus and the weights to a hub revision;
  the published runs used the revisions current when they ran, which were not
  recorded.
