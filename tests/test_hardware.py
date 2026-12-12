"""Tests for hardware / resource-usage logging."""
import torch

from optframework.hardware import hardware_info, resource_usage


def test_hardware_info_has_core_fields():
    info = hardware_info()
    assert "platform" in info and "torch_version" in info
    assert "cuda_available" in info
    assert info["cpu"]["logical_cores"] >= 1


def test_hardware_info_reports_cpu_model():
    """A human-readable CPU model name must be captured for the paper's hardware table."""
    info = hardware_info()
    assert isinstance(info["cpu"]["model"], str)
    assert info["cpu"]["model"]  # non-empty


def test_hardware_info_reports_memory():
    info = hardware_info()
    # psutil is a dependency, so total system memory must be reported
    assert "memory" in info
    assert info["memory"]["total_gb"] > 0


def test_hardware_info_reports_gpu_when_available():
    info = hardware_info()
    if torch.cuda.is_available():
        assert "gpu" in info and len(info["gpu"]) >= 1
        assert info["gpu"][0]["total_memory_gb"] > 0
        assert "name" in info["gpu"][0]
        assert "cuda_version" in info


def test_resource_usage_cpu_reports_process_and_system_memory():
    usage = resource_usage(torch.device("cpu"))
    assert usage["process_rss_gb"] > 0
    assert usage["system_memory_used_gb"] > 0
    assert 0 <= usage["system_memory_percent"] <= 100


def test_resource_usage_gpu_reports_memory_when_available():
    if torch.cuda.is_available():
        usage = resource_usage(torch.device("cuda"))
        for key in ["gpu_mem_allocated_gb", "gpu_peak_mem_allocated_gb",
                    "gpu_mem_used_gb", "gpu_mem_total_gb"]:
            assert key in usage
        assert usage["gpu_mem_total_gb"] > 0


def test_resource_usage_is_robust_to_unknown_device():
    # should never raise, even for a cpu device with no cuda involvement
    usage = resource_usage(torch.device("cpu"))
    assert isinstance(usage, dict)


def test_metadata_includes_hardware_and_usage(tmp_path):
    from optframework.config import ExperimentConfig
    from optframework.train import run_experiment

    cfg = ExperimentConfig(sam="erm", optimizer="adamw", model="mlp", dataset="synthetic",
                           seed=0, epochs=1, batch_size=32, device="cpu", num_workers=0,
                           augment=False, out_dir=str(tmp_path), data_root=str(tmp_path),
                           optimizer_hparams={"lr": 0.05})
    md = run_experiment(cfg)["metadata"]
    assert "hardware" in md and "resource_usage" in md
    assert md["hardware"]["cpu"]["logical_cores"] >= 1
    assert md["resource_usage"]["process_rss_gb"] > 0


def test_index_row_includes_hardware_fields(tmp_path):
    import json
    import os
    from optframework.config import ExperimentConfig
    from optframework.train import run_experiment

    cfg = ExperimentConfig(sam="erm", optimizer="adamw", model="mlp", dataset="synthetic",
                           seed=0, epochs=1, batch_size=32, device="cpu", num_workers=0,
                           augment=False, out_dir=str(tmp_path), data_root=str(tmp_path),
                           optimizer_hparams={"lr": 0.05})
    run_experiment(cfg)
    row = [json.loads(l) for l in open(os.path.join(str(tmp_path), "index.jsonl"))][-1]
    assert "process_rss_gb" in row and "system_memory_used_gb" in row
