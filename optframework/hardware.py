"""Hardware and resource-usage introspection for reproducible experiment records.

``hardware_info()`` captures the *static* machine description (CPU, GPU, RAM, driver/library
versions). ``resource_usage(device)`` captures a *dynamic* snapshot (system/process memory and,
for CUDA, the per-run peak GPU memory). Both degrade gracefully: any probe that is unavailable
is simply omitted, and neither ever raises.
"""
from __future__ import annotations

import os
import platform

import torch

try:
    import psutil
except Exception:  # psutil is optional; we report less without it
    psutil = None


def _cpu_name() -> str:
    """Best-effort human-readable CPU model (e.g. 'AMD Ryzen 7 5800H'), cross-platform.

    ``platform.processor()`` returns a family/stepping string on Windows and is often empty on
    Linux, so we read the OS's own description where available and fall back gracefully. Never
    raises."""
    system = platform.system()
    try:
        if system == "Windows":
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            try:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
            finally:
                winreg.CloseKey(key)
        if system == "Linux":
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        if system == "Darwin":
            import subprocess

            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                 capture_output=True, text=True)
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def hardware_info() -> dict:
    """Static description of the machine the experiment runs on."""
    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cpu": {"model": _cpu_name(), "logical_cores": os.cpu_count()},
    }
    if psutil is not None:
        try:
            info["cpu"]["physical_cores"] = psutil.cpu_count(logical=False)
            freq = psutil.cpu_freq()
            if freq is not None:
                info["cpu"]["max_freq_mhz"] = round(freq.max, 1)
            info["memory"] = {"total_gb": round(psutil.virtual_memory().total / 1e9, 2)}
        except Exception:
            pass
    if torch.cuda.is_available():
        try:
            info["cuda_version"] = torch.version.cuda
            info["cudnn_version"] = torch.backends.cudnn.version()
            gpus = []
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                gpus.append({
                    "index": i,
                    "name": p.name,
                    "total_memory_gb": round(p.total_memory / 1e9, 2),
                    "compute_capability": f"{p.major}.{p.minor}",
                    "multiprocessors": p.multi_processor_count,
                })
            info["gpu"] = gpus
        except Exception:
            pass
    return info


def _posix_peak_rss_bytes():
    """Peak resident set size of this process from ``getrusage`` (kilobytes on Linux, bytes on
    macOS), or ``None`` where the ``resource`` module does not exist (Windows)."""
    try:
        import resource
        import sys

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak) if sys.platform == "darwin" else int(peak) * 1024
    except Exception:
        return None


def _cuda_index(device) -> int:
    idx = getattr(device, "index", None)
    return idx if idx is not None else torch.cuda.current_device()


def resource_usage(device) -> dict:
    """Dynamic snapshot of memory usage; call at the end of a run to capture peaks."""
    usage = {}
    if psutil is not None:
        try:
            vm = psutil.virtual_memory()
            usage["system_memory_total_gb"] = round(vm.total / 1e9, 2)
            usage["system_memory_used_gb"] = round((vm.total - vm.available) / 1e9, 2)
            usage["system_memory_percent"] = vm.percent
            mem = psutil.Process().memory_info()
            usage["process_rss_gb"] = round(mem.rss / 1e9, 3)
            if hasattr(mem, "peak_wset"):  # Windows: peak working set of this process
                usage["process_peak_rss_gb"] = round(mem.peak_wset / 1e9, 3)
        except Exception:
            pass
    if "process_peak_rss_gb" not in usage:
        peak = _posix_peak_rss_bytes()
        if peak is not None:
            usage["process_peak_rss_gb"] = round(peak / 1e9, 3)
    if getattr(device, "type", "") == "cuda" and torch.cuda.is_available():
        try:
            i = _cuda_index(device)
            usage["gpu_mem_allocated_gb"] = round(torch.cuda.memory_allocated(i) / 1e9, 3)
            usage["gpu_mem_reserved_gb"] = round(torch.cuda.memory_reserved(i) / 1e9, 3)
            usage["gpu_peak_mem_allocated_gb"] = round(torch.cuda.max_memory_allocated(i) / 1e9, 3)
            usage["gpu_peak_mem_reserved_gb"] = round(torch.cuda.max_memory_reserved(i) / 1e9, 3)
            free, total = torch.cuda.mem_get_info(i)
            usage["gpu_mem_used_gb"] = round((total - free) / 1e9, 3)  # device-wide, all processes
            usage["gpu_mem_total_gb"] = round(total / 1e9, 2)
        except Exception:
            pass
    return usage
