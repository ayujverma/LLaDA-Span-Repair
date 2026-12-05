"""Device resolution, precision configuration, and environment/memory reporting."""

from __future__ import annotations

import os
import platform
import resource
import subprocess
import sys
from pathlib import Path

import torch

DTYPES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float64": torch.float64,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


def resolve_device(name: str = "auto", *, strict_fp32: bool = False) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("--device mps requested but MPS is not available")
    device = torch.device(name)
    configure_precision(device, strict_fp32=strict_fp32)
    return device


def configure_precision(device: torch.device, *, strict_fp32: bool = False) -> dict:
    """Configure CUDA precision flags and return a summary dict."""
    if device.type == "cuda" and strict_fp32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    return precision_report(device)


def precision_report(device: torch.device) -> dict:
    out: dict = {"float32_matmul_precision": torch.get_float32_matmul_precision()}
    if device.type == "cuda":
        out.update(
            cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
            sdpa_enabled={
                "flash": torch.backends.cuda.flash_sdp_enabled(),
                "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
                "math": torch.backends.cuda.math_sdp_enabled(),
                "cudnn": torch.backends.cuda.cudnn_sdp_enabled(),
            },
        )
    return out


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def release_cached_memory(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def memory_snapshot(device: torch.device) -> dict:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_bytes = rss if sys.platform == "darwin" else rss * 1024
    out: dict = {"process_peak_rss_gb": round(rss_bytes / 1e9, 3)}
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        out["cuda_allocated_gb"] = round(torch.cuda.memory_allocated(device) / 1e9, 3)
        out["cuda_peak_allocated_gb"] = round(torch.cuda.max_memory_allocated(device) / 1e9, 3)
        out["cuda_reserved_gb"] = round(torch.cuda.memory_reserved(device) / 1e9, 3)
        out["cuda_peak_reserved_gb"] = round(torch.cuda.max_memory_reserved(device) / 1e9, 3)
        out["cuda_device_used_gb"] = round((total - free) / 1e9, 3)
        out["cuda_total_gb"] = round(total / 1e9, 3)
    elif device.type == "mps":
        out["mps_current_allocated_gb"] = round(torch.mps.current_allocated_memory() / 1e9, 3)
        out["mps_driver_allocated_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 3)
    return out


def git_state(repo: Path = Path(".")) -> dict:
    def _run(*args: str) -> str | None:
        r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None

    return {"commit": _run("rev-parse", "HEAD"), "dirty": bool(_run("status", "--porcelain"))}


def _pkg_version(name: str) -> str | None:
    try:
        mod = __import__(name)
        return getattr(mod, "__version__", "unknown")
    except ImportError:
        return None


def environment_report(device: torch.device) -> dict:
    report: dict = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": _pkg_version("numpy"),
        "transformers": _pkg_version("transformers"),
        "peft": _pkg_version("peft"),
        "accelerate": _pkg_version("accelerate"),
        "tokenizers": _pkg_version("tokenizers"),
        "safetensors": _pkg_version("safetensors"),
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
        "git": git_state(),
        "precision": precision_report(device),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "hostname": platform.node(),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        report.update(
            cuda_device=torch.cuda.get_device_name(device),
            cuda_runtime=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
            cuda_capability=f"{props.major}.{props.minor}",
            cuda_total_memory_gb=round(props.total_memory / 1e9, 3),
            cuda_device_count=torch.cuda.device_count(),
            cuda_arch_list=torch.cuda.get_arch_list(),
        )
    return report
