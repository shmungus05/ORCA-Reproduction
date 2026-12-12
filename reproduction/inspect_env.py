"""Inspect local hardware, Python runtime, and installed ORCA dependencies."""

from __future__ import annotations

import ctypes
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def get_ram_gb():
    if platform.system() != "Windows":
        return None, None
    mem = _MEMORYSTATUSEX()
    mem.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
    return round(mem.ullTotalPhys / (1024 ** 3), 2), round(mem.ullAvailPhys / (1024 ** 3), 2)


def get_gpu_info():
    info = {"nvidia_smi_available": False, "torch_cuda_available": False, "device_name": None}
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                text=True,
                stderr=subprocess.STDOUT,
            ).strip()
            info["nvidia_smi_available"] = True
            info["nvidia_smi_output"] = out
        except Exception as exc:
            info["nvidia_smi_error"] = repr(exc)
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["torch_cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["device_name"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info


def main():
    ram_total, ram_avail = get_ram_gb()
    key_pkgs = [
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "torch",
        "matplotlib",
        "ortools",
        "quantile-forest",
    ]
    versions = {}
    for pkg in key_pkgs:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None

    info = {
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "cpu_logical_cores": os.cpu_count(),
        "ram_total_gb": ram_total,
        "ram_avail_gb": ram_avail,
        "gpu": get_gpu_info(),
        "key_packages": versions,
    }

    out_path = Path("environment/hardware_info.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
