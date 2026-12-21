"""Memory readings for the evaluation report (Linux)."""

from __future__ import annotations

import os
import resource
import shutil
import subprocess
from pathlib import Path


def rss_mb() -> float:
    """Current resident memory of this process."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024
    return 0.0


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def gpu_memory_mb(process_name: str | None = None) -> float | None:
    """GPU memory held by processes whose name contains `process_name`, or by this process.

    None without nvidia-smi.
    """
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return None
    result = subprocess.run(
        [
            nvidia_smi,
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    total = 0.0
    for line in result.stdout.splitlines():
        pid, name, used = (part.strip() for part in line.split(","))
        mine = process_name in name if process_name else int(pid) == os.getpid()
        if mine:
            total += float(used)
    return total
