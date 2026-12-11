import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from pydantic import BaseModel


class HardwareInfo(BaseModel):
    system: str
    release: str
    machine: str
    processor: str
    cpu_count: int | None
    memory_bytes: int | None
    python_version: str


def _sysctl(name: str) -> str | None:
    if platform.system() != "Darwin":
        return None
    try:
        completed = subprocess.run(
            ["/usr/sbin/sysctl", "-n", name], capture_output=True, text=True, check=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip() or None


def _memory_bytes() -> int | None:
    darwin_value = _sysctl("hw.memsize")
    if darwin_value is not None:
        return int(darwin_value)
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


def detect_hardware() -> HardwareInfo:
    """Describe the machine so every latency number can be tied to the hardware it ran on."""
    return HardwareInfo(
        system=platform.system(),
        release=platform.release(),
        machine=platform.machine(),
        processor=_sysctl("machdep.cpu.brand_string") or platform.processor(),
        cpu_count=os.cpu_count(),
        memory_bytes=_memory_bytes(),
        python_version=sys.version.split()[0],
    )


def git_output(root: Path, *arguments: str) -> str | None:
    """Output of a read-only Git command, or None when Git or the repository is missing."""
    executable = shutil.which("git")
    if executable is None:
        return None
    try:
        completed = subprocess.run(
            [executable, "-C", str(root), *arguments],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip()
