"""Hardware auto-profiler (`rgamp detect`) with automatic PCI BDF & UUID scrubbing.

Handles mixed NVIDIA hosts (e.g., V100 SM70 HBM2, P40 SM61 __dp4a, RTX 3060 SM86 GDDR6),
CPU/RAM/disk profiling, `<70%` disk discipline checks, and a ROCm detection stub.
Raw PCI BDF addresses (`0000:xx:yy.z`) and GPU UUIDs are never emitted.
"""

from __future__ import annotations

import ctypes
import os
import platform
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Matches full or short PCI Bus-Device-Function strings (e.g., 0000:81:00.0 or 81:00.0).
PCI_BDF_RE = re.compile(r"\b(?:[0-9a-fA-F]{4,8}:)?[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F]\b")
GPU_UUID_RE = re.compile(
    r"\b(?:GPU|MIG)-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b",
    re.IGNORECASE,
)
GENERIC_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)


def scrub_hardware_identifiers(text: str) -> str:
    """Scrub raw PCI BDF addresses and GPU/host UUIDs from any string."""
    scrubbed = GPU_UUID_RE.sub("[REDACTED_GPU_UUID]", text)
    scrubbed = GENERIC_UUID_RE.sub("[REDACTED_UUID]", scrubbed)
    scrubbed = PCI_BDF_RE.sub("[REDACTED_BDF]", scrubbed)
    return scrubbed


def scrub_sensitive_structure(obj: Any) -> Any:
    """Recursively scrub PCI BDFs and UUIDs from nested JSON-serializable structures."""
    if isinstance(obj, str):
        return scrub_hardware_identifiers(obj)
    if isinstance(obj, list):
        return [scrub_sensitive_structure(item) for item in obj]
    if isinstance(obj, tuple):
        return [scrub_sensitive_structure(item) for item in obj]
    if isinstance(obj, dict):
        return {
            scrub_hardware_identifiers(str(k)): scrub_sensitive_structure(v) for k, v in obj.items()
        }
    return obj


@dataclass(frozen=True)
class GpuDevice:
    """Sanitized GPU device telemetry (zero raw PCI BDFs or UUIDs)."""

    index: int
    slot_label: str
    vendor: str
    name: str
    compute_cap: str
    sm_arch: str
    memory_type: str
    memory_total_mib: int
    memory_free_mib: int
    memory_used_mib: int
    driver_version: str | None
    cuda_version: str | None
    cuda_context_overhead_mib: int
    min_free_headroom_mib: int
    usable_vram_mib: int
    features: tuple[str, ...]
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["features"] = list(self.features)
        payload["warnings"] = list(self.warnings)
        return scrub_sensitive_structure(payload)  # type: ignore[no-any-return]


@dataclass(frozen=True)
class DiskInfo:
    """Storage volume usage telemetry for `<70%` disk discipline."""

    path: str
    total_gib: float
    used_gib: float
    free_gib: float
    used_pct: float
    within_safe_headroom: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HostHardwareProfile:
    """Aggregated CPU, RAM, disk, NVIDIA, and ROCm hardware report."""

    os_name: str
    os_release: str
    architecture: str
    cpu_model: str
    cpu_logical_cores: int
    ram_total_gib: float
    ram_available_gib: float
    disk: DiskInfo
    gpus: tuple[GpuDevice, ...]
    rocm: dict[str, Any]
    recommended_split_mode: str = "layer"
    warnings: tuple[str, ...] = ()
    mocked: bool = False

    def to_dict(self) -> dict[str, Any]:
        raw: dict[str, Any] = {
            "os_name": self.os_name,
            "os_release": self.os_release,
            "architecture": self.architecture,
            "cpu_model": self.cpu_model,
            "cpu_logical_cores": self.cpu_logical_cores,
            "ram_total_gib": self.ram_total_gib,
            "ram_available_gib": self.ram_available_gib,
            "disk": self.disk.to_dict(),
            "gpus": [gpu.to_dict() for gpu in self.gpus],
            "rocm": self.rocm,
            "recommended_split_mode": self.recommended_split_mode,
            "warnings": list(self.warnings),
            "mocked": self.mocked,
        }
        return scrub_sensitive_structure(raw)  # type: ignore[no-any-return]


def _classify_nvidia_gpu(
    name: str,
    compute_cap: str,
) -> tuple[str, str, int, int, tuple[str, ...]]:
    """Return (sm_arch, memory_type, cuda_ctx_overhead_mib, min_free_headroom_mib, features)."""
    cap_clean = compute_cap.strip()
    upper_name = name.upper()

    if cap_clean == "6.1" or "P40" in upper_name or "P4" in upper_name:
        return ("sm_61", "GDDR5X", 420, 1024, ("__dp4a", "pascal_int8"))
    if cap_clean == "7.0" or "V100" in upper_name:
        return ("sm_70", "HBM2", 650, 2048, ("fp16_tensor_core", "hbm2", "volta"))
    if cap_clean == "8.6" or "3060" in upper_name or "A40" in upper_name or "3090" in upper_name:
        return ("sm_86", "GDDR6", 550, 1024, ("bf16_tensor_core", "__dp4a", "ampere"))
    if cap_clean == "8.0" or "A100" in upper_name:
        return ("sm_80", "HBM2e", 750, 2048, ("bf16_tensor_core", "tf32", "ampere"))
    if cap_clean == "8.9" or "4090" in upper_name or "L40" in upper_name:
        return ("sm_89", "GDDR6X", 600, 1024, ("fp8_tensor_core", "bf16_tensor_core", "ada"))
    if cap_clean == "9.0" or "H100" in upper_name:
        return ("sm_90", "HBM3", 850, 2048, ("fp8_tensor_core", "bf16_tensor_core", "hopper"))
    if cap_clean == "7.5" or "T4" in upper_name or "2080" in upper_name:
        return ("sm_75", "GDDR6", 450, 1024, ("fp16_tensor_core", "__dp4a", "turing"))

    sm_digits = cap_clean.replace(".", "")
    sm_arch = f"sm_{sm_digits}" if sm_digits.isdigit() else "sm_unknown"
    return (sm_arch, "GDDR", 500, 1024, ("cuda_generic",))


def _parse_int_mib(raw: str) -> int:
    cleaned = raw.strip().lower().replace("mib", "").strip()
    return int(round(float(cleaned)))


def parse_nvidia_smi_csv(
    csv_text: str,
    *,
    driver_version: str | None = None,
    cuda_version: str | None = None,
) -> list[GpuDevice]:
    """Parse `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` output.

    Supported column order:
      index, name, memory.total, memory.free, memory.used [, compute_cap] [, driver_version]
      [, pci.bus_id (discarded/scrubbed)] [, uuid (discarded/scrubbed)]
    """
    devices: list[GpuDevice] = []
    for line_no, raw_line in enumerate(csv_text.splitlines()):
        line = raw_line.strip()
        if not line or line.lower().startswith("index,"):
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 5:
            continue

        idx = int(parts[0])
        name = scrub_hardware_identifiers(parts[1])
        total_mib = _parse_int_mib(parts[2])
        free_mib = _parse_int_mib(parts[3])
        used_mib = _parse_int_mib(parts[4])
        compute_cap = parts[5] if len(parts) > 5 and re.match(r"^\d+\.\d+$", parts[5]) else ""
        row_driver = driver_version
        if (
            len(parts) > 6
            and parts[6]
            and not PCI_BDF_RE.search(parts[6])
            and not GPU_UUID_RE.search(parts[6])
        ):
            row_driver = scrub_hardware_identifiers(parts[6])

        # Any trailing PCI BDF or UUID columns (parts[7:], etc.) are intentionally dropped.
        sm_arch, mem_type, ctx_overhead, min_headroom, features = _classify_nvidia_gpu(
            name, compute_cap
        )
        warnings: list[str] = []
        if sm_arch == "sm_70" and free_mib < 2048:
            warnings.append(
                f"GPU {idx} ({name}) free VRAM {free_mib} MiB < 2048 MiB V100 safety floor."
            )
        if cuda_version and cuda_version.startswith("13.") and sm_arch in {"sm_61", "sm_70"}:
            warnings.append(
                f"CUDA {cuda_version} is unsupported/unsafe on {sm_arch} ({name}); "
                "pin NVIDIA R580 + CUDA 12.6."
            )

        usable_vram = max(0, free_mib - ctx_overhead - min_headroom)
        inferred_cap = {
            "sm_61": "6.1",
            "sm_70": "7.0",
            "sm_86": "8.6",
        }.get(sm_arch, "unknown")
        devices.append(
            GpuDevice(
                index=idx,
                slot_label=f"gpu-{idx}",
                vendor="nvidia",
                name=name,
                compute_cap=compute_cap or inferred_cap,
                sm_arch=sm_arch,
                memory_type=mem_type,
                memory_total_mib=total_mib,
                memory_free_mib=free_mib,
                memory_used_mib=used_mib,
                driver_version=row_driver,
                cuda_version=cuda_version,
                cuda_context_overhead_mib=ctx_overhead,
                min_free_headroom_mib=min_headroom,
                usable_vram_mib=usable_vram,
                features=features,
                warnings=tuple(warnings),
            )
        )
        _ = line_no
    return devices


def _detect_ram_gib() -> tuple[float, float]:
    """Detect total and available host RAM in GiB using stdlib only."""
    if os.name == "nt":

        class _MemoryStatusEx(ctypes.Structure):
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

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        kernel32 = getattr(ctypes, "windll", None)
        if kernel32 is not None and kernel32.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            gib = float(1024**3)
            return (round(status.ullTotalPhys / gib, 2), round(status.ullAvailPhys / gib, 2))
        return (0.0, 0.0)

    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        total_kb = 0
        avail_kb = 0
        for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                total_kb = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail_kb = int(line.split()[1])
        gib_kb = float(1024**2)
        return (round(total_kb / gib_kb, 2), round(avail_kb / gib_kb, 2))

    return (0.0, 0.0)


def inspect_disk_usage(storage_path: Path, max_used_pct: float = 70.0) -> DiskInfo:
    """Measure storage disk usage and verify `<70%` disk headroom discipline."""
    target = storage_path if storage_path.exists() else storage_path.parent
    if not target.exists():
        target = Path.cwd()
    usage = shutil.disk_usage(target)
    gib = float(1024**3)
    used_pct = (usage.used / usage.total * 100.0) if usage.total > 0 else 100.0
    return DiskInfo(
        path=str(target),
        total_gib=round(usage.total / gib, 2),
        used_gib=round(usage.used / gib, 2),
        free_gib=round(usage.free / gib, 2),
        used_pct=round(used_pct, 2),
        within_safe_headroom=used_pct < max_used_pct,
    )


def detect_rocm_gpus() -> dict[str, Any]:
    """Phase 0 ROCm detection stub (reports availability without probing root devices)."""
    rocm_smi = shutil.which("rocm-smi")
    return {
        "available": False,
        "rocm_smi_present": rocm_smi is not None,
        "status": "phase0_stub",
        "gpus": [],
        "note": (
            "ROCm multi-GPU byte/layer profiling is a Phase 0 stub; "
            "NVIDIA CUDA 12.6 + CPU paths are active."
        ),
    }


def _query_live_nvidia_smi() -> tuple[str | None, str | None]:
    """Invoke `nvidia-smi` via argv list (never shell=True) if present on PATH."""
    binary = shutil.which("nvidia-smi")
    if binary is None:
        return None, None
    try:
        csv_proc = subprocess.run(
            [
                binary,
                "--query-gpu=index,name,memory.total,memory.free,memory.used,compute_cap,driver_version",
                "--format=csv,noheader,nounits",
            ],
            shell=False,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if csv_proc.returncode != 0:
            return None, None
        cuda_ver: str | None = None
        hdr_proc = subprocess.run(
            [binary],
            shell=False,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if hdr_proc.returncode == 0:
            match = re.search(r"CUDA Version:\s*([0-9]+\.[0-9]+)", hdr_proc.stdout)
            if match:
                cuda_ver = match.group(1)
        return csv_proc.stdout, cuda_ver
    except (OSError, subprocess.SubprocessError):
        return None, None


def detect_host_hardware(
    *,
    storage_path: Path | None = None,
    nvidia_smi_csv: str | None = None,
    driver_version: str | None = None,
    cuda_version: str | None = None,
    invoke_nvidia_smi: bool = True,
) -> HostHardwareProfile:
    """Detect host CPU, RAM, disk, and GPUs (or parse mocked `nvidia-smi` CSV)."""
    ram_total, ram_avail = _detect_ram_gib()
    disk = inspect_disk_usage(storage_path or Path.cwd())
    warnings: list[str] = []

    if not disk.within_safe_headroom:
        warnings.append(
            f"Storage '{disk.path}' is at {disk.used_pct:.1f}% (>= 70.0% hard safety ceiling)."
        )

    mocked = nvidia_smi_csv is not None
    raw_csv = nvidia_smi_csv
    detected_cuda = cuda_version
    if raw_csv is None and invoke_nvidia_smi:
        raw_csv, live_cuda = _query_live_nvidia_smi()
        if detected_cuda is None:
            detected_cuda = live_cuda

    gpus: list[GpuDevice] = []
    if raw_csv:
        gpus = parse_nvidia_smi_csv(
            raw_csv,
            driver_version=driver_version,
            cuda_version=detected_cuda,
        )
        for gpu in gpus:
            warnings.extend(gpu.warnings)

    if len(gpus) > 1:
        sm_set = {g.sm_arch for g in gpus}
        if len(sm_set) > 1:
            warnings.append(
                f"Heterogeneous multi-GPU host detected ({', '.join(sorted(sm_set))}); "
                "enforce `-sm layer` only (no `--rpc`, no `-sm tensor`)."
            )

    cpu_model = scrub_hardware_identifiers(platform.processor() or platform.machine() or "unknown")
    return HostHardwareProfile(
        os_name=platform.system(),
        os_release=platform.release(),
        architecture=platform.machine(),
        cpu_model=cpu_model,
        cpu_logical_cores=os.cpu_count() or 1,
        ram_total_gib=ram_total,
        ram_available_gib=ram_avail,
        disk=disk,
        gpus=tuple(gpus),
        rocm=detect_rocm_gpus(),
        recommended_split_mode="layer",
        warnings=tuple(warnings),
        mocked=mocked,
    )
