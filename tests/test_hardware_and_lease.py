"""Tests for hardware detection, BDF/UUID scrubbing, and portable advisory GPU leases."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rgamp.gpu_lease import GpuLease, GpuLeaseBusyError, resolve_lease_dir
from rgamp.hardware import (
    PCI_BDF_RE,
    detect_host_hardware,
    parse_nvidia_smi_csv,
    scrub_hardware_identifiers,
)
from tests.conftest import MOCK_EPYC_NVIDIA_SMI_CSV


def test_parse_mixed_epyc_nvidia_smi_and_scrub_bdfs_uuids() -> None:
    hw = detect_host_hardware(
        nvidia_smi_csv=MOCK_EPYC_NVIDIA_SMI_CSV,
        cuda_version="12.6",
        invoke_nvidia_smi=False,
    )
    assert hw.mocked is True
    assert len(hw.gpus) == 3

    v100, p40, rtx3060 = hw.gpus
    assert v100.sm_arch == "sm_70"
    assert v100.memory_type == "HBM2"
    assert v100.min_free_headroom_mib == 2048

    assert p40.sm_arch == "sm_61"
    assert "__dp4a" in p40.features

    assert rtx3060.sm_arch == "sm_86"
    assert rtx3060.memory_type == "GDDR6"

    # Serialize full JSON and verify ZERO raw PCI BDFs or GPU UUIDs leak anywhere.
    serialized = json.dumps(hw.to_dict())
    assert "81:00.0" not in serialized
    assert "04:00.0" not in serialized
    assert "42:00.0" not in serialized
    assert "GPU-11111111" not in serialized
    assert "GPU-aaaaaaaa" not in serialized
    assert PCI_BDF_RE.search(serialized) is None
    assert hw.rocm["status"] == "phase0_stub"
    assert hw.recommended_split_mode == "layer"


def test_hardware_warns_on_v100_low_vram_and_cuda13() -> None:
    low_vram_csv = "0, Tesla V100-SXM2-16GB, 16384, 1500, 14884, 7.0, 580.65.06, 0000:81:00.0"
    gpus = parse_nvidia_smi_csv(low_vram_csv, cuda_version="13.0")
    assert len(gpus) == 1
    joined = " ".join(gpus[0].warnings)
    assert "2048 MiB" in joined
    assert "CUDA 13.0" in joined


def test_scrub_hardware_identifiers_masks_bdfs_and_uuids() -> None:
    raw = "Device 0000:81:00.0 uuid GPU-12345678-1234-1234-1234-1234567890ab slot 04:00.0"
    scrubbed = scrub_hardware_identifiers(raw)
    assert "81:00.0" not in scrubbed
    assert "04:00.0" not in scrubbed
    assert "12345678-1234" not in scrubbed
    assert "[REDACTED_BDF]" in scrubbed
    assert "[REDACTED_GPU_UUID]" in scrubbed


def test_gpu_lease_portable_dir_and_contention(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    resolved = resolve_lease_dir()
    assert str(tmp_path) in str(resolved)

    # Unset TMPDIR -> must resolve to ~/.cache/ai-standards/tmp (never hardcoded /tmp).
    monkeypatch.delenv("TMPDIR", raising=False)
    fallback = resolve_lease_dir()
    assert ".cache" in fallback.parts and "ai-standards" in fallback.parts

    # Test advisory lock acquisition, contention rejection, and clean release.
    lease1 = GpuLease(gpu_indices=(0, 1), holder="worker-1", base_dir=tmp_path)
    lease2 = GpuLease(gpu_indices=(0, 1), holder="worker-2", timeout_seconds=0.0, base_dir=tmp_path)

    with lease1 as meta:
        assert meta.gpu_indices == (0, 1)
        assert lease1.meta_path.exists()
        with pytest.raises(GpuLeaseBusyError):
            lease2.acquire()

    # After release, second lease succeeds cleanly.
    with lease2 as meta2:
        assert meta2.holder == "worker-2"
