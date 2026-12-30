"""Tests for llama.cpp CLI contracts, determinism, disk guards, offline air-gap, and policies."""

from __future__ import annotations

import ast
import socket
import urllib.request
from pathlib import Path

import gguf
import pytest

from rgamp.gguf_inspector import inspect_gguf_file
from rgamp.planner import (
    DeterminismConfigError,
    DiskHeadroomError,
    RequantizationError,
    SplitModeError,
    build_imatrix_plan,
    build_perplexity_plan,
    build_quantize_plan,
    build_server_eval_payload,
    execute_command_plan,
)
from rgamp.policy import (
    OfflineViolationError,
    check_spdx_license,
    enforce_offline_mode,
    get_tracer,
)
from rgamp.profiles import ExoticTypeError
from rgamp.registry import HuggingFaceRegistryStub, OCIRegistryStub, S3RegistryStub
from tests.conftest import write_synthetic_moe_gguf


def test_imatrix_and_perplexity_pin_cache_ram_zero_and_fail_loudly(tmp_path: Path) -> None:
    model = tmp_path / "base.gguf"
    corpus = tmp_path / "cal.txt"
    out = tmp_path / "imatrix.gguf"
    kl_base = tmp_path / "kl_base.dat"

    plan = build_imatrix_plan(
        model_path=model,
        corpus_path=corpus,
        output_path=out,
        tensor_split_layers=[12, 18, 10],
        simulated_disk_used_pct=45.0,
    )
    assert "--dkl-probe" in plan.argv
    assert "--output-format" in plan.argv and "gguf" in plan.argv
    assert "--cache-ram" in plan.argv
    idx = plan.argv.index("--cache-ram")
    assert plan.argv[idx + 1] == "0"
    assert "-sm" in plan.argv and "layer" in plan.argv
    assert "-ts" in plan.argv and "12,18,10" in plan.argv
    assert plan.temp_output is not None and plan.temp_output.endswith(".tmp")

    with pytest.raises(DeterminismConfigError, match="--cache-ram must be 0"):
        build_imatrix_plan(
            model_path=model,
            corpus_path=corpus,
            output_path=out,
            cache_ram_mib=8192,
            simulated_disk_used_pct=45.0,
        )

    with pytest.raises(DeterminismConfigError, match="cache_prompt"):
        build_server_eval_payload("test", cache_prompt=True)

    payload = build_server_eval_payload("Return JSON", seed=42)
    assert payload["cache_prompt"] is False

    ppl_plan = build_perplexity_plan(
        model_path=model,
        eval_corpus_path=corpus,
        kl_divergence_base=kl_base,
        tensor_split_layers=[12, 18, 10],
    )
    assert "--kl-divergence-base" in ppl_plan.argv
    assert (
        "--cache-ram" in ppl_plan.argv
        and ppl_plan.argv[ppl_plan.argv.index("--cache-ram") + 1] == "0"
    )

    with pytest.raises(SplitModeError, match="-sm layer"):
        build_perplexity_plan(
            model_path=model,
            eval_corpus_path=corpus,
            kl_divergence_base=kl_base,
            split_mode="tensor",
        )


def test_quantize_plan_enforces_bf16_guard_disk_guard_and_state_file(tmp_path: Path) -> None:
    bf16_path = write_synthetic_moe_gguf(tmp_path / "base_f16.gguf", n_layers=2)
    bf16_report = inspect_gguf_file(bf16_path)

    prequant_path = write_synthetic_moe_gguf(
        tmp_path / "prequant_q8.gguf",
        n_layers=2,
        dtype=gguf.GGMLQuantizationType.Q8_0,
    )
    prequant_report = inspect_gguf_file(prequant_path)

    imatrix = tmp_path / "im.gguf"
    tt = tmp_path / "types.txt"
    out = tmp_path / "out.gguf"

    # Full-precision base succeeds and includes verified mainline flags.
    plan = build_quantize_plan(
        model_path=bf16_path,
        imatrix_path=imatrix,
        tensor_type_file=tt,
        output_path=out,
        target_bpw=4.65,
        target_size_bytes=12345678,
        model_inspection=bf16_report,
        simulated_disk_used_pct=50.0,
    )
    assert "--imatrix" in plan.argv
    assert "--tensor-type-file" in plan.argv
    assert "--target-bpw" in plan.argv and "4.6500" in plan.argv
    assert "--target-size" in plan.argv and "12345678" in plan.argv
    assert "--target-scoring" in plan.argv and "measured" in plan.argv
    assert "--state-file" in plan.argv
    assert plan.degraded_requantize is False

    # Pre-quantized input refused by default.
    with pytest.raises(RequantizationError, match="Refusing to re-quantize"):
        build_quantize_plan(
            model_path=prequant_path,
            imatrix_path=imatrix,
            tensor_type_file=tt,
            output_path=out,
            model_inspection=prequant_report,
            simulated_disk_used_pct=50.0,
        )

    # Explicit override marks degraded.
    degraded = build_quantize_plan(
        model_path=prequant_path,
        imatrix_path=imatrix,
        tensor_type_file=tt,
        output_path=out,
        model_inspection=prequant_report,
        allow_requantize=True,
        simulated_disk_used_pct=50.0,
    )
    assert degraded.degraded_requantize is True
    assert "--allow-requantize" in degraded.argv

    # Disk >= 70% aborts immediately.
    with pytest.raises(DiskHeadroomError, match="70.0%"):
        build_quantize_plan(
            model_path=bf16_path,
            imatrix_path=imatrix,
            tensor_type_file=tt,
            output_path=out,
            model_inspection=bf16_report,
            simulated_disk_used_pct=70.0,
        )

    # Exotic ggml_type blocked by default.
    with pytest.raises(ExoticTypeError):
        build_quantize_plan(
            model_path=bf16_path,
            imatrix_path=imatrix,
            tensor_type_file=tt,
            output_path=out,
            model_inspection=bf16_report,
            used_ggml_types=["TQ1_0"],
            simulated_disk_used_pct=40.0,
        )

    # Dry-run executes cleanly without touching subprocess.
    dry = execute_command_plan(plan, dry_run=True)
    assert dry.dry_run is True
    assert dry.returncode == 0
    assert dry.atomic_rename_performed is False


def test_offline_air_gap_hard_blocks_network_and_remote_registries(tmp_path: Path) -> None:
    hf = HuggingFaceRegistryStub("https://huggingface.co/org/repo")
    oci = OCIRegistryStub("oci://ghcr.io/org/repo")
    s3 = S3RegistryStub("s3://bucket/prefix")

    with enforce_offline_mode(True):
        with pytest.raises(OfflineViolationError):
            hf.list_artifacts()
        with pytest.raises(OfflineViolationError):
            oci.fetch("m1", tmp_path)
        with pytest.raises(OfflineViolationError):
            s3.list_artifacts()
        with pytest.raises(OfflineViolationError):
            socket.create_connection(("example.com", 443), timeout=1)
        with pytest.raises(OfflineViolationError):
            urllib.request.urlopen("https://example.com")  # noqa: S310
        # No-op tracer stays safe in offline mode.
        tracer = get_tracer("rgamp.test")
        with tracer.start_as_current_span("noop") as span:
            span.set_attribute("k", "v")


def test_spdx_license_guard_and_abliteration_disclosure() -> None:
    ok = check_spdx_license("Apache-2.0", model_identifiers=("Qwen4-35B-A3B",))
    assert ok.allowed is True
    assert ok.modified_weights_tags == []

    ablit = check_spdx_license("Apache-2.0", model_identifiers=("Qwen4-35B-Abliterated-v2",))
    assert ablit.allowed is True
    assert "abliterated" in ablit.modified_weights_tags
    assert any("arXiv:2607.17427" in w for w in ablit.warnings)

    blocked = check_spdx_license("CC-BY-NC-4.0")
    assert blocked.allowed is False
    assert blocked.status == "blocked_restricted"

    overridden = check_spdx_license("CC-BY-NC-4.0", allow_restricted=True)
    assert overridden.allowed is True
    assert overridden.status == "restricted_override"


def test_static_ast_zero_shell_true_no_pickle_no_trust_remote_code() -> None:
    """Audit all src/rgamp/ Python modules for zero shell=True, pickle, or trust_remote_code."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "rgamp"
    py_files = sorted(src_root.rglob("*.py"))
    assert len(py_files) >= 12

    for py_file in py_files:
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "pickle", f"Forbidden pickle import in {py_file}"
            if isinstance(node, ast.ImportFrom) and node.module == "pickle":
                pytest.fail(f"Forbidden pickle import in {py_file}")
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if (
                        kw.arg == "shell"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is True
                    ):
                        pytest.fail(f"Forbidden shell=True in {py_file}:{node.lineno}")
                    if (
                        kw.arg == "trust_remote_code"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is True
                    ):
                        pytest.fail(f"Forbidden trust_remote_code=True in {py_file}:{node.lineno}")
