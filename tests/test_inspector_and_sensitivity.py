"""Tests for lazy GGUF v3 inspection, MoE/Qwen4 roles, contamination guard, and entropy checks."""

from __future__ import annotations

import struct
from pathlib import Path

import gguf
import numpy as np
import pytest

from rgamp.gguf_inspector import (
    GGUFCompatibilityError,
    ModelInspectionReport,
    inspect_gguf_file,
)
from rgamp.policy import check_outlier_injection_sanity
from rgamp.sensitivity import (
    ContaminationError,
    check_corpus_contamination,
    check_corpus_files_contamination,
    compute_expert_coverage_entropy,
    load_imatrix_gguf,
)
from tests.conftest import write_synthetic_moe_gguf


def test_lazy_gguf_inspector_classifies_qwen_moe_mmproj_ngram_mtp(
    synthetic_model_report: ModelInspectionReport,
) -> None:
    report = synthetic_model_report
    assert report.gguf_version == 3
    assert report.is_base_full_precision is True
    assert report.synthetic is True
    assert report.mmproj_detected is True
    assert report.ngram_embd_detected is True
    assert report.mtp_detected is True

    roles = report.role_counts
    assert roles["router"] == report.n_layers
    assert roles["shared_expert"] == report.n_layers * 3
    assert roles["routed_expert"] == report.n_layers * 3
    assert roles["mmproj"] == 1
    assert roles["ngram_embd"] == 1
    assert roles["mtp"] == 1

    joined_warnings = "\n".join(report.warnings)
    assert "mmproj" in joined_warnings
    assert "--ple" in joined_warnings
    assert "--nextn" in joined_warnings


def test_gguf_inspector_rejects_bad_magic_and_old_version(tmp_path: Path) -> None:
    bad_magic = tmp_path / "not_a_gguf.gguf"
    bad_magic.write_bytes(b"NOPE" + struct.pack("<I", 3) + b"\x00" * 32)
    with pytest.raises(GGUFCompatibilityError, match="Invalid GGUF magic"):
        inspect_gguf_file(bad_magic)

    old_ver = tmp_path / "v2.gguf"
    old_ver.write_bytes(b"GGUF" + struct.pack("<I", 2) + b"\x00" * 32)
    with pytest.raises(GGUFCompatibilityError, match="Unsupported GGUF version 2"):
        inspect_gguf_file(old_ver)


def test_gguf_inspector_prompt_injection_firewall_sanitizes_metadata(tmp_path: Path) -> None:
    malicious_path = write_synthetic_moe_gguf(
        tmp_path / "malicious_meta.gguf",
        n_layers=2,
        inject_malicious_metadata=True,
    )
    report = inspect_gguf_file(malicious_path)
    assert "\x00" not in report.model_name
    assert len(report.metadata_sanitization_warnings) >= 1
    assert any("Prompt-injection firewall" in w for w in report.metadata_sanitization_warnings)


def test_gguf_inspector_flags_pre_quantized_checkpoint(tmp_path: Path) -> None:
    q_path = write_synthetic_moe_gguf(
        tmp_path / "prequant_q8.gguf",
        n_layers=2,
        dtype=gguf.GGMLQuantizationType.Q8_0,
    )
    report = inspect_gguf_file(q_path)
    assert report.is_base_full_precision is False
    assert any("pre-quantized" in w for w in report.warnings)


def test_calibration_eval_contamination_guard_rejects_overlap(tmp_path: Path) -> None:
    cal = [
        "Explain attention sink behavior in transformer architectures.",
        "Wave-6 Golden Prompt: Emit strict JSON tool call for get_weather(city='Boston').",
    ]
    eval_prompts = [
        "   wave-6   golden prompt: emit strict json tool call for get_weather(city='boston').  ",
        "Summarize the differences between HBM2 and GDDR6 bandwidth.",
    ]

    with pytest.raises(ContaminationError, match="Benchmark contamination detected"):
        check_corpus_contamination(cal, eval_prompts)

    non_fatal = check_corpus_contamination(cal, eval_prompts, fail_on_overlap=False)
    assert non_fatal.contaminated is True
    assert non_fatal.overlap_count == 1

    cal_file = tmp_path / "cal.txt"
    eval_file = tmp_path / "eval.txt"
    cal_file.write_text(
        "Clean calibration text one.\n\nClean calibration text two.\n", encoding="utf-8"
    )
    eval_file.write_text("Completely disjoint eval prompt.\n", encoding="utf-8")
    clean = check_corpus_files_contamination(cal_file, eval_file)
    assert clean.contaminated is False
    assert clean.overlap_count == 0


def test_expert_coverage_entropy_detects_collapsed_experts() -> None:
    healthy = compute_expert_coverage_entropy({0: [100, 95, 105, 98, 102, 99, 101, 100]})
    assert healthy.healthy is True
    assert healthy.min_normalized_entropy > 0.99

    collapsed = compute_expert_coverage_entropy({0: [1000, 5, 0, 0, 2, 0, 0, 1]})
    assert collapsed.healthy is False
    assert collapsed.min_normalized_entropy < 0.25
    assert 2 in collapsed.layers[0].under_covered_experts
    assert len(collapsed.warnings) == 1


def test_outlier_injection_sanity_hook_flags_adversarial_spike() -> None:
    benign = [1.0 + 0.05 * i for i in range(100)]
    ok_report = check_outlier_injection_sanity(benign)
    assert ok_report.flagged is False

    poisoned = [1.0] * 99 + [1e6]
    bad_report = check_outlier_injection_sanity(poisoned)
    assert bad_report.flagged is True
    assert any("arXiv:2605.15152" in w for w in bad_report.warnings)


def test_load_synthetic_imatrix_gguf(tmp_path: Path) -> None:
    imatrix_path = tmp_path / "synthetic_imatrix.gguf"
    writer = gguf.GGUFWriter(str(imatrix_path), arch="imatrix")
    writer.add_bool("rgamp.synthetic", True)
    writer.add_tensor(
        "blk.0.ffn_gate_exps.weight.in_sum2", np.array([1.2, 1.5, 1.8], dtype=np.float32)
    )
    writer.add_tensor("blk.0.ffn_gate_exps.weight.dkl", np.array([0.04, 0.05], dtype=np.float32))
    writer.add_tensor("blk.0.ffn_gate_exps.weight.counts", np.array([64.0, 64.0], dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    ds = load_imatrix_gguf(imatrix_path)
    assert ds.synthetic is True
    assert ds.source == "dkl_probe_measured"
    assert "blk.0.ffn_gate_exps.weight" in ds.tensors
    assert ds.tensors["blk.0.ffn_gate_exps.weight"].activation_count == pytest.approx(128.0)


def test_load_b13805_dkl_probe_kv_and_skip_nan_stats_tensors(tmp_path: Path) -> None:
    """Verify real llama.cpp b13805 `imatrix.probe.*` KV parsing and `.stats`/`.in_sum` skipping."""
    imatrix_path = tmp_path / "b13805_probed_imatrix.gguf"
    writer = gguf.GGUFWriter(str(imatrix_path), arch="imatrix")
    writer.add_array("imatrix.probe.tensors", ["blk.0.attn_q.weight", "blk.0.ffn_gate.weight"])
    writer.add_array("imatrix.probe.types", ["q2_K", "q2_K"])
    writer.add_array("imatrix.probe.dkl", [0.0038, 0.0019])
    writer.add_array("imatrix.probe.tokens", [256, 256])

    writer.add_tensor("blk.0.attn_q.weight.in_sum2", np.array([1.2, 1.4], dtype=np.float32))
    writer.add_tensor("blk.0.attn_q.weight.counts", np.array([256.0], dtype=np.float32))
    writer.add_tensor("blk.0.attn_q.weight.in_sum", np.array([0.5, 0.6], dtype=np.float32))
    writer.add_tensor(
        "blk.0.attn_q.weight.stats", np.array([1.0, np.nan, np.inf], dtype=np.float32)
    )
    writer.add_tensor("blk.0.ffn_gate.weight.in_sum2", np.array([0.9, 1.1], dtype=np.float32))
    writer.add_tensor("blk.0.ffn_gate.weight.counts", np.array([256.0], dtype=np.float32))
    writer.add_tensor("blk.0.ffn_gate.weight.stats", np.array([np.nan, 0.0], dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    ds = load_imatrix_gguf(imatrix_path)
    assert ds.source == "dkl_probe_measured"
    assert ds.metadata["probe_tensor_count"] == 2
    assert set(ds.tensors.keys()) == {"blk.0.attn_q.weight", "blk.0.ffn_gate.weight"}
    assert ds.tensors["blk.0.attn_q.weight"].base_sensitivity == pytest.approx(0.0038)
    assert ds.tensors["blk.0.attn_q.weight"].dkl_by_type["Q2_K"] == pytest.approx(0.0038)
    assert ds.tensors["blk.0.ffn_gate.weight"].base_sensitivity == pytest.approx(0.0019)
    assert ds.outlier_report.flagged is False
    assert not any("Non-finite" in w for w in ds.outlier_report.warnings)
