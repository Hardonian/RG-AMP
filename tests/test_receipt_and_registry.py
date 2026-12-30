"""Tests for Ed25519 receipt signing, canonical JSON stability, tamper checks, and registry."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from rgamp.receipt import (
    ReceiptVerificationError,
    build_unsigned_receipt,
    canonical_json_bytes,
    generate_ed25519_keypair,
    sha256_bytes,
    sha256_file,
    sign_receipt,
    verify_receipt,
)
from rgamp.registry import LocalFilesystemRegistry


def _make_synthetic_unsigned_receipt(artifact_path: Path) -> dict[str, Any]:
    artifact_sha = sha256_file(artifact_path)
    return build_unsigned_receipt(
        base_model_basename="SYNTHETIC-base-bf16.gguf",
        base_model_sha256="a" * 64,
        architecture="qwen3moe",
        source_dtype="F16",
        license_spdx="Apache-2.0",
        corpus_sha256="b" * 64,
        imatrix_sha256="c" * 64,
        tensor_type_file_sha256="d" * 64,
        output_filename=artifact_path.name,
        output_sha256=artifact_sha,
        output_size_bytes=artifact_path.stat().st_size,
        profile_name="agentic-precision",
        target_bpw=4.65,
        achieved_bpw=4.6321,
        total_bytes=artifact_path.stat().st_size,
        quantize_argv=["llama-quantize", "--target-scoring", "measured"],
        tensor_split_layers=[12, 18, 10],
        git_commit_sha="4ba4d1f",
        llama_cpp_version="v1.2.0",
        llama_cpp_commit_sha="1234567",
        kv_compression_ref={
            "fork": "TheTom/llama-cpp-turboquant",
            "kernel": "tq3",
            "stock_mainline_supported": False,
            "notes": "External fork reference only; not shipped in stock llama.cpp v1.2.0.",
        },
        synthetic=True,
        created_at_utc="2026-12-29T12:00:00Z",
    )


def test_canonical_json_stability_across_key_order_and_float_rounding() -> None:
    a = {"b": 1.234567891, "a": {"z": -0.0, "y": [1, 2, 3]}}
    b = {"a": {"y": [1, 2, 3], "z": 0.0}, "b": 1.234567894}
    assert canonical_json_bytes(a) == canonical_json_bytes(b)
    assert sha256_bytes(canonical_json_bytes(a)) == sha256_bytes(canonical_json_bytes(b))


def test_ed25519_sign_verify_tamper_and_wrong_key_rejection(tmp_path: Path) -> None:
    artifact = tmp_path / "synthetic_pack.gguf"
    artifact.write_bytes(b"SYNTHETIC-GGUF-PAYLOAD-BYTES")

    priv1 = tmp_path / "k1.priv.pem"
    pub1 = tmp_path / "k1.pub.pem"
    priv2 = tmp_path / "k2.priv.pem"
    pub2 = tmp_path / "k2.pub.pem"
    kp1 = generate_ed25519_keypair(priv1, pub1)
    generate_ed25519_keypair(priv2, pub2)

    unsigned = _make_synthetic_unsigned_receipt(artifact)
    signed = sign_receipt(unsigned, priv1.read_bytes())
    assert signed["signature"]["algorithm"] == "Ed25519"
    assert signed["signature"]["key_id"] == kp1.key_id

    # Valid verification (pinned & unpinned).
    verified = verify_receipt(signed, public_key_pem=pub1.read_bytes())
    assert verified.valid is True
    assert verified.pinned_key_verified is True
    assert verified.key_id == kp1.key_id

    # Wrong pinned public key MUST be rejected.
    with pytest.raises(ReceiptVerificationError, match="does not match"):
        verify_receipt(signed, public_key_pem=pub2.read_bytes())

    # Single-field tamper MUST be rejected.
    tampered = copy.deepcopy(signed)
    tampered["profile"]["achieved_bpw"] = 4.6322
    with pytest.raises(ReceiptVerificationError, match="SHA-256 mismatch"):
        verify_receipt(tampered, public_key_pem=pub1.read_bytes())

    # Signature byte flip MUST be rejected.
    sig_tampered = copy.deepcopy(signed)
    raw_sig = sig_tampered["signature"]["signature_b64"]
    flipped_char = "A" if raw_sig[0] != "A" else "B"
    sig_tampered["signature"]["signature_b64"] = flipped_char + raw_sig[1:]
    with pytest.raises(ReceiptVerificationError):
        verify_receipt(sig_tampered, public_key_pem=pub1.read_bytes())

    # Missing required field MUST fail schema check.
    incomplete = copy.deepcopy(signed)
    del incomplete["calibration"]
    with pytest.raises(ReceiptVerificationError, match="schema validation failed"):
        verify_receipt(incomplete)


def test_degraded_requantize_status_and_local_registry_roundtrip(tmp_path: Path) -> None:
    artifact = tmp_path / "synthetic_degraded.gguf"
    artifact.write_bytes(b"SYNTHETIC-DEGRADED-ARTIFACT")

    priv = tmp_path / "reg.priv.pem"
    pub = tmp_path / "reg.pub.pem"
    generate_ed25519_keypair(priv, pub)

    unsigned = build_unsigned_receipt(
        base_model_basename="SYNTHETIC-prequant.gguf",
        base_model_sha256="1" * 64,
        architecture="qwen3moe",
        source_dtype="Q8_0",
        license_spdx="Apache-2.0",
        corpus_sha256="2" * 64,
        imatrix_sha256="3" * 64,
        tensor_type_file_sha256="4" * 64,
        output_filename=artifact.name,
        output_sha256=sha256_file(artifact),
        output_size_bytes=artifact.stat().st_size,
        profile_name="drop-in-safe",
        target_bpw=4.85,
        achieved_bpw=4.84,
        total_bytes=artifact.stat().st_size,
        quantize_argv=["llama-quantize", "--allow-requantize"],
        requantized_override=True,
        synthetic=True,
    )
    assert unsigned["status"] == "degraded"

    signed = sign_receipt(unsigned, priv.read_bytes())
    receipt_path = tmp_path / "synthetic_degraded.rgamp.json"
    receipt_path.write_text(json.dumps(signed, indent=2), encoding="utf-8")

    reg = LocalFilesystemRegistry(tmp_path / "registry")
    rec = reg.publish("qwen4/phase0-test", artifact, receipt_path, public_key_pem=pub.read_bytes())
    assert rec.artifact_id == "qwen4/phase0-test"
    assert reg.list_artifacts() == ["qwen4/phase0-test"]

    fetch_dir = tmp_path / "fetched"
    fetched = reg.fetch("qwen4/phase0-test", fetch_dir)
    assert Path(fetched.artifact_path).read_bytes() == b"SYNTHETIC-DEGRADED-ARTIFACT"
