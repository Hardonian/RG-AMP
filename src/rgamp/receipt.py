"""Canonical JSON provenance receipts (`*.rgamp.json`) with SHA-256 & Ed25519 signing.

Validates against `schemas/rgamp.manifest.schema.json`.
Rejects any tampered byte, wrong public key, invalid algorithm, or missing required field.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import jsonschema
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from rgamp import TARGET_LLAMA_CPP_VERSION, __version__
from rgamp.hardware import scrub_sensitive_structure

SCHEMA_DIR = Path(__file__).resolve().parents[2] / "schemas"
MANIFEST_SCHEMA_PATH = SCHEMA_DIR / "rgamp.manifest.schema.json"


class ReceiptVerificationError(ValueError):
    """Raised when a signed `*.rgamp.json` receipt fails schema, hash, or Ed25519 checks."""


@dataclass(frozen=True)
class KeyPairInfo:
    """Metadata returned by Ed25519 key generation."""

    key_id: str
    private_key_path: str
    public_key_path: str
    public_key_b64: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReceiptVerificationResult:
    """Structured result for successful Ed25519 receipt verification."""

    valid: bool
    key_id: str
    payload_sha256: str
    status: str
    synthetic: bool
    pinned_key_verified: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _canonicalize_value(value: Any) -> Any:
    if isinstance(value, bool) or value is None or isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float cannot be canonicalized: {value!r}")
        rounded = round(value, 8)
        # Normalize -0.0 to 0.0 for deterministic canonical JSON.
        return 0.0 if rounded == 0.0 else rounded
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return {
            str(k): _canonicalize_value(v)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_canonicalize_value(item) for item in value]
    raise TypeError(f"Unsupported type in canonical receipt payload: {type(value).__name__}")


def canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    """Serialize a manifest mapping to canonical UTF-8 JSON bytes (sorted keys, rounded floats)."""
    normalized = _canonicalize_value(payload)
    encoded = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return encoded.encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    """Return lowercase 64-char SHA-256 hex digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file using streaming chunks (safe for multi-GB GGUFs)."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def compute_key_id(public_key: Ed25519PublicKey) -> str:
    """Return deterministic 16-hex-char key ID derived from raw 32-byte Ed25519 public key."""
    raw = public_key.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return sha256_bytes(raw)[:16]


def generate_ed25519_keypair(private_key_path: Path, public_key_path: Path) -> KeyPairInfo:
    """Generate a new Ed25519 keypair in PEM format with restrictive private key permissions."""
    private_key = Ed25519PrivateKey.generate()
    public_key = private_key.public_key()

    priv_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_pem = public_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    raw_pub = public_key.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )

    private_key_path.parent.mkdir(parents=True, exist_ok=True)
    public_key_path.parent.mkdir(parents=True, exist_ok=True)

    private_key_path.write_bytes(priv_pem)
    if os.name != "nt":
        os.chmod(private_key_path, 0o600)
    public_key_path.write_bytes(pub_pem)

    return KeyPairInfo(
        key_id=compute_key_id(public_key),
        private_key_path=str(private_key_path),
        public_key_path=str(public_key_path),
        public_key_b64=base64.b64encode(raw_pub).decode("ascii"),
    )


def _load_manifest_schema() -> dict[str, Any]:
    return json.loads(MANIFEST_SCHEMA_PATH.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def validate_manifest_schema(manifest: Mapping[str, Any]) -> None:
    """Validate manifest dictionary against `schemas/rgamp.manifest.schema.json`."""
    schema = _load_manifest_schema()
    try:
        jsonschema.validate(instance=dict(manifest), schema=schema)
    except jsonschema.ValidationError as exc:
        raise ReceiptVerificationError(f"Receipt schema validation failed: {exc.message}") from exc


def build_unsigned_receipt(
    *,
    base_model_basename: str,
    base_model_sha256: str,
    architecture: str,
    source_dtype: str,
    license_spdx: str,
    corpus_sha256: str,
    imatrix_sha256: str,
    tensor_type_file_sha256: str,
    output_filename: str,
    output_sha256: str,
    output_size_bytes: int,
    profile_name: str,
    target_bpw: float,
    achieved_bpw: float,
    total_bytes: int,
    quantize_argv: Sequence[str],
    tensor_split_layers: Sequence[int] = (),
    solver_status: str = "optimal",
    solver_optimality_gap: float = 0.0,
    solver_time_s: float = 0.0,
    git_commit_sha: str = "0000000",
    llama_cpp_version: str = TARGET_LLAMA_CPP_VERSION,
    llama_cpp_commit_sha: str = "0000000",
    requantized_override: bool = False,
    modified_weights_flags: Sequence[str] = (),
    eval_overlap_checked: bool = True,
    eval_overlap_count: int = 0,
    dkl_probe: bool = True,
    activation_space_feed_used: bool = False,
    exotic_types_used: Sequence[str] = (),
    mmproj_protected: bool = True,
    kv_compression_ref: dict[str, Any] | None = None,
    eval_summary: dict[str, Any] | None = None,
    synthetic: bool = False,
    created_at_utc: str | None = None,
) -> dict[str, Any]:
    """Build a schema-validated, hardware-scrubbed unsigned RG-AMP provenance receipt."""
    status = "degraded" if requantized_override else "phase0-experimental"
    timestamp = created_at_utc or datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    manifest: dict[str, Any] = {
        "schema_version": "1.0.0",
        "tool": "rgamp-gguf",
        "tool_version": __version__,
        "status": status,
        "created_at_utc": timestamp,
        "git_commit_sha": git_commit_sha,
        "synthetic": bool(synthetic),
        "base_model": {
            "path_basename": base_model_basename,
            "sha256": base_model_sha256,
            "architecture": architecture,
            "source_dtype": source_dtype,
            "requantized_override": bool(requantized_override),
            "license_spdx": license_spdx,
            "modified_weights_flags": list(modified_weights_flags),
        },
        "calibration": {
            "corpus_sha256": corpus_sha256,
            "eval_overlap_checked": bool(eval_overlap_checked),
            "eval_overlap_count": int(eval_overlap_count),
            "imatrix_sha256": imatrix_sha256,
            "dkl_probe": bool(dkl_probe),
            "cache_ram_mib": 0,
            "cache_prompt": False,
            "activation_space_feed_used": bool(activation_space_feed_used),
        },
        "llama_cpp": {
            "version": llama_cpp_version,
            "commit_sha": llama_cpp_commit_sha,
            "quantize_argv": [str(arg) for arg in quantize_argv],
            "split_mode": "layer",
            "tensor_split_layers": [int(x) for x in tensor_split_layers],
        },
        "profile": {
            "name": profile_name,
            "target_bpw": round(float(target_bpw), 6),
            "achieved_bpw": round(float(achieved_bpw), 6),
            "total_bytes": int(total_bytes),
            "exotic_types_used": list(exotic_types_used),
            "mmproj_protected": bool(mmproj_protected),
        },
        "solver": {
            "backend": "scipy-highs",
            "status": solver_status,
            "optimality_gap": round(float(solver_optimality_gap), 8),
            "solve_time_s": round(float(solver_time_s), 6),
            "tensor_type_file_sha256": tensor_type_file_sha256,
            "anchored_regex_verified": True,
        },
        "kv_compression_ref": kv_compression_ref,
        "output_artifact": {
            "filename": output_filename,
            "sha256": output_sha256,
            "size_bytes": int(output_size_bytes),
        },
        "eval_summary": eval_summary,
    }
    scrubbed: dict[str, Any] = scrub_sensitive_structure(manifest)
    validate_manifest_schema(scrubbed)
    return scrubbed


def sign_receipt(manifest: Mapping[str, Any], private_key_pem: bytes) -> dict[str, Any]:
    """Sign a canonical manifest dictionary with an Ed25519 PEM private key."""
    unsigned = {k: v for k, v in manifest.items() if k != "signature"}
    validate_manifest_schema(unsigned)

    loaded_key = serialization.load_pem_private_key(private_key_pem, password=None)
    if not isinstance(loaded_key, Ed25519PrivateKey):
        raise ReceiptVerificationError("Signing key must be an Ed25519 private key.")

    pub_key = loaded_key.public_key()
    raw_pub = pub_key.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    payload_bytes = canonical_json_bytes(unsigned)
    payload_digest = sha256_bytes(payload_bytes)
    sig_bytes = loaded_key.sign(payload_bytes)

    signed = dict(_canonicalize_value(unsigned))
    signed["signature"] = {
        "algorithm": "Ed25519",
        "key_id": compute_key_id(pub_key),
        "public_key_b64": base64.b64encode(raw_pub).decode("ascii"),
        "payload_sha256": payload_digest,
        "signature_b64": base64.b64encode(sig_bytes).decode("ascii"),
    }
    validate_manifest_schema(signed)
    return signed


def verify_receipt(
    manifest: Mapping[str, Any],
    *,
    public_key_pem: bytes | None = None,
) -> ReceiptVerificationResult:
    """Verify schema, canonical SHA-256 digest, key pinning, and Ed25519 signature."""
    validate_manifest_schema(manifest)
    sig_block = manifest.get("signature")
    if not isinstance(sig_block, Mapping):
        raise ReceiptVerificationError("Receipt is unsigned (missing required 'signature' block).")

    if sig_block.get("algorithm") != "Ed25519":
        raise ReceiptVerificationError(
            f"Unsupported signature algorithm: {sig_block.get('algorithm')!r}"
        )

    try:
        embedded_pub_raw = base64.b64decode(str(sig_block["public_key_b64"]), validate=True)
        sig_bytes = base64.b64decode(str(sig_block["signature_b64"]), validate=True)
    except Exception as exc:
        raise ReceiptVerificationError(f"Malformed base64 in signature block: {exc}") from exc

    if len(embedded_pub_raw) != 32:
        raise ReceiptVerificationError("Invalid Ed25519 public key length (expected 32 bytes).")
    if len(sig_bytes) != 64:
        raise ReceiptVerificationError("Invalid Ed25519 signature length (expected 64 bytes).")

    embedded_pub = Ed25519PublicKey.from_public_bytes(embedded_pub_raw)
    expected_key_id = compute_key_id(embedded_pub)
    if sig_block.get("key_id") != expected_key_id:
        raise ReceiptVerificationError(
            f"Signature key_id mismatch: got {sig_block.get('key_id')!r}, "
            f"expected {expected_key_id!r}."
        )

    pinned_verified = False
    verify_pub = embedded_pub
    if public_key_pem is not None:
        loaded_pub = serialization.load_pem_public_key(public_key_pem)
        if not isinstance(loaded_pub, Ed25519PublicKey):
            raise ReceiptVerificationError("Pinned verification key must be an Ed25519 public key.")
        pinned_raw = loaded_pub.public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        if pinned_raw != embedded_pub_raw:
            raise ReceiptVerificationError(
                "Receipt public key does not match the pinned verification public key."
            )
        verify_pub = loaded_pub
        pinned_verified = True

    unsigned = {k: v for k, v in manifest.items() if k != "signature"}
    payload_bytes = canonical_json_bytes(unsigned)
    recomputed_sha256 = sha256_bytes(payload_bytes)
    if sig_block.get("payload_sha256") != recomputed_sha256:
        raise ReceiptVerificationError(
            "Receipt payload SHA-256 mismatch (manifest was tampered with after signing)."
        )

    try:
        verify_pub.verify(sig_bytes, payload_bytes)
    except InvalidSignature as exc:
        raise ReceiptVerificationError(
            "Ed25519 cryptographic signature verification failed (tampered payload or wrong key)."
        ) from exc

    return ReceiptVerificationResult(
        valid=True,
        key_id=expected_key_id,
        payload_sha256=recomputed_sha256,
        status=str(manifest["status"]),
        synthetic=bool(manifest.get("synthetic", False)),
        pinned_key_verified=pinned_verified,
    )
