"""Lazy `gguf-py` (`np.memmap`) model inspector and MoE tensor role classifier.

Supports `Qwen3.6-35B-A3B` and `Qwen4-35B-A3B` tensor families:
- `ffn_gate_inp` (MoE routers)
- shared experts (`*_shexp`)
- routed experts (`*_exps` / indexed experts)
- norms, `token_embd`, `output`
- `mmproj` multimodal projector protection warning
- Qwen4 20B n-gram embedding table (`--ple` host-RAM residency note)
- Qwen4 2B MTP tensors (`--nextn` KV-cache sharing open EPYC verification warning)
"""

from __future__ import annotations

import re
import struct
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import gguf

from rgamp.policy import sanitize_untrusted_metadata

GGUF_MAGIC = b"GGUF"
SUPPORTED_GGUF_VERSION = 3
FULL_PRECISION_DTYPES: frozenset[str] = frozenset({"F32", "F16", "BF16"})

_LAYER_RE = re.compile(r"(?:^|\.)blk\.(\d+)\.")
_EXPERT_INDEX_RE = re.compile(r"\.ffn_(?:gate|up|down)\.(\d+)\.weight$")


class GGUFCompatibilityError(ValueError):
    """Raised when a GGUF file fails magic or version compatibility guards."""


@dataclass(frozen=True)
class TensorDescriptor:
    """Lazy metadata description of a single GGUF tensor (never holds weight bytes)."""

    name: str
    shape: tuple[int, ...]
    n_elements: int
    dtype_name: str
    role: str
    layer_index: int | None = None
    expert_index: int | None = None
    is_protected: bool = False
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["shape"] = list(self.shape)
        data["notes"] = list(self.notes)
        return data


@dataclass(frozen=True)
class ModelInspectionReport:
    """Complete lazy GGUF v3 header + tensor inventory inspection report."""

    path: str
    gguf_version: int
    architecture: str
    model_name: str
    license_spdx: str
    n_layers: int
    n_experts: int
    total_parameters: int
    tensors: tuple[TensorDescriptor, ...]
    source_dtype_summary: dict[str, int]
    is_base_full_precision: bool
    mmproj_detected: bool
    ngram_embd_detected: bool
    mtp_detected: bool
    role_counts: dict[str, int]
    warnings: tuple[str, ...] = ()
    metadata_sanitization_warnings: tuple[str, ...] = ()
    synthetic: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "gguf_version": self.gguf_version,
            "architecture": self.architecture,
            "model_name": self.model_name,
            "license_spdx": self.license_spdx,
            "n_layers": self.n_layers,
            "n_experts": self.n_experts,
            "total_parameters": self.total_parameters,
            "tensor_count": len(self.tensors),
            "source_dtype_summary": dict(self.source_dtype_summary),
            "is_base_full_precision": self.is_base_full_precision,
            "mmproj_detected": self.mmproj_detected,
            "ngram_embd_detected": self.ngram_embd_detected,
            "mtp_detected": self.mtp_detected,
            "role_counts": dict(self.role_counts),
            "warnings": list(self.warnings),
            "metadata_sanitization_warnings": list(self.metadata_sanitization_warnings),
            "synthetic": self.synthetic,
            "tensors": [t.to_dict() for t in self.tensors],
        }


def classify_tensor(
    name: str,
    shape: Sequence[int],
    dtype_name: str,
    *,
    n_layers: int | None = None,
) -> TensorDescriptor:
    """Classify a GGUF tensor name into its RG-AMP architectural role."""
    shape_tuple = tuple(int(dim) for dim in shape)
    n_elements = 1
    for dim in shape_tuple:
        n_elements *= dim
    if not shape_tuple:
        n_elements = 0

    layer_match = _LAYER_RE.search(name)
    layer_idx = int(layer_match.group(1)) if layer_match else None
    expert_match = _EXPERT_INDEX_RE.search(name)
    expert_idx = int(expert_match.group(1)) if expert_match else None

    lower = name.lower()
    notes: list[str] = []
    role = "other"
    protected = False

    if (
        lower.startswith(("mm.", "mmproj.", "v.", "vision.", "audio."))
        or "mmproj" in lower
        or "visual" in lower
    ):
        role = "mmproj"
        protected = True
        notes.append("Multimodal projector tensor: protect at >=F16 to avoid vision/audio drift.")
    elif "ngram" in lower or "per_layer_embd" in lower or "ple_embd" in lower or ".ple." in lower:
        role = "ngram_embd"
        protected = False
        notes.append(
            "Qwen4 n-gram embedding table: verify `--ple` host-RAM residency rather than "
            "consuming scarce GPU VRAM."
        )
    elif "mtp" in lower or "nextn" in lower:
        role = "mtp"
        protected = True
        notes.append(
            "Qwen4 Multi-Token Prediction (MTP) tensor: `--nextn` KV-cache sharing compatibility "
            "is an open EPYC verification item."
        )
    elif "norm" in lower:
        role = "norm"
        protected = True
    elif "ffn_gate_inp" in lower or "router" in lower:
        role = "router"
        protected = True
    elif "shexp" in lower or "shared_expert" in lower:
        role = "shared_expert"
        protected = True
    elif "exps" in lower or expert_idx is not None:
        role = "routed_expert"
    elif lower in {"token_embd.weight", "tok_embeddings.weight"} or lower.startswith("token_embd."):
        role = "token_embd"
        protected = True
    elif lower in {"output.weight", "lm_head.weight"} or lower.startswith("output."):
        role = "output"
        protected = True
    elif any(
        tok in lower
        for tok in (
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_qkv",
            "attn_gate",
            "ssm_in",
            "ssm_a",
            "ssm_conv1d",
            "ssm_dt",
        )
    ):
        if layer_idx is not None and (
            layer_idx == 0 or (n_layers is not None and layer_idx == n_layers - 1)
        ):
            role = "attention_sink"
            protected = True
            notes.append("Boundary attention layer (KVSink candidate, arXiv:2508.04257).")
        else:
            role = "attention_qkv"
    elif any(tok in lower for tok in ("attn_output", "attn_o", "ssm_out")):
        if layer_idx is not None and (
            layer_idx == 0 or (n_layers is not None and layer_idx == n_layers - 1)
        ):
            role = "attention_sink"
            protected = True
            notes.append("Boundary attention output layer (KVSink candidate, arXiv:2508.04257).")
        else:
            role = "attention_out"
    elif any(tok in lower for tok in ("ffn_gate", "ffn_up", "ffn_down")):
        role = "dense_ffn"

    return TensorDescriptor(
        name=name,
        shape=shape_tuple,
        n_elements=n_elements,
        dtype_name=dtype_name.upper(),
        role=role,
        layer_index=layer_idx,
        expert_index=expert_idx,
        is_protected=protected,
        notes=tuple(notes),
    )


def _assess_full_precision(tensors: Sequence[TensorDescriptor]) -> tuple[bool, dict[str, int]]:
    """Determine if source tensors represent a full-precision (BF16/F16/F32) base checkpoint."""
    by_dtype: Counter[str] = Counter()
    total_params = 0
    full_prec_params = 0
    quantized_weight_found = False

    for tensor in tensors:
        by_dtype[tensor.dtype_name] += tensor.n_elements
        total_params += tensor.n_elements
        if tensor.dtype_name in FULL_PRECISION_DTYPES:
            full_prec_params += tensor.n_elements
        elif tensor.role not in {"norm"}:
            quantized_weight_found = True

    if total_params == 0:
        return False, dict(by_dtype)

    is_full = (not quantized_weight_found) and (full_prec_params / total_params >= 0.90)
    return is_full, dict(by_dtype)


def inspect_tensor_specs(
    tensors: Sequence[TensorDescriptor],
    *,
    path: str = "<synthetic>",
    gguf_version: int = SUPPORTED_GGUF_VERSION,
    architecture: str = "qwen3moe",
    model_name: str = "synthetic-model",
    license_spdx: str = "Apache-2.0",
    n_experts: int = 0,
    metadata_warnings: Sequence[str] = (),
    synthetic: bool = False,
) -> ModelInspectionReport:
    """Build a ModelInspectionReport from already-classified TensorDescriptors."""
    layer_indices = [t.layer_index for t in tensors if t.layer_index is not None]
    n_layers = (max(layer_indices) + 1) if layer_indices else 0

    # Re-classify boundary layers with known n_layers if needed.
    final_tensors = tuple(
        classify_tensor(t.name, t.shape, t.dtype_name, n_layers=n_layers) for t in tensors
    )

    is_full, dtype_summary = _assess_full_precision(final_tensors)
    role_counts = dict(Counter(t.role for t in final_tensors))
    total_params = sum(t.n_elements for t in final_tensors)

    mmproj_detected = role_counts.get("mmproj", 0) > 0
    ngram_detected = role_counts.get("ngram_embd", 0) > 0
    mtp_detected = role_counts.get("mtp", 0) > 0

    warnings: list[str] = []
    if not is_full:
        warnings.append(
            "Input checkpoint contains pre-quantized tensors (non-BF16/F16/F32). "
            "Re-quantization compounds quantization loss and is refused by default."
        )
    if mmproj_detected:
        warnings.append(
            "Multimodal projector (`mmproj`) tensors detected: protected at >=F16. "
            "Verify vision/audio tower separation before packing."
        )
    if ngram_detected:
        warnings.append(
            "Qwen4 n-gram / per-layer embedding table detected: check `--ple` host-RAM "
            "residency on EPYC rather than placing on GPU VRAM."
        )
    if mtp_detected:
        warnings.append(
            "Qwen4 MTP (`--nextn`) tensors detected: KV-cache sharing compatibility is an "
            "open EPYC verification item."
        )

    return ModelInspectionReport(
        path=path,
        gguf_version=gguf_version,
        architecture=architecture,
        model_name=model_name,
        license_spdx=license_spdx,
        n_layers=n_layers,
        n_experts=n_experts,
        total_parameters=total_params,
        tensors=final_tensors,
        source_dtype_summary=dtype_summary,
        is_base_full_precision=is_full,
        mmproj_detected=mmproj_detected,
        ngram_embd_detected=ngram_detected,
        mtp_detected=mtp_detected,
        role_counts=role_counts,
        warnings=tuple(warnings),
        metadata_sanitization_warnings=tuple(metadata_warnings),
        synthetic=synthetic,
    )


def _read_gguf_header_magic_and_version(path: Path) -> int:
    """Validate GGUF magic bytes and uint32 little-endian version before memmapping."""
    with path.open("rb") as fh:
        header = fh.read(8)
    if len(header) < 8:
        raise GGUFCompatibilityError(f"File '{path}' is too small to be a valid GGUF file.")
    magic = header[:4]
    if magic != GGUF_MAGIC:
        raise GGUFCompatibilityError(
            f"Invalid GGUF magic {magic!r} in '{path}'; expected {GGUF_MAGIC!r}."
        )
    version = int(struct.unpack("<I", header[4:8])[0])
    if version != SUPPORTED_GGUF_VERSION:
        raise GGUFCompatibilityError(
            f"Unsupported GGUF version {version} in '{path}'; "
            f"RG-AMP requires GGUF v{SUPPORTED_GGUF_VERSION} (llama.cpp v1.2.0)."
        )
    return version


def _extract_kv_string(reader: Any, key: str, default: str) -> tuple[str, list[str]]:
    field_obj = reader.get_field(key)
    if field_obj is None:
        return default, []
    try:
        raw_val = field_obj.contents()
    except Exception:
        return default, []
    if isinstance(raw_val, bytes):
        raw_str = raw_val.decode("utf-8", errors="replace")
    else:
        raw_str = str(raw_val)
    return sanitize_untrusted_metadata(raw_str)


def _extract_kv_int(reader: Any, key: str, default: int = 0) -> int:
    field_obj = reader.get_field(key)
    if field_obj is None:
        return default
    try:
        val = field_obj.contents()
        return int(val)
    except Exception:
        return default


def inspect_gguf_file(path: Path) -> ModelInspectionReport:
    """Lazily inspect a GGUF v3 file via `gguf.GGUFReader` (`np.memmap`).

    Does NOT load weight buffers into host RAM.
    """
    if not path.exists():
        raise FileNotFoundError(f"GGUF file not found: {path}")

    version = _read_gguf_header_magic_and_version(path)
    reader = gguf.GGUFReader(str(path), mode="r")

    meta_warnings: list[str] = []
    architecture, w1 = _extract_kv_string(reader, "general.architecture", "unknown")
    model_name, w2 = _extract_kv_string(reader, "general.name", path.stem)
    license_spdx, w3 = _extract_kv_string(reader, "general.license", "UNKNOWN")
    meta_warnings.extend(w1 + w2 + w3)

    n_layers_meta = _extract_kv_int(reader, f"{architecture}.block_count", 0)
    n_experts = _extract_kv_int(reader, f"{architecture}.expert_count", 0)

    descriptors: list[TensorDescriptor] = []
    for tensor in reader.tensors:
        dtype_name = getattr(tensor.tensor_type, "name", str(tensor.tensor_type))
        shape = tuple(int(d) for d in tensor.shape)
        descriptors.append(
            classify_tensor(
                str(tensor.name),
                shape,
                dtype_name,
                n_layers=n_layers_meta if n_layers_meta > 0 else None,
            )
        )

    synthetic_flag = False
    syn_field = reader.get_field("rgamp.synthetic")
    if syn_field is not None:
        try:
            synthetic_flag = bool(syn_field.contents())
        except Exception:
            synthetic_flag = False

    report = inspect_tensor_specs(
        descriptors,
        path=str(path),
        gguf_version=version,
        architecture=architecture,
        model_name=model_name,
        license_spdx=license_spdx,
        n_experts=n_experts,
        metadata_warnings=meta_warnings,
        synthetic=synthetic_flag,
    )
    return report
