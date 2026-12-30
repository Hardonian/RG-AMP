"""Canonical imatrix / `--dkl-probe` sensitivity parser, contamination guard, and entropy check.

References:
- arXiv:2612.40417v1: Benchmark contamination / Goodharting prevention.
- arXiv:2605.15152: Adversarial outlier injection sanity screening.
- arXiv:2506.13329v3: EAQuant expert-aware sensitivity modeling.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import gguf
import numpy as np

from rgamp.policy import OutlierSanityReport, check_outlier_injection_sanity
from rgamp.profiles import GGML_TYPES


class ContaminationError(ValueError):
    """Raised when calibration data overlaps with evaluation prompt hashes."""


def normalize_prompt_text(text: str) -> str:
    """Normalize whitespace and casing for deterministic prompt contamination hashing."""
    return re.sub(r"\s+", " ", text.strip()).lower()


def hash_prompt_text(text: str) -> str:
    """Compute SHA-256 hex digest of a normalized prompt/chunk string."""
    normalized = normalize_prompt_text(text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ContaminationReport:
    """Calibration vs. evaluation SHA-256 prompt overlap report."""

    calibration_count: int
    eval_count: int
    overlap_count: int
    contaminated: bool
    overlapping_hash_prefixes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["overlapping_hash_prefixes"] = list(self.overlapping_hash_prefixes)
        return payload


def check_corpus_contamination(
    calibration_texts: Sequence[str],
    eval_texts: Sequence[str],
    *,
    fail_on_overlap: bool = True,
) -> ContaminationReport:
    """Detect SHA-256 overlap between calibration texts and golden eval prompts.

    Reference: arXiv:2612.40417v1 (benchmark contamination / Goodharting).
    """
    cal_hashes = {hash_prompt_text(t) for t in calibration_texts if t.strip()}
    eval_hashes = {hash_prompt_text(t) for t in eval_texts if t.strip()}
    overlaps = sorted(cal_hashes.intersection(eval_hashes))
    report = ContaminationReport(
        calibration_count=len(cal_hashes),
        eval_count=len(eval_hashes),
        overlap_count=len(overlaps),
        contaminated=len(overlaps) > 0,
        overlapping_hash_prefixes=tuple(h[:16] for h in overlaps[:20]),
    )
    if report.contaminated and fail_on_overlap:
        raise ContaminationError(
            f"Benchmark contamination detected (arXiv:2612.40417v1): {report.overlap_count} "
            f"eval prompt hash(es) overlap with calibration corpus "
            f"(prefixes: {list(report.overlapping_hash_prefixes)})."
        )
    return report


def split_corpus_records(text: str) -> list[str]:
    """Split a text corpus into non-empty prompt/paragraph records."""
    if "\n\n" in text:
        blocks = [blk.strip() for blk in text.split("\n\n") if blk.strip()]
    else:
        blocks = [line.strip() for line in text.splitlines() if line.strip()]
    return blocks


def check_corpus_files_contamination(
    calibration_path: Path,
    eval_path: Path,
    *,
    fail_on_overlap: bool = True,
) -> ContaminationReport:
    """Load calibration and eval prompt files (txt or jsonl) and verify zero hash overlap."""
    cal_records = _load_text_records(calibration_path)
    eval_records = _load_text_records(eval_path)
    return check_corpus_contamination(cal_records, eval_records, fail_on_overlap=fail_on_overlap)


def _load_text_records(path: Path) -> list[str]:
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        records: list[str] = []
        for line in raw.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if isinstance(item, dict):
                prompt = str(item.get("prompt") or item.get("text") or item.get("content") or "")
                if prompt.strip():
                    records.append(prompt)
            elif isinstance(item, str) and item.strip():
                records.append(item)
        return records
    if path.suffix.lower() == ".json":
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(x.get("prompt", x) if isinstance(x, dict) else x) for x in parsed]
    return split_corpus_records(raw)


@dataclass(frozen=True)
class LayerEntropySummary:
    """Per-layer MoE expert activation coverage entropy summary."""

    layer_index: int
    n_experts: int
    total_activations: float
    normalized_entropy: float
    under_covered_experts: tuple[int, ...]
    warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["under_covered_experts"] = list(self.under_covered_experts)
        return payload


@dataclass(frozen=True)
class ExpertCoverageReport:
    """Aggregated expert activation coverage entropy report across MoE layers."""

    layers: tuple[LayerEntropySummary, ...]
    min_normalized_entropy: float
    mean_normalized_entropy: float
    healthy: bool
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "layers": [layer.to_dict() for layer in self.layers],
            "min_normalized_entropy": self.min_normalized_entropy,
            "mean_normalized_entropy": self.mean_normalized_entropy,
            "healthy": self.healthy,
            "warnings": list(self.warnings),
        }


def compute_expert_coverage_entropy(
    layer_expert_counts: Mapping[int, Sequence[int | float]],
    *,
    min_tokens_per_expert: int = 16,
    min_normalized_entropy: float = 0.70,
) -> ExpertCoverageReport:
    """Compute normalized Shannon entropy H / log(E) per MoE layer to detect cold experts."""
    if not layer_expert_counts:
        return ExpertCoverageReport(
            layers=(),
            min_normalized_entropy=1.0,
            mean_normalized_entropy=1.0,
            healthy=True,
            warnings=(),
        )

    summaries: list[LayerEntropySummary] = []
    warnings: list[str] = []

    for layer_idx in sorted(layer_expert_counts):
        counts = np.asarray(layer_expert_counts[layer_idx], dtype=np.float64)
        n_experts = int(counts.size)
        total = float(np.sum(np.maximum(counts, 0.0)))
        under_covered = tuple(
            int(i) for i, val in enumerate(counts) if float(val) < float(min_tokens_per_expert)
        )
        if n_experts <= 1 or total <= 0.0:
            norm_h = 0.0
        else:
            probs = np.maximum(counts, 0.0) / total
            nonzero = probs[probs > 0.0]
            entropy = float(-np.sum(nonzero * np.log(nonzero)))
            norm_h = entropy / math.log(n_experts)

        layer_warn: str | None = None
        if norm_h < min_normalized_entropy or under_covered:
            layer_warn = (
                f"Layer {layer_idx}: normalized expert coverage entropy={norm_h:.3f} "
                f"(threshold {min_normalized_entropy:.2f}), "
                f"under-covered experts (<{min_tokens_per_expert} tokens): {list(under_covered)}."
            )
            warnings.append(layer_warn)

        summaries.append(
            LayerEntropySummary(
                layer_index=layer_idx,
                n_experts=n_experts,
                total_activations=round(total, 3),
                normalized_entropy=round(norm_h, 6),
                under_covered_experts=under_covered,
                warning=layer_warn,
            )
        )

    entropies = [s.normalized_entropy for s in summaries]
    min_h = min(entropies)
    mean_h = sum(entropies) / len(entropies)
    return ExpertCoverageReport(
        layers=tuple(summaries),
        min_normalized_entropy=round(min_h, 6),
        mean_normalized_entropy=round(mean_h, 6),
        healthy=len(warnings) == 0,
        warnings=tuple(warnings),
    )


@dataclass(frozen=True)
class TensorSensitivity:
    """Per-tensor sensitivity scores from `--dkl-probe` or imatrix statistics."""

    tensor_name: str
    base_sensitivity: float
    dkl_by_type: dict[str, float] = field(default_factory=dict)
    activation_count: float = 0.0

    def cost_for_type(self, ggml_type: str) -> float:
        """Return exact measured D_KL cost when available, else deterministic analytical proxy."""
        if ggml_type in self.dkl_by_type:
            return float(self.dkl_by_type[ggml_type])
        spec = GGML_TYPES.get(ggml_type)
        if spec is None:
            raise KeyError(f"Unknown ggml_type '{ggml_type}'")
        if spec.bpw >= 16.0:
            return 0.0
        # Smooth, monotonically decreasing quantization distortion proxy in bpw.
        distortion_factor = math.pow(2.0, -0.85 * (spec.bpw - 1.5))
        return round(self.base_sensitivity * distortion_factor, 10)


@dataclass(frozen=True)
class SensitivityDataset:
    """Parsed canonical imatrix / `--dkl-probe` sensitivity dataset."""

    source: str
    synthetic: bool
    tensors: dict[str, TensorSensitivity]
    layer_expert_counts: dict[int, tuple[float, ...]]
    coverage_report: ExpertCoverageReport
    outlier_report: OutlierSanityReport
    metadata: dict[str, Any] = field(default_factory=dict)

    def cost_for_tensor(self, tensor_name: str, ggml_type: str, default_base: float = 1.0) -> float:
        entry = self.tensors.get(tensor_name)
        if entry is None:
            entry = TensorSensitivity(tensor_name=tensor_name, base_sensitivity=default_base)
        return entry.cost_for_type(ggml_type)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "synthetic": self.synthetic,
            "tensor_count": len(self.tensors),
            "coverage_report": self.coverage_report.to_dict(),
            "outlier_report": self.outlier_report.to_dict(),
            "metadata": dict(self.metadata),
        }


def load_sensitivity_json(path: Path) -> SensitivityDataset:
    """Load canonical RG-AMP JSON sensitivity file (measured `--dkl-probe` or synthetic)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    source = str(raw.get("source", "dkl_probe_measured"))
    synthetic = bool(raw.get("synthetic", False))

    tensors: dict[str, TensorSensitivity] = {}
    all_base_values: list[float] = []
    for name, payload in raw.get("tensors", {}).items():
        if isinstance(payload, (int, float)):
            base = float(payload)
            dkl_map: dict[str, float] = {}
            count = 0.0
        else:
            base = float(payload.get("base_sensitivity", payload.get("importance", 1.0)))
            dkl_map = {str(k): float(v) for k, v in payload.get("dkl_by_type", {}).items()}
            count = float(payload.get("activation_count", 0.0))
        tensors[str(name)] = TensorSensitivity(
            tensor_name=str(name),
            base_sensitivity=base,
            dkl_by_type=dkl_map,
            activation_count=count,
        )
        all_base_values.append(base)

    raw_counts = raw.get("layer_expert_counts", {})
    layer_counts: dict[int, tuple[float, ...]] = {
        int(layer): tuple(float(v) for v in vals) for layer, vals in raw_counts.items()
    }
    coverage = compute_expert_coverage_entropy(layer_counts)
    outlier = check_outlier_injection_sanity(all_base_values)
    metadata = dict(raw.get("metadata", {}))

    return SensitivityDataset(
        source=source,
        synthetic=synthetic,
        tensors=tensors,
        layer_expert_counts=layer_counts,
        coverage_report=coverage,
        outlier_report=outlier,
        metadata=metadata,
    )


def load_imatrix_gguf(path: Path) -> SensitivityDataset:
    """Parse stock `llama-imatrix --dkl-probe --output-format gguf` files via `gguf-py`."""
    reader = gguf.GGUFReader(str(path), mode="r")
    in_sum2_map: dict[str, float] = {}
    counts_map: dict[str, float] = {}
    dkl_map: dict[str, float] = {}
    dkl_by_type_map: dict[str, dict[str, float]] = {}
    layer_expert_counts: dict[int, tuple[float, ...]] = {}

    # Parse upstream llama.cpp b13753+ `--dkl-probe` GGUF KV arrays when present.
    probe_tensors_f = reader.get_field("imatrix.probe.tensors")
    probe_types_f = reader.get_field("imatrix.probe.types")
    probe_dkl_f = reader.get_field("imatrix.probe.dkl")
    probe_tokens_f = reader.get_field("imatrix.probe.tokens")
    if probe_tensors_f is not None and probe_dkl_f is not None:
        try:
            p_tensors = [str(x) for x in probe_tensors_f.contents()]
            p_dkl = [float(x) for x in probe_dkl_f.contents()]
            p_types = (
                [str(x).upper() for x in probe_types_f.contents()]
                if probe_types_f is not None
                else [""] * len(p_tensors)
            )
            p_tokens = (
                [float(x) for x in probe_tokens_f.contents()]
                if probe_tokens_f is not None
                else [0.0] * len(p_tensors)
            )
            for tname, ptype, dval, ptok in zip(p_tensors, p_types, p_dkl, p_tokens, strict=False):
                val = max(0.0, float(dval))
                if tname not in dkl_map or val > dkl_map[tname]:
                    dkl_map[tname] = val
                if ptype:
                    dkl_by_type_map.setdefault(tname, {})[ptype] = val
                if ptok > 0.0 and tname not in counts_map:
                    counts_map[tname] = ptok
        except (TypeError, ValueError):
            dkl_map.clear()
            dkl_by_type_map.clear()

    expert_layer_re = re.compile(r"^blk\.(\d+)\.ffn_(?:gate|up|down)_exps\.weight$")
    for tensor in reader.tensors:
        tname = str(tensor.name)
        # Probe KV arrays above are meaningful. Auxiliary tensors must never enter the scores.
        if tname.startswith("imatrix.probe.") or tname.endswith((".in_sum", ".stats")):
            continue
        arr = np.asarray(tensor.data, dtype=np.float64)
        mean_val = float(np.mean(np.abs(arr))) if arr.size > 0 else 0.0
        if tname.endswith(".in_sum2"):
            base_name = tname[: -len(".in_sum2")]
            in_sum2_map[base_name] = mean_val
        elif tname.endswith(".counts"):
            base_name = tname[: -len(".counts")]
            counts_map[base_name] = float(np.sum(arr)) if arr.size > 0 else 0.0
            m_exp = expert_layer_re.match(base_name)
            if m_exp and arr.size > 1:
                layer_idx = int(m_exp.group(1))
                if layer_idx not in layer_expert_counts:
                    layer_expert_counts[layer_idx] = tuple(float(v) for v in arr.ravel())
        elif tname.endswith(".dkl"):
            base_name = tname[: -len(".dkl")]
            dkl_map[base_name] = mean_val
        else:
            in_sum2_map[tname] = mean_val

    all_names = sorted(set(in_sum2_map) | set(dkl_map))
    tensors: dict[str, TensorSensitivity] = {}
    values: list[float] = []
    for name in all_names:
        base = dkl_map.get(name, in_sum2_map.get(name, 1.0))
        tensors[name] = TensorSensitivity(
            tensor_name=name,
            base_sensitivity=base,
            dkl_by_type=dkl_by_type_map.get(name, {}),
            activation_count=counts_map.get(name, 0.0),
        )
        values.append(base)

    synthetic_flag = False
    syn_field = reader.get_field("rgamp.synthetic")
    if syn_field is not None:
        try:
            synthetic_flag = bool(syn_field.contents())
        except Exception:
            synthetic_flag = False

    source = "dkl_probe_measured" if dkl_map else "imatrix_proxy"
    outlier = check_outlier_injection_sanity(values)
    coverage = compute_expert_coverage_entropy(layer_expert_counts)
    return SensitivityDataset(
        source=source,
        synthetic=synthetic_flag,
        tensors=tensors,
        layer_expert_counts=layer_expert_counts,
        coverage_report=coverage,
        outlier_report=outlier,
        metadata={"imatrix_path": str(path), "probe_tensor_count": len(dkl_map)},
    )


def load_sensitivity(path: Path) -> SensitivityDataset:
    """Auto-dispatch canonical JSON or GGUF imatrix sensitivity files."""
    if path.suffix.lower() == ".gguf":
        return load_imatrix_gguf(path)
    return load_sensitivity_json(path)
