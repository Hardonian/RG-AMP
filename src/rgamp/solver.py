"""Exact MCKP mixed-precision solver via `scipy.optimize.milp` (HiGHS).

Implements:
- Exact Multiple-Choice Knapsack Problem minimizing sum_m S_KL[m][t_m] under byte/BPW budget.
- Interface B/C coupled tensor groups (arXiv:2607.20981v1: Delta_CQ >= Delta_Q + Delta_C - DQ*DC).
- Hard-pinned critical tensors (routers, norms, mmproj, profile floors).
- Strictly anchored regex emitter (`^blk\\.0\\.ffn_gate\\.weight$=Q4_K_M`) with automated collision
  and protected-tensor verification (doi:10.20944/preprints202610.1935.v1).
- Explicit `--tensor-split` layer-count recommendation (`-sm layer -ts N0,N1,N2`) accounting for
  300-900 MiB CUDA context overhead and V100 >=2048 MiB free headroom.
- Full per-tensor diff report vs uniform Q4_K_M with zero silent omissions.

References:
- doi:10.20944/preprints202610.1935.v1: Controlled per-tensor MCKP allocation.
- arXiv:2607.20981v1: Interface B/C coupled quantization error amplification.
- arXiv:2506.13329v3: EAQuant expert-aware sensitivity.
- arXiv:2508.04257: KVSink boundary attention preservation.
"""

from __future__ import annotations

import math
import re
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from rgamp.gguf_inspector import ModelInspectionReport, TensorDescriptor
from rgamp.hardware import GpuDevice
from rgamp.profiles import (
    GGML_TYPES,
    OutcomeProfile,
    check_ggml_type_compatibility,
    estimate_tensor_bytes,
)
from rgamp.sensitivity import SensitivityDataset


class InfeasibleBudgetError(ValueError):
    """Raised when the requested BPW/byte budget is below the feasible floor."""

    def __init__(
        self,
        message: str,
        *,
        requested_bpw: float,
        min_feasible_bpw: float,
        requested_bytes: int,
        min_feasible_bytes: int,
    ) -> None:
        super().__init__(message)
        self.requested_bpw = requested_bpw
        self.min_feasible_bpw = min_feasible_bpw
        self.requested_bytes = requested_bytes
        self.min_feasible_bytes = min_feasible_bytes


class RegexCollisionError(ValueError):
    """Raised when emitted tensor-type regex rules overlap, miss, or downgrade protected tensors."""


@dataclass(frozen=True)
class TensorAllocation:
    """Solved quantization choice for a single tensor."""

    tensor_name: str
    role: str
    layer_index: int | None
    n_elements: int
    ggml_type: str
    bytes_estimated: int
    cost_kl: float
    pinned_floor: str | None
    coupled_group_id: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TensorDiffEntry:
    """Per-tensor diff entry vs uniform baseline (default Q4_K_M)."""

    tensor_name: str
    role: str
    baseline_type: str
    solved_type: str
    direction: str
    byte_delta: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DiffReport:
    """Complete per-tensor diff report vs uniform Q4_K_M (zero silent omissions)."""

    baseline_type: str
    total_tensors: int
    upgraded_count: int
    downgraded_count: int
    unchanged_count: int
    pinned_count: int
    baseline_total_bytes: int
    solved_total_bytes: int
    byte_delta: int
    entries: tuple[TensorDiffEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_type": self.baseline_type,
            "total_tensors": self.total_tensors,
            "upgraded_count": self.upgraded_count,
            "downgraded_count": self.downgraded_count,
            "unchanged_count": self.unchanged_count,
            "pinned_count": self.pinned_count,
            "baseline_total_bytes": self.baseline_total_bytes,
            "solved_total_bytes": self.solved_total_bytes,
            "byte_delta": self.byte_delta,
            "entries": [entry.to_dict() for entry in self.entries],
        }


@dataclass(frozen=True)
class GpuLayerAllocation:
    """Per-GPU layer count & byte occupancy for `-sm layer -ts ...`."""

    gpu_index: int
    slot_label: str
    gpu_name: str
    sm_arch: str
    assigned_layers: tuple[int, ...]
    layer_count: int
    weights_mib: float
    cuda_context_overhead_mib: int
    min_free_headroom_mib: int
    kv_reserve_mib: int
    available_weight_budget_mib: float
    remaining_headroom_mib: float

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["assigned_layers"] = list(self.assigned_layers)
        return payload


@dataclass(frozen=True)
class LayerSplitPlan:
    """Explicit `--tensor-split` layer-count recommendation (never exact byte split)."""

    split_mode: str
    layer_counts: tuple[int, ...]
    llama_cpp_args: tuple[str, ...]
    fits_all_layers: bool
    unassigned_layers: tuple[int, ...]
    host_ram_ple_mib: float
    per_gpu: tuple[GpuLayerAllocation, ...]
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "split_mode": self.split_mode,
            "layer_counts": list(self.layer_counts),
            "llama_cpp_args": list(self.llama_cpp_args),
            "fits_all_layers": self.fits_all_layers,
            "unassigned_layers": list(self.unassigned_layers),
            "host_ram_ple_mib": self.host_ram_ple_mib,
            "per_gpu": [gpu.to_dict() for gpu in self.per_gpu],
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class SolverTelemetry:
    """HiGHS MILP telemetry and budget achievement summary."""

    backend: str
    status: str
    optimality_gap: float
    solve_time_s: float
    total_parameters: int
    requested_bpw: float
    requested_bytes: int
    min_feasible_bpw: float
    max_feasible_bpw: float
    achieved_bpw: float
    achieved_bytes: int
    byte_delta: int
    total_kl_objective: float
    coupled_group_count: int
    anchored_regex_verified: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SolveResult:
    """Complete RG-AMP MCKP solve output."""

    profile_name: str
    allocations: tuple[TensorAllocation, ...]
    anchored_regex_lines: tuple[str, ...]
    telemetry: SolverTelemetry
    diff_report: DiffReport
    layer_split_plan: LayerSplitPlan | None = None
    compatibility_warnings: tuple[str, ...] = ()
    exotic_types_used: tuple[str, ...] = ()
    synthetic: bool = False

    def render_tensor_type_file(self) -> str:
        """Render b13805-compatible `--tensor-type-file` content (zero `#` comment lines).

        Stock `llama-quantize` reads whitespace-delimited `regex=ggml_type` tokens via
        `while (file >> arg)` and aborts on `#` comment tokens.
        """
        if not self.anchored_regex_lines:
            return ""
        return "\n".join(self.anchored_regex_lines) + "\n"

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_name": self.profile_name,
            "synthetic": self.synthetic,
            "telemetry": self.telemetry.to_dict(),
            "exotic_types_used": list(self.exotic_types_used),
            "compatibility_warnings": list(self.compatibility_warnings),
            "anchored_regex_lines": list(self.anchored_regex_lines),
            "diff_report": self.diff_report.to_dict(),
            "layer_split_plan": self.layer_split_plan.to_dict()
            if self.layer_split_plan is not None
            else None,
            "allocations": [a.to_dict() for a in self.allocations],
        }


@dataclass(frozen=True)
class _DecisionGroup:
    group_id: str
    tensors: tuple[TensorDescriptor, ...]
    candidates: tuple[str, ...]
    pinned_floors: dict[str, str]
    is_coupled: bool


# Mapping from RG-AMP / llama.cpp recipe names to exact b13805 `ggml_type_name()` strings
# accepted by `parse_ggml_type()` in `tools/quantize/quantize.cpp`.
RECIPE_TO_B13805_GGML_TYPE: dict[str, str] = {
    "F32": "f32",
    "F16": "f16",
    "BF16": "bf16",
    "Q8_0": "q8_0",
    "Q6_K": "q6_K",
    "Q5_K_M": "q5_K",
    "Q5_K_S": "q5_K",
    "Q5_K": "q5_K",
    "Q4_K_M": "q4_K",
    "Q4_K_S": "q4_K",
    "Q4_K": "q4_K",
    "Q4_0": "q4_0",
    "Q3_K_L": "q3_K",
    "Q3_K_M": "q3_K",
    "Q3_K_S": "q3_K",
    "Q3_K": "q3_K",
    "Q2_K": "q2_K",
    "IQ4_NL": "iq4_nl",
    "IQ4_XS": "iq4_xs",
    "IQ3_XS": "iq3_s",
    "IQ3_S": "iq3_s",
    "IQ3_XXS": "iq3_xxs",
    "IQ2_S": "iq2_s",
    "IQ2_XS": "iq2_xs",
    "IQ2_XXS": "iq2_xxs",
    "IQ1_M": "iq1_m",
    "IQ1_S": "iq1_s",
    "TQ2_0": "tq2_0",
    "TQ1_0": "tq1_0",
    "PTQ1_0": "ptq1_0",
    "MXFP4_MOE": "mxfp4",
}

_B13805_NAME_TO_CANONICAL_SPEC: dict[str, str] = {
    "f32": "F32",
    "f16": "F16",
    "bf16": "BF16",
    "q8_0": "Q8_0",
    "q6_k": "Q6_K",
    "q5_k": "Q5_K_M",
    "q4_k": "Q4_K_M",
    "q4_0": "Q4_K_S",
    "q3_k": "Q3_K_M",
    "q2_k": "Q2_K",
    "iq4_nl": "IQ4_NL",
    "iq4_xs": "IQ4_XS",
    "iq3_s": "IQ3_XS",
    "iq3_xxs": "IQ3_XXS",
    "iq2_s": "IQ2_XS",
    "iq2_xs": "IQ2_XS",
    "iq2_xxs": "IQ2_XXS",
    "iq1_m": "IQ1_M",
    "iq1_s": "IQ1_S",
    "tq2_0": "TQ2_0",
    "tq1_0": "TQ1_0",
    "ptq1_0": "PTQ1_0",
    "mxfp4": "MXFP4_MOE",
}


def to_b13805_ggml_type_name(qtype: str) -> str:
    """Convert an RG-AMP/recipe quant name to the exact `b13805` `ggml_type_name()` string."""
    upper = qtype.strip().upper()
    if upper in RECIPE_TO_B13805_GGML_TYPE:
        return RECIPE_TO_B13805_GGML_TYPE[upper]
    raise ValueError(f"Unsupported ggml_type for b13805 --tensor-type-file: {qtype!r}")


def _resolve_canonical_ggml_spec_key(qtype: str) -> str | None:
    """Resolve either an RG-AMP key (`Q4_K_M`) or b13805 ggml_type_name (`q4_K`) to `GGML_TYPES`."""
    cleaned = qtype.strip()
    if cleaned in GGML_TYPES:
        return cleaned
    upper = cleaned.upper()
    if upper in GGML_TYPES:
        return upper
    return _B13805_NAME_TO_CANONICAL_SPEC.get(cleaned.lower())


def _is_native_1d_f32(tensor: TensorDescriptor) -> bool:
    """Return True for native 1D F32 tensors (norms/biases/ssm_a) that must stay unquantized."""
    return tensor.dtype_name.strip().upper() == "F32" and len(tensor.shape) <= 1


def _resolve_pinned_floor(tensor: TensorDescriptor, profile: OutcomeProfile) -> str | None:
    """Resolve minimum allowed precision floor for a tensor."""
    if _is_native_1d_f32(tensor):
        return "F32"
    rule_min = profile.min_type_for_role(tensor.role)
    if tensor.role in {"norm", "mmproj"} and (
        rule_min is None or GGML_TYPES[rule_min].precision_rank < GGML_TYPES["F16"].precision_rank
    ):
        # Always protect norms and multimodal projectors at >= F16 regardless of profile.
        return "F16"
    if tensor.role == "mtp" and rule_min is None:
        return "Q8_0"
    return rule_min


def _candidate_types_for_group(
    tensors: Sequence[TensorDescriptor],
    allowed_types: Sequence[str],
    pinned_floors: dict[str, str],
) -> tuple[str, ...]:
    """Compute sorted candidate ggml_types respecting every tensor's pinned floor."""
    min_rank = 0
    required_floor_types: list[str] = []
    for tensor in tensors:
        floor_type = pinned_floors.get(tensor.name)
        if floor_type is not None:
            rank = GGML_TYPES[floor_type].precision_rank
            if rank > min_rank:
                min_rank = rank
            required_floor_types.append(floor_type)

    pool: set[str] = set(allowed_types)
    for req in required_floor_types:
        pool.add(req)

    valid = [t for t in pool if t in GGML_TYPES and GGML_TYPES[t].precision_rank >= min_rank]
    if not valid:
        # Fallback to F16 if a custom candidate set excluded everything above min_rank.
        valid = ["F16"]
    valid.sort(key=lambda t: (GGML_TYPES[t].precision_rank, GGML_TYPES[t].bpw, t))
    return tuple(valid)


def _build_decision_groups(
    tensors: Sequence[TensorDescriptor],
    profile: OutcomeProfile,
    allowed_types: Sequence[str],
    *,
    couple_interface_bc: bool,
    explicit_coupled_groups: Sequence[Sequence[str]],
) -> list[_DecisionGroup]:
    """Partition tensors into singleton or Interface B/C coupled decision groups."""
    tensor_by_name = {t.name: t for t in tensors}
    assigned: set[str] = set()
    groups: list[_DecisionGroup] = []

    # 1. Explicit caller-supplied coupled groups.
    for idx, names in enumerate(explicit_coupled_groups):
        members = [
            tensor_by_name[n]
            for n in sorted(set(names))
            if n in tensor_by_name and n not in assigned
        ]
        if not members:
            continue
        floors: dict[str, str] = {}
        for t in members:
            assigned.add(t.name)
            fl = _resolve_pinned_floor(t, profile)
            if fl is not None:
                floors[t.name] = fl
        candidates = _candidate_types_for_group(members, allowed_types, floors)
        groups.append(
            _DecisionGroup(
                group_id=f"explicit_bc_{idx}",
                tensors=tuple(members),
                candidates=candidates,
                pinned_floors=floors,
                is_coupled=len(members) > 1,
            )
        )

    # 2. Automatic Interface B/C coupling for per-layer attention projections (Q/K/V/O).
    if couple_interface_bc:
        attn_by_layer: dict[int, list[TensorDescriptor]] = defaultdict(list)
        for tensor in tensors:
            if tensor.name in assigned or _is_native_1d_f32(tensor):
                continue
            if tensor.layer_index is not None and tensor.role in {
                "attention_qkv",
                "attention_out",
                "attention_sink",
            }:
                attn_by_layer[tensor.layer_index].append(tensor)

        for layer_idx in sorted(attn_by_layer):
            members = sorted(attn_by_layer[layer_idx], key=lambda t: t.name)
            if len(members) <= 1:
                continue
            floors = {}
            for t in members:
                assigned.add(t.name)
                fl = _resolve_pinned_floor(t, profile)
                if fl is not None:
                    floors[t.name] = fl
            candidates = _candidate_types_for_group(members, allowed_types, floors)
            groups.append(
                _DecisionGroup(
                    group_id=f"interface_bc_blk_{layer_idx}_attn",
                    tensors=tuple(members),
                    candidates=candidates,
                    pinned_floors=floors,
                    is_coupled=True,
                )
            )

    # 3. Remaining tensors as individual decision variables (sorted deterministically by name).
    for tensor in sorted(tensors, key=lambda t: t.name):
        if tensor.name in assigned:
            continue
        assigned.add(tensor.name)
        floors = {}
        fl = _resolve_pinned_floor(tensor, profile)
        if fl is not None:
            floors[tensor.name] = fl
        candidates = _candidate_types_for_group([tensor], allowed_types, floors)
        groups.append(
            _DecisionGroup(
                group_id=f"tensor::{tensor.name}",
                tensors=(tensor,),
                candidates=candidates,
                pinned_floors=floors,
                is_coupled=False,
            )
        )

    groups.sort(key=lambda g: g.group_id)
    return groups


def emit_anchored_tensor_types(
    allocations: Sequence[TensorAllocation],
    *,
    tensors: Sequence[TensorDescriptor] | None = None,
) -> tuple[str, ...]:
    """Emit strictly anchored b13805-valid regex rules (`^blk\\.0\\.ffn_gate\\.weight$=q4_K`).

    Applies all 3 verified llama.cpp b13805 `--tensor-type-file` compatibility rules:
    - Strictly anchored `^...$` patterns (zero `#` comments in rendered file).
    - Lowercase `ggml_type_name()` values (`q5_K`, `iq3_s`, etc., never recipe names like `Q5_K_M`).
    - Native 1D F32 tensors (norms, biases, `ssm_a`, `ssm_dt.bias`) are omitted so `llama-quantize`
      leaves them unquantized in F32.
    """
    tensor_map = {t.name: t for t in tensors} if tensors is not None else {}
    lines: list[str] = []
    for alloc in sorted(allocations, key=lambda a: a.tensor_name):
        tdesc = tensor_map.get(alloc.tensor_name)
        if tdesc is not None and _is_native_1d_f32(tdesc):
            continue
        anchored = f"^{re.escape(alloc.tensor_name)}$"
        ggml_name = to_b13805_ggml_type_name(alloc.ggml_type)
        lines.append(f"{anchored}={ggml_name}")
    return tuple(lines)


def verify_anchored_regex_rules(
    rule_lines: Sequence[str],
    tensors: Sequence[TensorDescriptor],
    profile: OutcomeProfile,
) -> None:
    """Mechanically verify zero regex collisions, zero overlaps, and zero protected downgrades.

    Reference: doi:10.20944/preprints202610.1935.v1.
    """
    tensor_map = {t.name: t for t in tensors}
    matched_by_tensor: dict[str, list[str]] = defaultdict(list)

    for raw_line in rule_lines:
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            raise RegexCollisionError(
                f"Comment line rejected ({line!r}); llama.cpp b13805 --tensor-type-file does not "
                "support '#' comments."
            )
        if "=" not in line:
            raise RegexCollisionError(f"Malformed tensor-type rule (missing '='): {line!r}")
        pattern_str, qtype = line.rsplit("=", 1)
        pattern_str = pattern_str.strip()
        qtype = qtype.strip()

        if not (pattern_str.startswith("^") and pattern_str.endswith("$")):
            raise RegexCollisionError(
                f"Unanchored regex pattern rejected ({pattern_str!r}); "
                "all patterns must start with '^' and end with '$' to prevent collisions."
            )
        canonical_spec = _resolve_canonical_ggml_spec_key(qtype)
        if canonical_spec is None:
            raise RegexCollisionError(f"Unknown ggml_type '{qtype}' in rule {line!r}.")

        compiled = re.compile(pattern_str)
        matches = [name for name in tensor_map if compiled.search(name)]
        if len(matches) == 0:
            raise RegexCollisionError(f"Anchored regex {pattern_str!r} matched 0 tensors.")
        if len(matches) > 1:
            raise RegexCollisionError(
                f"Regex collision detected: pattern {pattern_str!r} matched multiple tensors: "
                f"{sorted(matches)}"
            )

        matched_name = matches[0]
        matched_by_tensor[matched_name].append(pattern_str)

        tensor = tensor_map[matched_name]
        floor_type = _resolve_pinned_floor(tensor, profile)
        if floor_type is not None:
            floor_rank = GGML_TYPES[floor_type].precision_rank
            assigned_rank = GGML_TYPES[canonical_spec].precision_rank
            if assigned_rank < floor_rank:
                raise RegexCollisionError(
                    f"Protected tensor '{matched_name}' (role={tensor.role}) downgraded to "
                    f"'{qtype}' below pinned floor '{floor_type}'."
                )

    overlaps = {name: pats for name, pats in matched_by_tensor.items() if len(pats) > 1}
    if overlaps:
        raise RegexCollisionError(
            f"Overlapping tensor-type rules matched the same tensor(s): {overlaps}"
        )


def build_diff_report(
    allocations: Sequence[TensorAllocation],
    *,
    baseline_type: str = "Q4_K_M",
) -> DiffReport:
    """Build complete per-tensor diff report vs uniform Q4_K_M (zero silent omissions)."""
    baseline_rank = GGML_TYPES[baseline_type].precision_rank
    entries: list[TensorDiffEntry] = []
    upgraded = 0
    downgraded = 0
    unchanged = 0
    pinned = 0
    baseline_bytes_total = 0
    solved_bytes_total = 0

    for alloc in sorted(allocations, key=lambda a: a.tensor_name):
        base_bytes = estimate_tensor_bytes(alloc.n_elements, baseline_type)
        baseline_bytes_total += base_bytes
        solved_bytes_total += alloc.bytes_estimated
        delta = alloc.bytes_estimated - base_bytes

        solved_rank = GGML_TYPES[alloc.ggml_type].precision_rank
        if alloc.pinned_floor is not None:
            pinned += 1

        if solved_rank > baseline_rank:
            direction = "upgraded"
            upgraded += 1
            if (
                alloc.pinned_floor is not None
                and GGML_TYPES[alloc.pinned_floor].precision_rank > baseline_rank
            ):
                reason = f"pinned_{alloc.role}_floor"
            elif alloc.coupled_group_id is not None:
                reason = "interface_bc_coupled_upgrade"
            else:
                reason = "high_kl_sensitivity_upgrade"
        elif solved_rank < baseline_rank:
            direction = "downgraded"
            downgraded += 1
            if alloc.role == "routed_expert":
                reason = "cold_expert_budget_compression"
            elif alloc.coupled_group_id is not None:
                reason = "interface_bc_coupled_compression"
            else:
                reason = "low_kl_sensitivity_compression"
        else:
            direction = "unchanged"
            unchanged += 1
            reason = "unchanged"

        entries.append(
            TensorDiffEntry(
                tensor_name=alloc.tensor_name,
                role=alloc.role,
                baseline_type=baseline_type,
                solved_type=alloc.ggml_type,
                direction=direction,
                byte_delta=delta,
                reason=reason,
            )
        )

    return DiffReport(
        baseline_type=baseline_type,
        total_tensors=len(entries),
        upgraded_count=upgraded,
        downgraded_count=downgraded,
        unchanged_count=unchanged,
        pinned_count=pinned,
        baseline_total_bytes=baseline_bytes_total,
        solved_total_bytes=solved_bytes_total,
        byte_delta=solved_bytes_total - baseline_bytes_total,
        entries=tuple(entries),
    )


def compute_layer_split_plan(
    allocations: Sequence[TensorAllocation],
    gpus: Sequence[GpuDevice],
    *,
    kv_headroom_ratio: float = 0.20,
) -> LayerSplitPlan:
    """Derive explicit `-sm layer -ts N0,N1,...` layer counts from solved per-layer bytes.

    Accounts for stock `llama.cpp` `--tensor-split` allocating proportional layer counts
    rather than exact byte budgets, plus 300-900 MiB CUDA context overhead and V100 >=2048 MiB
    free headroom.
    """
    mib = float(1024 * 1024)
    layer_bytes: dict[int, int] = defaultdict(int)
    embd_bytes = 0
    output_bytes = 0
    host_ple_bytes = 0

    for alloc in allocations:
        if alloc.role == "ngram_embd":
            host_ple_bytes += alloc.bytes_estimated
        elif alloc.layer_index is not None:
            layer_bytes[alloc.layer_index] += alloc.bytes_estimated
        elif alloc.role == "token_embd":
            embd_bytes += alloc.bytes_estimated
        else:
            output_bytes += alloc.bytes_estimated

    ordered_layers = sorted(layer_bytes)
    notes: list[str] = [
        "Stock llama.cpp `--tensor-split` allocates proportional layer counts, not exact bytes; "
        "counts below are derived from exact per-layer solved byte footprints."
    ]
    if host_ple_bytes > 0:
        notes.append(
            f"Excluded {host_ple_bytes / mib:.2f} MiB of Qwen4 n-gram embedding tensors from "
            "GPU VRAM assuming `--ple` host-RAM residency."
        )

    if not gpus:
        return LayerSplitPlan(
            split_mode="layer",
            layer_counts=(),
            llama_cpp_args=("-sm", "layer"),
            fits_all_layers=False,
            unassigned_layers=tuple(ordered_layers),
            host_ram_ple_mib=round(host_ple_bytes / mib, 2),
            per_gpu=(),
            notes=tuple([*notes, "No CUDA GPUs provided; CPU-only execution."]),
        )

    # Pre-compute usable weight budget per GPU in MiB.
    gpu_budgets: list[tuple[GpuDevice, int, float]] = []
    for gpu in gpus:
        kv_reserve_mib = int(math.ceil(gpu.memory_total_mib * kv_headroom_ratio))
        weight_budget_mib = max(
            0.0,
            float(
                gpu.memory_free_mib
                - gpu.cuda_context_overhead_mib
                - gpu.min_free_headroom_mib
                - kv_reserve_mib
            ),
        )
        gpu_budgets.append((gpu, kv_reserve_mib, weight_budget_mib))

    assigned_per_gpu: list[list[int]] = [[] for _ in gpus]
    weights_mib_per_gpu: list[float] = [0.0 for _ in gpus]

    # Account for non-layer weights: embeddings on GPU0, output/norms on last GPU.
    if gpus:
        weights_mib_per_gpu[0] += embd_bytes / mib
        weights_mib_per_gpu[-1] += output_bytes / mib

    unassigned: list[int] = []
    gpu_cursor = 0
    for layer_idx in ordered_layers:
        layer_mib = layer_bytes[layer_idx] / mib
        placed = False
        while gpu_cursor < len(gpu_budgets):
            _, _, budget_mib = gpu_budgets[gpu_cursor]
            if weights_mib_per_gpu[gpu_cursor] + layer_mib <= budget_mib:
                assigned_per_gpu[gpu_cursor].append(layer_idx)
                weights_mib_per_gpu[gpu_cursor] += layer_mib
                placed = True
                break
            gpu_cursor += 1
        if not placed:
            unassigned.append(layer_idx)

    per_gpu_summaries: list[GpuLayerAllocation] = []
    counts: list[int] = []
    for idx, (gpu, kv_reserve_mib, budget_mib) in enumerate(gpu_budgets):
        layers_here = tuple(assigned_per_gpu[idx])
        counts.append(len(layers_here))
        used_w = weights_mib_per_gpu[idx]
        remaining = budget_mib - used_w
        per_gpu_summaries.append(
            GpuLayerAllocation(
                gpu_index=gpu.index,
                slot_label=gpu.slot_label,
                gpu_name=gpu.name,
                sm_arch=gpu.sm_arch,
                assigned_layers=layers_here,
                layer_count=len(layers_here),
                weights_mib=round(used_w, 2),
                cuda_context_overhead_mib=gpu.cuda_context_overhead_mib,
                min_free_headroom_mib=gpu.min_free_headroom_mib,
                kv_reserve_mib=kv_reserve_mib,
                available_weight_budget_mib=round(budget_mib, 2),
                remaining_headroom_mib=round(remaining, 2),
            )
        )

    fits_all = len(unassigned) == 0 and all(
        g.remaining_headroom_mib >= 0.0 for g in per_gpu_summaries
    )
    if not fits_all:
        notes.append(
            f"{len(unassigned)} layer(s) exceed multi-GPU VRAM headroom after accounting for "
            "CUDA context overhead, V100 >=2048 MiB floor, and KV reserve; reduce target BPW or "
            "offload excess layers to host RAM."
        )

    ts_arg = (
        ",".join(str(c) for c in counts)
        if any(c > 0 for c in counts)
        else ",".join("1" for _ in counts)
    )
    return LayerSplitPlan(
        split_mode="layer",
        layer_counts=tuple(counts),
        llama_cpp_args=("-sm", "layer", "-ts", ts_arg),
        fits_all_layers=fits_all,
        unassigned_layers=tuple(unassigned),
        host_ram_ple_mib=round(host_ple_bytes / mib, 2),
        per_gpu=tuple(per_gpu_summaries),
        notes=tuple(notes),
    )


def solve_mckp(
    model: ModelInspectionReport,
    sensitivity: SensitivityDataset,
    profile: OutcomeProfile,
    *,
    target_bpw: float | None = None,
    target_bytes: int | None = None,
    allowed_types_override: Sequence[str] | None = None,
    allow_exotic: bool = False,
    couple_interface_bc: bool = True,
    explicit_coupled_groups: Sequence[Sequence[str]] = (),
    gpus: Sequence[GpuDevice] = (),
    time_limit_s: float = 30.0,
) -> SolveResult:
    """Solve exact mixed-precision MCKP via `scipy.optimize.milp` (HiGHS)."""
    if not model.tensors:
        raise ValueError("Cannot solve MCKP for a model with zero tensors.")

    candidate_pool = tuple(allowed_types_override or profile.allowed_ggml_types)
    compat = check_ggml_type_compatibility(
        candidate_pool,
        allow_exotic=allow_exotic or profile.exotic_ggml_types_allowed,
    )

    groups = _build_decision_groups(
        model.tensors,
        profile,
        candidate_pool,
        couple_interface_bc=couple_interface_bc,
        explicit_coupled_groups=explicit_coupled_groups,
    )

    total_params = sum(t.n_elements for t in model.tensors)
    if total_params <= 0:
        raise ValueError("Model total parameter count must be > 0.")

    # Compute exact feasible byte bounds and role breakdown.
    min_feasible_bytes = 0
    max_feasible_bytes = 0
    min_bytes_by_role: dict[str, int] = defaultdict(int)

    group_option_bytes: list[list[int]] = []
    group_option_costs: list[list[float]] = []

    for group in groups:
        opt_bytes: list[int] = []
        opt_costs: list[float] = []
        for qtype in group.candidates:
            g_bytes = sum(estimate_tensor_bytes(t.n_elements, qtype) for t in group.tensors)
            g_cost = sum(sensitivity.cost_for_tensor(t.name, qtype) for t in group.tensors)
            opt_bytes.append(g_bytes)
            opt_costs.append(g_cost)
        group_option_bytes.append(opt_bytes)
        group_option_costs.append(opt_costs)

        min_idx = int(np.argmin(opt_bytes))
        min_feasible_bytes += opt_bytes[min_idx]
        max_feasible_bytes += max(opt_bytes)
        min_qtype = group.candidates[min_idx]
        for tensor in group.tensors:
            min_bytes_by_role[tensor.role] += estimate_tensor_bytes(tensor.n_elements, min_qtype)

    min_feasible_bpw = (min_feasible_bytes * 8.0) / total_params
    max_feasible_bpw = (max_feasible_bytes * 8.0) / total_params

    if target_bytes is not None:
        budget_bytes = int(target_bytes)
        req_bpw = (budget_bytes * 8.0) / total_params
    else:
        req_bpw = float(target_bpw if target_bpw is not None else profile.default_target_bpw)
        budget_bytes = int(math.floor((req_bpw * total_params) / 8.0))

    if budget_bytes < min_feasible_bytes:
        top_roles = sorted(min_bytes_by_role.items(), key=lambda kv: kv[1], reverse=True)[:4]
        role_summary = ", ".join(f"{role}={b / (1024 * 1024):.2f} MiB" for role, b in top_roles)
        raise InfeasibleBudgetError(
            f"Requested budget ({req_bpw:.4f} BPW / {budget_bytes:,} bytes) is infeasible for "
            f"profile '{profile.name}'. Minimum feasible budget respecting pinned tensor floors "
            f"is {min_feasible_bpw:.4f} BPW ({min_feasible_bytes:,} bytes). "
            f"Largest floor contributors: {role_summary}. "
            f"Increase --target-bpw to at least {min_feasible_bpw + 0.01:.4f} or choose a "
            "more compact profile.",
            requested_bpw=round(req_bpw, 6),
            min_feasible_bpw=round(min_feasible_bpw, 6),
            requested_bytes=budget_bytes,
            min_feasible_bytes=min_feasible_bytes,
        )

    # Flatten decision variables x_{g, k} for HiGHS MILP.
    var_offsets: list[int] = []
    n_vars = 0
    for group in groups:
        var_offsets.append(n_vars)
        n_vars += len(group.candidates)

    c = np.zeros(n_vars, dtype=np.float64)
    row_indices: list[int] = []
    col_indices: list[int] = []
    data_values: list[float] = []

    n_groups = len(groups)
    budget_row = n_groups

    for g_idx, group in enumerate(groups):
        offset = var_offsets[g_idx]
        for k_idx in range(len(group.candidates)):
            col = offset + k_idx
            cost_val = group_option_costs[g_idx][k_idx]
            bytes_val = group_option_bytes[g_idx][k_idx]
            # Tiny deterministic tie-breaker preferring smaller bytes & earlier candidate index.
            tie_break = (1e-12 * (bytes_val / max(1.0, float(budget_bytes)))) + (1e-15 * k_idx)
            c[col] = cost_val + tie_break

            # Choice constraint: sum_k x_{g, k} == 1
            row_indices.append(g_idx)
            col_indices.append(col)
            data_values.append(1.0)

            # Byte budget constraint: sum_{g,k} bytes_{g,k} * x_{g,k} <= budget_bytes
            row_indices.append(budget_row)
            col_indices.append(col)
            data_values.append(float(bytes_val))

    a_matrix = csc_matrix(
        (np.asarray(data_values, dtype=np.float64), (row_indices, col_indices)),
        shape=(n_groups + 1, n_vars),
    )
    lb = np.ones(n_groups + 1, dtype=np.float64)
    ub = np.ones(n_groups + 1, dtype=np.float64)
    lb[budget_row] = -np.inf
    ub[budget_row] = float(budget_bytes)

    t0 = time.perf_counter()
    res = milp(
        c=c,
        integrality=np.ones(n_vars, dtype=np.int8),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(a_matrix, lb, ub),
        options={"presolve": True, "mip_rel_gap": 0.0, "time_limit": time_limit_s},
    )
    solve_time_s = time.perf_counter() - t0

    if not res.success or res.x is None:
        raise InfeasibleBudgetError(
            f"HiGHS MILP failed (status={res.status}, message={res.message!r}) for target "
            f"{req_bpw:.4f} BPW (minimum feasible {min_feasible_bpw:.4f} BPW).",
            requested_bpw=round(req_bpw, 6),
            min_feasible_bpw=round(min_feasible_bpw, 6),
            requested_bytes=budget_bytes,
            min_feasible_bytes=min_feasible_bytes,
        )

    allocations: list[TensorAllocation] = []
    used_types: list[str] = []
    achieved_bytes = 0
    total_kl_objective = 0.0
    coupled_count = 0

    for g_idx, group in enumerate(groups):
        if group.is_coupled:
            coupled_count += 1
        offset = var_offsets[g_idx]
        slice_x = res.x[offset : offset + len(group.candidates)]
        chosen_idx = int(np.argmax(slice_x))
        chosen_type = group.candidates[chosen_idx]
        used_types.append(chosen_type)

        for tensor in group.tensors:
            t_bytes = estimate_tensor_bytes(tensor.n_elements, chosen_type)
            t_cost = sensitivity.cost_for_tensor(tensor.name, chosen_type)
            achieved_bytes += t_bytes
            total_kl_objective += t_cost
            allocations.append(
                TensorAllocation(
                    tensor_name=tensor.name,
                    role=tensor.role,
                    layer_index=tensor.layer_index,
                    n_elements=tensor.n_elements,
                    ggml_type=chosen_type,
                    bytes_estimated=t_bytes,
                    cost_kl=round(t_cost, 10),
                    pinned_floor=group.pinned_floors.get(tensor.name),
                    coupled_group_id=group.group_id if group.is_coupled else None,
                )
            )

    allocations.sort(key=lambda a: a.tensor_name)
    final_compat = check_ggml_type_compatibility(
        used_types,
        allow_exotic=allow_exotic or profile.exotic_ggml_types_allowed,
    )

    anchored_lines = emit_anchored_tensor_types(allocations, tensors=model.tensors)
    verify_anchored_regex_rules(anchored_lines, model.tensors, profile)

    achieved_bpw = (achieved_bytes * 8.0) / total_params
    mip_gap = float(getattr(res, "mip_gap", 0.0) or 0.0)

    telemetry = SolverTelemetry(
        backend="scipy-highs",
        status="optimal" if int(res.status) == 0 else f"status_{res.status}",
        optimality_gap=round(max(0.0, mip_gap), 8),
        solve_time_s=round(solve_time_s, 6),
        total_parameters=total_params,
        requested_bpw=round(req_bpw, 6),
        requested_bytes=budget_bytes,
        min_feasible_bpw=round(min_feasible_bpw, 6),
        max_feasible_bpw=round(max_feasible_bpw, 6),
        achieved_bpw=round(achieved_bpw, 6),
        achieved_bytes=achieved_bytes,
        byte_delta=achieved_bytes - budget_bytes,
        total_kl_objective=round(total_kl_objective, 10),
        coupled_group_count=coupled_count,
        anchored_regex_verified=True,
    )

    diff_report = build_diff_report(allocations, baseline_type="Q4_K_M")
    layer_split = (
        compute_layer_split_plan(allocations, gpus, kv_headroom_ratio=profile.kv_headroom_ratio)
        if gpus
        else None
    )

    return SolveResult(
        profile_name=profile.name,
        allocations=tuple(allocations),
        anchored_regex_lines=anchored_lines,
        telemetry=telemetry,
        diff_report=diff_report,
        layer_split_plan=layer_split,
        compatibility_warnings=tuple(sorted(set(compat.warnings + final_compat.warnings))),
        exotic_types_used=tuple(final_compat.exotic_types_found),
        synthetic=model.synthetic or sensitivity.synthetic,
    )
