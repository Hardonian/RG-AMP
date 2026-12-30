"""Named outcome profiles and `ggml_type` compatibility registry.

All profiles specify explicit numeric bounds (zero vague adjectives) and validate
against `schemas/rgamp.profile.schema.json`.

References:
- arXiv:2508.04257: KVSink attention sink precision preservation.
- arXiv:2605.17887v2: OASIS long-context sensitivity preservation.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import jsonschema

SCHEMA_DIR = Path(__file__).resolve().parents[2] / "schemas"
PROFILE_SCHEMA_PATH = SCHEMA_DIR / "rgamp.profile.schema.json"

EXOTIC_GGML_TYPES: frozenset[str] = frozenset(
    {
        "TQ1_0",
        "TQ2_0",
        "PTQ1_0",
        "MXFP4_MOE",
        "IQ1_S",
        "IQ1_M",
    }
)


@dataclass(frozen=True)
class GGMLTypeSpec:
    """Metadata and nominal bit-width for a `llama.cpp` ggml quantization type."""

    name: str
    bpw: float
    block_size: int
    precision_rank: int
    is_exotic: bool
    compat_tier: str
    compat_warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


GGML_TYPES: dict[str, GGMLTypeSpec] = {
    "TQ1_0": GGMLTypeSpec(
        name="TQ1_0",
        bpw=1.69,
        block_size=256,
        precision_rank=1,
        is_exotic=True,
        compat_tier="exotic_risky",
        compat_warning=(
            "Exotic ggml_type TQ1_0 risks loader/kernel incompatibility in Ollama, "
            "LM Studio, and Unsloth Desktop."
        ),
    ),
    "PTQ1_0": GGMLTypeSpec(
        name="PTQ1_0",
        bpw=1.75,
        block_size=256,
        precision_rank=2,
        is_exotic=True,
        compat_tier="exotic_risky",
        compat_warning=(
            "Exotic ggml_type PTQ1_0 risks loader/kernel incompatibility in Ollama, "
            "LM Studio, and Unsloth Desktop."
        ),
    ),
    "IQ1_S": GGMLTypeSpec(
        name="IQ1_S",
        bpw=1.56,
        block_size=256,
        precision_rank=3,
        is_exotic=True,
        compat_tier="exotic_risky",
        compat_warning=(
            "Exotic ggml_type IQ1_S has severe quality degradation and limited support "
            "in Ollama, LM Studio, and Unsloth Desktop."
        ),
    ),
    "IQ1_M": GGMLTypeSpec(
        name="IQ1_M",
        bpw=1.75,
        block_size=256,
        precision_rank=4,
        is_exotic=True,
        compat_tier="exotic_risky",
        compat_warning=(
            "Exotic ggml_type IQ1_M risks incompatibility in Ollama, LM Studio, "
            "and Unsloth Desktop."
        ),
    ),
    "TQ2_0": GGMLTypeSpec(
        name="TQ2_0",
        bpw=2.06,
        block_size=256,
        precision_rank=5,
        is_exotic=True,
        compat_tier="exotic_risky",
        compat_warning=(
            "Exotic ggml_type TQ2_0 risks incompatibility in Ollama, LM Studio, "
            "and Unsloth Desktop."
        ),
    ),
    "IQ2_XXS": GGMLTypeSpec(
        name="IQ2_XXS",
        bpw=2.06,
        block_size=256,
        precision_rank=6,
        is_exotic=False,
        compat_tier="llama_cpp_mainline",
    ),
    "IQ2_XS": GGMLTypeSpec(
        name="IQ2_XS",
        bpw=2.31,
        block_size=256,
        precision_rank=7,
        is_exotic=False,
        compat_tier="llama_cpp_mainline",
    ),
    "Q2_K": GGMLTypeSpec(
        name="Q2_K",
        bpw=2.63,
        block_size=256,
        precision_rank=8,
        is_exotic=False,
        compat_tier="universal",
    ),
    "IQ3_XXS": GGMLTypeSpec(
        name="IQ3_XXS",
        bpw=3.06,
        block_size=256,
        precision_rank=9,
        is_exotic=False,
        compat_tier="llama_cpp_mainline",
    ),
    "IQ3_XS": GGMLTypeSpec(
        name="IQ3_XS",
        bpw=3.30,
        block_size=256,
        precision_rank=10,
        is_exotic=False,
        compat_tier="llama_cpp_mainline",
    ),
    "Q3_K_S": GGMLTypeSpec(
        name="Q3_K_S",
        bpw=3.50,
        block_size=256,
        precision_rank=11,
        is_exotic=False,
        compat_tier="universal",
    ),
    "Q3_K_M": GGMLTypeSpec(
        name="Q3_K_M",
        bpw=3.89,
        block_size=256,
        precision_rank=12,
        is_exotic=False,
        compat_tier="universal",
    ),
    "IQ4_XS": GGMLTypeSpec(
        name="IQ4_XS",
        bpw=4.25,
        block_size=256,
        precision_rank=13,
        is_exotic=False,
        compat_tier="llama_cpp_mainline",
    ),
    "MXFP4_MOE": GGMLTypeSpec(
        name="MXFP4_MOE",
        bpw=4.25,
        block_size=32,
        precision_rank=13,
        is_exotic=True,
        compat_tier="exotic_risky",
        compat_warning=(
            "Exotic ggml_type MXFP4_MOE risks loader/backend incompatibility in Ollama, "
            "LM Studio, and Unsloth Desktop."
        ),
    ),
    "Q3_K_L": GGMLTypeSpec(
        name="Q3_K_L",
        bpw=4.27,
        block_size=256,
        precision_rank=14,
        is_exotic=False,
        compat_tier="universal",
    ),
    "IQ4_NL": GGMLTypeSpec(
        name="IQ4_NL",
        bpw=4.50,
        block_size=32,
        precision_rank=15,
        is_exotic=False,
        compat_tier="llama_cpp_mainline",
    ),
    "Q4_K_S": GGMLTypeSpec(
        name="Q4_K_S",
        bpw=4.58,
        block_size=256,
        precision_rank=16,
        is_exotic=False,
        compat_tier="universal",
    ),
    "Q4_K_M": GGMLTypeSpec(
        name="Q4_K_M",
        bpw=4.85,
        block_size=256,
        precision_rank=17,
        is_exotic=False,
        compat_tier="universal",
    ),
    "Q5_K_S": GGMLTypeSpec(
        name="Q5_K_S",
        bpw=5.54,
        block_size=256,
        precision_rank=18,
        is_exotic=False,
        compat_tier="universal",
    ),
    "Q5_K_M": GGMLTypeSpec(
        name="Q5_K_M",
        bpw=5.69,
        block_size=256,
        precision_rank=19,
        is_exotic=False,
        compat_tier="universal",
    ),
    "Q6_K": GGMLTypeSpec(
        name="Q6_K",
        bpw=6.56,
        block_size=256,
        precision_rank=20,
        is_exotic=False,
        compat_tier="universal",
    ),
    "Q8_0": GGMLTypeSpec(
        name="Q8_0",
        bpw=8.50,
        block_size=32,
        precision_rank=21,
        is_exotic=False,
        compat_tier="universal",
    ),
    "F16": GGMLTypeSpec(
        name="F16",
        bpw=16.0,
        block_size=1,
        precision_rank=22,
        is_exotic=False,
        compat_tier="universal",
    ),
    "BF16": GGMLTypeSpec(
        name="BF16",
        bpw=16.0,
        block_size=1,
        precision_rank=22,
        is_exotic=False,
        compat_tier="universal",
    ),
    "F32": GGMLTypeSpec(
        name="F32",
        bpw=32.0,
        block_size=1,
        precision_rank=23,
        is_exotic=False,
        compat_tier="universal",
    ),
}


class ExoticTypeError(ValueError):
    """Raised when exotic `ggml_type`s are requested without explicit opt-in."""


@dataclass(frozen=True)
class CompatibilityCheckResult:
    """Compatibility assessment for a set of ggml quantization types."""

    compatible_drop_in: bool
    exotic_types_found: list[str]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_ggml_type_compatibility(
    ggml_types: Sequence[str],
    *,
    allow_exotic: bool = False,
) -> CompatibilityCheckResult:
    """Check ggml types for Ollama / LM Studio / Unsloth Desktop compatibility risks."""
    exotic_found: list[str] = []
    warnings: list[str] = []
    seen: set[str] = set()

    for qtype in ggml_types:
        if qtype in seen:
            continue
        seen.add(qtype)
        spec = GGML_TYPES.get(qtype)
        if spec is None:
            warnings.append(
                f"Unknown ggml_type '{qtype}'; consumer runtime compatibility unverified."
            )
            continue
        if spec.is_exotic or qtype in EXOTIC_GGML_TYPES:
            exotic_found.append(qtype)
            warnings.append(
                spec.compat_warning
                or (
                    f"Exotic ggml_type '{qtype}' is compatibility-risky for Ollama, "
                    "LM Studio, and Unsloth Desktop."
                )
            )
        elif spec.compat_tier == "llama_cpp_mainline":
            warnings.append(
                f"ggml_type '{qtype}' is mainline llama.cpp supported; verify consumer UI "
                "backend build currency (Ollama / LM Studio / Unsloth Desktop)."
            )

    if exotic_found and not allow_exotic:
        raise ExoticTypeError(
            f"Exotic ggml_type(s) {exotic_found} blocked by default due to Ollama / LM Studio / "
            "Unsloth Desktop compatibility risk. Pass --allow-exotic to opt in explicitly."
        )

    return CompatibilityCheckResult(
        compatible_drop_in=not exotic_found
        and all(
            GGML_TYPES.get(t) is not None and GGML_TYPES[t].compat_tier == "universal" for t in seen
        ),
        exotic_types_found=sorted(exotic_found),
        warnings=warnings,
    )


def estimate_tensor_bytes(n_elements: int, ggml_type: str, alignment: int = 32) -> int:
    """Estimate aligned GGUF tensor payload size in bytes for a given ggml_type."""
    if n_elements <= 0:
        return alignment
    spec = GGML_TYPES.get(ggml_type)
    if spec is None:
        raise KeyError(f"Unsupported ggml_type: {ggml_type}")
    raw_bytes = math.ceil((n_elements * spec.bpw) / 8.0)
    remainder = raw_bytes % alignment
    return raw_bytes if remainder == 0 else raw_bytes + (alignment - remainder)


@dataclass(frozen=True)
class PinnedTensorRule:
    """Minimum precision floor for a classified tensor role."""

    role: str
    min_type: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvalGateBounds:
    """Explicit numeric pass/fail thresholds for 3-baseline evaluation."""

    max_kld_delta: float
    max_router_flip_rate: float
    min_tool_json_validity: float
    min_context_recall_64k: float
    max_seed_std: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OutcomeProfile:
    """Named RG-AMP packing outcome profile with explicit numeric contracts."""

    name: str
    description: str
    default_target_bpw: float
    target_bpw_min: float
    target_bpw_max: float
    allowed_ggml_types: tuple[str, ...]
    exotic_ggml_types_allowed: bool
    pinned_tensor_rules: tuple[PinnedTensorRule, ...]
    vram_envelopes_gib: tuple[int, ...]
    vram_reserve_mib: int
    kv_headroom_ratio: float
    eval_gates: EvalGateBounds

    def min_type_for_role(self, role: str) -> str | None:
        for rule in self.pinned_tensor_rules:
            if rule.role == role:
                return rule.min_type
        return None

    def rule_for_role(self, role: str) -> PinnedTensorRule | None:
        for rule in self.pinned_tensor_rules:
            if rule.role == role:
                return rule
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "default_target_bpw": self.default_target_bpw,
            "target_bpw_min": self.target_bpw_min,
            "target_bpw_max": self.target_bpw_max,
            "allowed_ggml_types": list(self.allowed_ggml_types),
            "exotic_ggml_types_allowed": self.exotic_ggml_types_allowed,
            "pinned_tensor_rules": [rule.to_dict() for rule in self.pinned_tensor_rules],
            "vram_envelopes_gib": list(self.vram_envelopes_gib),
            "vram_reserve_mib": self.vram_reserve_mib,
            "kv_headroom_ratio": self.kv_headroom_ratio,
            "eval_gates": self.eval_gates.to_dict(),
        }


PROFILES: dict[str, OutcomeProfile] = {
    "drop-in-safe": OutcomeProfile(
        name="drop-in-safe",
        description=(
            "Conservative universal K-quant floor with zero exotic or IQ ggml_type mixes; "
            "compatible with Ollama, LM Studio, and Unsloth Desktop."
        ),
        default_target_bpw=4.85,
        target_bpw_min=4.25,
        target_bpw_max=6.50,
        allowed_ggml_types=(
            "Q3_K_M",
            "Q4_K_S",
            "Q4_K_M",
            "Q5_K_S",
            "Q5_K_M",
            "Q6_K",
            "Q8_0",
            "F16",
            "BF16",
        ),
        exotic_ggml_types_allowed=False,
        pinned_tensor_rules=(
            PinnedTensorRule("router", "Q8_0", "Protect MoE gating logit stability"),
            PinnedTensorRule("norm", "F16", "Preserve RMSNorm/LayerNorm gain precision"),
            PinnedTensorRule("mmproj", "F16", "Protect multimodal projector alignment"),
            PinnedTensorRule("token_embd", "Q6_K", "Maintain token embedding fidelity"),
            PinnedTensorRule("output", "Q6_K", "Maintain LM head logit fidelity"),
            PinnedTensorRule("shared_expert", "Q5_K_M", "Protect always-active shared experts"),
        ),
        vram_envelopes_gib=(16, 24, 32, 48),
        vram_reserve_mib=1024,
        kv_headroom_ratio=0.20,
        eval_gates=EvalGateBounds(
            max_kld_delta=0.020,
            max_router_flip_rate=0.030,
            min_tool_json_validity=0.980,
            min_context_recall_64k=0.950,
            max_seed_std=0.005,
        ),
    ),
    "max-context": OutcomeProfile(
        name="max-context",
        description=(
            "Cold-expert packing with pinned attention sinks (arXiv:2508.04257), norms, "
            "routers, and 30% KV-cache headroom (arXiv:2605.17887v2)."
        ),
        default_target_bpw=3.85,
        target_bpw_min=2.80,
        target_bpw_max=4.75,
        allowed_ggml_types=(
            "IQ2_XS",
            "Q2_K",
            "IQ3_XXS",
            "IQ3_XS",
            "Q3_K_S",
            "Q3_K_M",
            "IQ4_XS",
            "Q4_K_S",
            "Q4_K_M",
            "Q5_K_M",
            "Q6_K",
            "Q8_0",
            "F16",
            "BF16",
        ),
        exotic_ggml_types_allowed=False,
        pinned_tensor_rules=(
            PinnedTensorRule("router", "Q8_0", "Prevent long-context MoE routing drift"),
            PinnedTensorRule("norm", "F16", "Preserve RMSNorm scale stability across 64K+"),
            PinnedTensorRule("mmproj", "F16", "Protect multimodal projector alignment"),
            PinnedTensorRule(
                "attention_sink",
                "Q6_K",
                "Pin KVSink / boundary attention layers (arXiv:2508.04257)",
            ),
            PinnedTensorRule("shared_expert", "Q4_K_M", "Protect shared expert residual path"),
            PinnedTensorRule("output", "Q6_K", "Maintain long-context output head calibration"),
        ),
        vram_envelopes_gib=(16, 24, 32, 48),
        vram_reserve_mib=1536,
        kv_headroom_ratio=0.30,
        eval_gates=EvalGateBounds(
            max_kld_delta=0.050,
            max_router_flip_rate=0.050,
            min_tool_json_validity=0.950,
            min_context_recall_64k=0.940,
            max_seed_std=0.008,
        ),
    ),
    "agentic-precision": OutcomeProfile(
        name="agentic-precision",
        description=(
            "Pins routers (ffn_gate_inp), shared experts, token_embd, and output at Q8_0+ "
            "with a >=99.5% tool-call JSON validity gate."
        ),
        default_target_bpw=4.65,
        target_bpw_min=3.75,
        target_bpw_max=6.50,
        allowed_ggml_types=(
            "IQ3_XS",
            "Q3_K_M",
            "IQ4_XS",
            "Q4_K_S",
            "Q4_K_M",
            "Q5_K_S",
            "Q5_K_M",
            "Q6_K",
            "Q8_0",
            "F16",
            "BF16",
        ),
        exotic_ggml_types_allowed=False,
        pinned_tensor_rules=(
            PinnedTensorRule("router", "Q8_0", "Pin ffn_gate_inp routers at Q8_0/BF16/F16"),
            PinnedTensorRule("shared_expert", "Q8_0", "Pin shared experts at Q8_0/BF16/F16"),
            PinnedTensorRule("token_embd", "Q8_0", "Pin token_embd at Q8_0/BF16/F16"),
            PinnedTensorRule("output", "Q8_0", "Pin output head at Q8_0/BF16/F16"),
            PinnedTensorRule("norm", "F16", "Preserve norm precision for JSON grammar stability"),
            PinnedTensorRule("mmproj", "F16", "Protect multimodal projector alignment"),
        ),
        vram_envelopes_gib=(24, 32, 48),
        vram_reserve_mib=1024,
        kv_headroom_ratio=0.22,
        eval_gates=EvalGateBounds(
            max_kld_delta=0.025,
            max_router_flip_rate=0.015,
            min_tool_json_validity=0.995,
            min_context_recall_64k=0.960,
            max_seed_std=0.004,
        ),
    ),
    "edge-laptop": OutcomeProfile(
        name="edge-laptop",
        description=(
            "Strict 8/16/24 GB VRAM envelope targets with >=1024 MiB OS/driver reserve "
            "and aggressive cold-expert compression."
        ),
        default_target_bpw=3.50,
        target_bpw_min=2.50,
        target_bpw_max=4.60,
        allowed_ggml_types=(
            "IQ2_XXS",
            "IQ2_XS",
            "Q2_K",
            "IQ3_XXS",
            "IQ3_XS",
            "Q3_K_S",
            "Q3_K_M",
            "IQ4_XS",
            "Q4_K_S",
            "Q4_K_M",
            "Q5_K_M",
            "Q6_K",
            "Q8_0",
            "F16",
            "BF16",
        ),
        exotic_ggml_types_allowed=False,
        pinned_tensor_rules=(
            PinnedTensorRule("router", "Q8_0", "Protect routing accuracy under tight VRAM"),
            PinnedTensorRule("norm", "F16", "Preserve layer norm precision"),
            PinnedTensorRule("mmproj", "F16", "Protect multimodal projector alignment"),
            PinnedTensorRule("token_embd", "Q4_K_M", "Floor token embeddings for edge footprint"),
            PinnedTensorRule("output", "Q6_K", "Maintain output logit calibration"),
            PinnedTensorRule("shared_expert", "Q4_K_M", "Protect shared expert capacity"),
        ),
        vram_envelopes_gib=(8, 16, 24),
        vram_reserve_mib=1024,
        kv_headroom_ratio=0.18,
        eval_gates=EvalGateBounds(
            max_kld_delta=0.060,
            max_router_flip_rate=0.060,
            min_tool_json_validity=0.940,
            min_context_recall_64k=0.900,
            max_seed_std=0.010,
        ),
    ),
}


def get_profile(name: str) -> OutcomeProfile:
    """Return a named outcome profile or raise KeyError with valid options."""
    if name not in PROFILES:
        valid = ", ".join(sorted(PROFILES))
        raise KeyError(f"Unknown RG-AMP profile '{name}'. Valid profiles: {valid}")
    return PROFILES[name]


def list_profiles() -> list[OutcomeProfile]:
    """Return all built-in profiles in stable deterministic order."""
    order = ("drop-in-safe", "max-context", "agentic-precision", "edge-laptop")
    return [PROFILES[name] for name in order]


def validate_profile_against_schema(profile: OutcomeProfile) -> None:
    """Validate an OutcomeProfile against `schemas/rgamp.profile.schema.json`."""
    schema = json.loads(PROFILE_SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.validate(instance=profile.to_dict(), schema=schema)
