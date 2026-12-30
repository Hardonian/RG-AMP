"""3-Baseline fair evaluation comparator and Phase 0 Go/No-Go kill gate.

Enforces fair comparison across three configurations at matched byte size:
1. `Q4_K_M + imatrix`
2. Stock `llama-quantize --imatrix --target-bpw --target-scoring measured`
3. `RG-AMP`

Exit codes:
- `0` (`GO`): RG-AMP beats Baseline #2 at matched byte size and meets all gates.
- `2` (`NO_GO` / `GATE_FAIL`): Kill gate triggered.

References:
- arXiv:2607.20981v1: Interface B/C coupled flip bound (`Delta_CQ >= Delta_Q + Delta_C - DQ*DC`).
- arXiv:2609.04748v3: Determinism pin (`--cache-ram 0`, `cache_prompt: false`).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rgamp.profiles import OutcomeProfile, get_profile

EXIT_GO = 0
EXIT_NO_GO = 2


def _mean_and_std(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return round(mean, 8), 0.0
    variance = sum((v - mean) ** 2 for v in values) / (n - 1)
    return round(mean, 8), round(math.sqrt(max(0.0, variance)), 8)


def compute_interface_bc_lower_bound(delta_q: float, delta_c: float) -> float:
    """Compute independence lower bound `Delta_Q + Delta_C - Delta_Q*Delta_C` (2607.20981v1)."""
    return round(delta_q + delta_c - (delta_q * delta_c), 8)


@dataclass(frozen=True)
class BaselineMetrics:
    """Measured (or explicitly synthetic) multi-seed metrics for one baseline."""

    name: str
    size_bytes: int
    bpw: float
    kld_seeds: tuple[float, ...]
    router_flip_rate_delta_q: float
    tool_json_validity_seeds: tuple[float, ...]
    context_recall_curve: dict[str, float]
    cache_ram_mib: int = 0
    cache_prompt: bool = False
    context_flip_rate_delta_c: float | None = None
    joint_flip_rate_delta_cq: float | None = None
    empirical_correlation_rho: float | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BaselineMetrics:
        return cls(
            name=str(data["name"]),
            size_bytes=int(data["size_bytes"]),
            bpw=float(data["bpw"]),
            kld_seeds=tuple(float(x) for x in data["kld_seeds"]),
            router_flip_rate_delta_q=float(data["router_flip_rate_delta_q"]),
            tool_json_validity_seeds=tuple(float(x) for x in data["tool_json_validity_seeds"]),
            context_recall_curve={
                str(k).lower(): float(v) for k, v in data.get("context_recall_curve", {}).items()
            },
            cache_ram_mib=int(data.get("cache_ram_mib", 0)),
            cache_prompt=bool(data.get("cache_prompt", False)),
            context_flip_rate_delta_c=(
                float(data["context_flip_rate_delta_c"])
                if data.get("context_flip_rate_delta_c") is not None
                else None
            ),
            joint_flip_rate_delta_cq=(
                float(data["joint_flip_rate_delta_cq"])
                if data.get("joint_flip_rate_delta_cq") is not None
                else None
            ),
            empirical_correlation_rho=(
                float(data["empirical_correlation_rho"])
                if data.get("empirical_correlation_rho") is not None
                else None
            ),
        )

    def summary_stats(self) -> dict[str, Any]:
        kld_mean, kld_std = _mean_and_std(self.kld_seeds)
        json_mean, json_std = _mean_and_std(self.tool_json_validity_seeds)
        interface_bc: dict[str, Any] | None = None
        if self.context_flip_rate_delta_c is not None and self.joint_flip_rate_delta_cq is not None:
            indep_bound = compute_interface_bc_lower_bound(
                self.router_flip_rate_delta_q,
                self.context_flip_rate_delta_c,
            )
            interface_bc = {
                "delta_q": self.router_flip_rate_delta_q,
                "delta_c": self.context_flip_rate_delta_c,
                "delta_cq_observed": self.joint_flip_rate_delta_cq,
                "delta_cq_independence_bound": indep_bound,
                "super_additive_excess": round(self.joint_flip_rate_delta_cq - indep_bound, 8),
                "empirical_correlation_rho": self.empirical_correlation_rho,
                "rho_note": "Empirical correlation rho is a measured input (never assumed zero).",
            }
        return {
            "name": self.name,
            "size_bytes": self.size_bytes,
            "bpw": self.bpw,
            "seed_count": len(self.kld_seeds),
            "kld_mean": kld_mean,
            "kld_std": kld_std,
            "router_flip_rate_delta_q": self.router_flip_rate_delta_q,
            "tool_json_validity_mean": json_mean,
            "tool_json_validity_std": json_std,
            "context_recall_curve": dict(self.context_recall_curve),
            "cache_ram_mib": self.cache_ram_mib,
            "cache_prompt": self.cache_prompt,
            "interface_bc": interface_bc,
        }


@dataclass(frozen=True)
class ThreeBaselineEvaluation:
    """Container for the mandatory 3-baseline fair comparison."""

    profile_name: str
    baseline_q4km_imatrix: BaselineMetrics
    baseline_stock_target_bpw: BaselineMetrics
    candidate_rgamp: BaselineMetrics
    synthetic: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ThreeBaselineEvaluation:
        return cls(
            profile_name=str(data.get("profile_name", "drop-in-safe")),
            baseline_q4km_imatrix=BaselineMetrics.from_dict(data["baseline_q4km_imatrix"]),
            baseline_stock_target_bpw=BaselineMetrics.from_dict(data["baseline_stock_target_bpw"]),
            candidate_rgamp=BaselineMetrics.from_dict(data["candidate_rgamp"]),
            synthetic=bool(data.get("synthetic", False)),
        )


@dataclass(frozen=True)
class GateCheck:
    """Single named pass/fail gate check."""

    name: str
    passed: bool
    observed: Any
    threshold: Any
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GateReport:
    """Complete 3-baseline comparison and Phase 0 Go/No-Go verdict."""

    verdict: str
    exit_code: int
    profile_name: str
    synthetic: bool
    kld_delta_vs_q4km: float
    kld_delta_vs_stock_target_bpw: float
    byte_mismatch_pct_vs_stock: float
    checks: tuple[GateCheck, ...]
    baselines: dict[str, dict[str, Any]]
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "exit_code": self.exit_code,
            "profile_name": self.profile_name,
            "synthetic": self.synthetic,
            "kld_delta_vs_q4km": self.kld_delta_vs_q4km,
            "kld_delta_vs_stock_target_bpw": self.kld_delta_vs_stock_target_bpw,
            "byte_mismatch_pct_vs_stock": self.byte_mismatch_pct_vs_stock,
            "checks": [c.to_dict() for c in self.checks],
            "baselines": self.baselines,
            "warnings": list(self.warnings),
        }


def _recall_at_64k(curve: dict[str, float]) -> float | None:
    for key in ("64k", "65536", "64k+", "64000"):
        if key in curve:
            return curve[key]
    return None


def evaluate_phase0_gate(
    evaluation: ThreeBaselineEvaluation,
    *,
    profile: OutcomeProfile | None = None,
    max_byte_mismatch_pct: float = 1.0,
    min_kld_improvement: float = 0.0,
) -> GateReport:
    """Run the 3-baseline comparator and Phase 0 Go/No-Go kill gate."""
    resolved_profile = profile or get_profile(evaluation.profile_name)
    b1 = evaluation.baseline_q4km_imatrix
    b2 = evaluation.baseline_stock_target_bpw
    rg = evaluation.candidate_rgamp

    b1_stats = b1.summary_stats()
    b2_stats = b2.summary_stats()
    rg_stats = rg.summary_stats()

    kld_delta_vs_b1 = round(rg_stats["kld_mean"] - b1_stats["kld_mean"], 8)
    kld_delta_vs_b2 = round(rg_stats["kld_mean"] - b2_stats["kld_mean"], 8)
    byte_mismatch_pct = round(
        abs(rg.size_bytes - b2.size_bytes) / max(1, b2.size_bytes) * 100.0,
        4,
    )

    checks: list[GateCheck] = []

    # 1. Determinism pin across all 3 baselines (arXiv:2609.04748v3).
    all_det_ok = all(b.cache_ram_mib == 0 and (b.cache_prompt is False) for b in (b1, b2, rg))
    checks.append(
        GateCheck(
            name="determinism_pin",
            passed=all_det_ok,
            observed={
                b.name: {"cache_ram_mib": b.cache_ram_mib, "cache_prompt": b.cache_prompt}
                for b in (b1, b2, rg)
            },
            threshold={"cache_ram_mib": 0, "cache_prompt": False},
            detail=(
                "All baselines must pin --cache-ram 0 and cache_prompt=false (arXiv:2609.04748v3)."
            ),
        )
    )

    # 2. Fair matched byte size against Baseline #2.
    size_matched = byte_mismatch_pct <= max_byte_mismatch_pct
    checks.append(
        GateCheck(
            name="byte_size_parity_vs_stock",
            passed=size_matched,
            observed=byte_mismatch_pct,
            threshold=f"<= {max_byte_mismatch_pct}%",
            detail=(
                f"RG-AMP ({rg.size_bytes:,} B) vs stock --target-bpw ({b2.size_bytes:,} B): "
                f"{byte_mismatch_pct:.3f}% mismatch."
            ),
        )
    )

    # 3. Core Phase 0 kill gate: RG-AMP MUST strictly beat Baseline #2 on KLD.
    beats_stock = rg_stats["kld_mean"] < (b2_stats["kld_mean"] - min_kld_improvement)
    checks.append(
        GateCheck(
            name="beats_stock_target_bpw_kld",
            passed=beats_stock,
            observed=rg_stats["kld_mean"],
            threshold=f"< {b2_stats['kld_mean'] - min_kld_improvement:.6f}",
            detail=(
                f"RG-AMP KLD ({rg_stats['kld_mean']:.6f}) vs stock --target-bpw --target-scoring "
                f"measured ({b2_stats['kld_mean']:.6f}); delta={kld_delta_vs_b2:+.6f}."
            ),
        )
    )

    # 4. Profile numeric bounds.
    gates = resolved_profile.eval_gates
    checks.append(
        GateCheck(
            name="profile_max_kld_delta",
            passed=rg_stats["kld_mean"] <= gates.max_kld_delta,
            observed=rg_stats["kld_mean"],
            threshold=f"<= {gates.max_kld_delta}",
            detail=f"Profile '{resolved_profile.name}' KLD ceiling.",
        )
    )
    checks.append(
        GateCheck(
            name="profile_max_router_flip_rate",
            passed=rg.router_flip_rate_delta_q <= gates.max_router_flip_rate,
            observed=rg.router_flip_rate_delta_q,
            threshold=f"<= {gates.max_router_flip_rate}",
            detail="MoE router flip rate Delta_Q ceiling.",
        )
    )
    checks.append(
        GateCheck(
            name="profile_min_tool_json_validity",
            passed=rg_stats["tool_json_validity_mean"] >= gates.min_tool_json_validity,
            observed=rg_stats["tool_json_validity_mean"],
            threshold=f">= {gates.min_tool_json_validity}",
            detail="Multi-seed tool-call JSON validity floor.",
        )
    )
    recall_64k = _recall_at_64k(rg.context_recall_curve)
    recall_passed = recall_64k is not None and recall_64k >= gates.min_context_recall_64k
    checks.append(
        GateCheck(
            name="profile_min_context_recall_64k",
            passed=recall_passed,
            observed=recall_64k,
            threshold=f">= {gates.min_context_recall_64k}",
            detail="64K+ context needle recall floor.",
        )
    )
    checks.append(
        GateCheck(
            name="profile_max_seed_std",
            passed=rg_stats["kld_std"] <= gates.max_seed_std,
            observed=rg_stats["kld_std"],
            threshold=f"<= {gates.max_seed_std}",
            detail="Multi-seed KLD standard deviation ceiling.",
        )
    )

    warnings: list[str] = []
    if evaluation.synthetic:
        warnings.append(
            "SYNTHETIC FIXTURE EVALUATION: Metrics are synthetic CPU-only test data; "
            "real EPYC 3-seed hardware runs are required to clear Phase 0."
        )
    if (
        rg_stats["interface_bc"] is not None
        and rg_stats["interface_bc"]["super_additive_excess"] > 0
    ):
        warnings.append(
            "Observed Interface B/C joint flip rate Delta_CQ exceeds the independence lower bound "
            "(arXiv:2607.20981v1); inspect empirical correlation rho and coupled group precision."
        )

    all_passed = all(c.passed for c in checks)
    return GateReport(
        verdict="GO" if all_passed else "NO_GO",
        exit_code=EXIT_GO if all_passed else EXIT_NO_GO,
        profile_name=resolved_profile.name,
        synthetic=evaluation.synthetic,
        kld_delta_vs_q4km=kld_delta_vs_b1,
        kld_delta_vs_stock_target_bpw=kld_delta_vs_b2,
        byte_mismatch_pct_vs_stock=byte_mismatch_pct,
        checks=tuple(checks),
        baselines={
            "baseline_q4km_imatrix": b1_stats,
            "baseline_stock_target_bpw": b2_stats,
            "candidate_rgamp": rg_stats,
        },
        warnings=tuple(warnings),
    )


def load_evaluation_json(path: Path) -> ThreeBaselineEvaluation:
    """Load a 3-baseline evaluation JSON file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return ThreeBaselineEvaluation.from_dict(data)
