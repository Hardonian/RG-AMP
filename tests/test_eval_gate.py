"""Tests for the 3-baseline comparator and Phase 0 Go/No-Go kill gate (exit 0 vs 2)."""

from __future__ import annotations

import pytest

from rgamp.eval_gate import (
    EXIT_GO,
    EXIT_NO_GO,
    BaselineMetrics,
    ThreeBaselineEvaluation,
    compute_interface_bc_lower_bound,
    evaluate_phase0_gate,
)


def _make_synthetic_eval(
    *,
    rgamp_klds: tuple[float, ...] = (0.0110, 0.0114, 0.0112),
    stock_klds: tuple[float, ...] = (0.0165, 0.0169, 0.0167),
    rgamp_bytes: int = 20_000_000_000,
    stock_bytes: int = 20_050_000_000,
    rgamp_json_valid: tuple[float, ...] = (0.997, 0.996, 0.998),
    rgamp_cache_ram: int = 0,
    rgamp_cache_prompt: bool = False,
) -> ThreeBaselineEvaluation:
    return ThreeBaselineEvaluation(
        profile_name="agentic-precision",
        synthetic=True,
        baseline_q4km_imatrix=BaselineMetrics(
            name="baseline_q4km_imatrix",
            size_bytes=20_900_000_000,
            bpw=4.85,
            kld_seeds=(0.0220, 0.0224, 0.0222),
            router_flip_rate_delta_q=0.028,
            tool_json_validity_seeds=(0.985, 0.986, 0.984),
            context_recall_curve={"8k": 0.98, "16k": 0.97, "32k": 0.95, "64k": 0.94},
            cache_ram_mib=0,
            cache_prompt=False,
        ),
        baseline_stock_target_bpw=BaselineMetrics(
            name="baseline_stock_target_bpw",
            size_bytes=stock_bytes,
            bpw=4.65,
            kld_seeds=stock_klds,
            router_flip_rate_delta_q=0.019,
            tool_json_validity_seeds=(0.991, 0.992, 0.990),
            context_recall_curve={"8k": 0.99, "16k": 0.98, "32k": 0.97, "64k": 0.96},
            cache_ram_mib=0,
            cache_prompt=False,
        ),
        candidate_rgamp=BaselineMetrics(
            name="candidate_rgamp",
            size_bytes=rgamp_bytes,
            bpw=4.64,
            kld_seeds=rgamp_klds,
            router_flip_rate_delta_q=0.010,
            context_flip_rate_delta_c=0.012,
            joint_flip_rate_delta_cq=0.024,
            empirical_correlation_rho=0.18,
            tool_json_validity_seeds=rgamp_json_valid,
            context_recall_curve={"8k": 0.995, "16k": 0.990, "32k": 0.980, "64k": 0.975},
            cache_ram_mib=rgamp_cache_ram,
            cache_prompt=rgamp_cache_prompt,
        ),
    )


def test_eval_gate_passes_go_exit_0_when_rgamp_beats_stock_at_matched_size() -> None:
    report = evaluate_phase0_gate(_make_synthetic_eval())
    assert report.verdict == "GO"
    assert report.exit_code == EXIT_GO
    assert report.kld_delta_vs_stock_target_bpw < 0.0
    assert report.synthetic is True
    assert any("SYNTHETIC" in w for w in report.warnings)

    # Verify Interface B/C lower bound math and empirical correlation rho tracking.
    ibc = report.baselines["candidate_rgamp"]["interface_bc"]
    expected_bound = compute_interface_bc_lower_bound(0.010, 0.012)
    assert ibc["delta_cq_independence_bound"] == pytest.approx(expected_bound)
    assert ibc["empirical_correlation_rho"] == pytest.approx(0.18)
    assert ibc["super_additive_excess"] > 0.0


def test_eval_gate_fails_nogo_exit_2_when_rgamp_loses_to_stock_baseline() -> None:
    ev = _make_synthetic_eval(
        rgamp_klds=(0.0180, 0.0182, 0.0181),
        stock_klds=(0.0165, 0.0167, 0.0166),
    )
    report = evaluate_phase0_gate(ev)
    assert report.verdict == "NO_GO"
    assert report.exit_code == EXIT_NO_GO
    failed = {c.name for c in report.checks if not c.passed}
    assert "beats_stock_target_bpw_kld" in failed


def test_eval_gate_fails_nogo_on_byte_mismatch_cache_violation_or_json_validity() -> None:
    # Byte mismatch > 1%
    r_size = evaluate_phase0_gate(
        _make_synthetic_eval(rgamp_bytes=21_000_000_000, stock_bytes=20_000_000_000)
    )
    assert r_size.exit_code == EXIT_NO_GO
    assert any(c.name == "byte_size_parity_vs_stock" and not c.passed for c in r_size.checks)

    # Prompt cache enabled (determinism violation)
    r_cache = evaluate_phase0_gate(_make_synthetic_eval(rgamp_cache_ram=8192))
    assert r_cache.exit_code == EXIT_NO_GO
    assert any(c.name == "determinism_pin" and not c.passed for c in r_cache.checks)

    r_prompt = evaluate_phase0_gate(_make_synthetic_eval(rgamp_cache_prompt=True))
    assert r_prompt.exit_code == EXIT_NO_GO

    # Tool-call JSON validity below 0.995 for agentic-precision
    r_json = evaluate_phase0_gate(_make_synthetic_eval(rgamp_json_valid=(0.980, 0.981, 0.979)))
    assert r_json.exit_code == EXIT_NO_GO
    assert any(c.name == "profile_min_tool_json_validity" and not c.passed for c in r_json.checks)
