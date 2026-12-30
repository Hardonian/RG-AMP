"""Pure-NumPy unit tests for isolated FEED hidden-state boundary math (arXiv:2612.29854v1)."""

from __future__ import annotations

import numpy as np
import pytest

from rgamp.experimental.feed_activation import (
    CALIBRATION_SPACE,
    COMPATIBLE_WITH_STOCK_LLAMA_IMATRIX_TOKENS,
    apply_rmsnorm_gain_transform,
    compute_router_decision_normal,
    rmsnorm,
    synthesize_boundary_probe,
    verify_topk_membership,
)


def test_feed_module_explicitly_declares_hidden_state_activation_space() -> None:
    assert CALIBRATION_SPACE == "hidden_state_activation"
    assert COMPATIBLE_WITH_STOCK_LLAMA_IMATRIX_TOKENS is False


def test_router_decision_normal_and_rmsnorm_gain_transform_identity() -> None:
    rng = np.random.default_rng(2026)
    router_weights = rng.normal(size=(8, 16))
    rmsnorm_gain = rng.uniform(0.5, 2.0, size=(16,))
    hidden_x = rng.normal(size=(16,))

    d_ij, unit_d_ij = compute_router_decision_normal(router_weights, expert_i=2, expert_j=5)
    np.testing.assert_allclose(d_ij, router_weights[2] - router_weights[5])
    assert float(np.linalg.norm(unit_d_ij)) == pytest.approx(1.0, abs=1e-12)

    # Exact identity: (g * d_ij)^T (x / rms(x)) == d_ij^T RMSNorm(x; g)
    gain_d = apply_rmsnorm_gain_transform(d_ij, rmsnorm_gain, inverse=False)
    rms = float(np.sqrt(np.mean(hidden_x * hidden_x) + 1e-6))
    lhs = float(np.dot(gain_d, hidden_x / rms))
    rhs = float(np.dot(d_ij, rmsnorm(hidden_x, rmsnorm_gain, eps=1e-6)))
    assert lhs == pytest.approx(rhs, rel=1e-9, abs=1e-9)

    # Inverse pull-back recovers d_ij when multiplied back by g.
    inv_d = apply_rmsnorm_gain_transform(d_ij, rmsnorm_gain, inverse=True)
    np.testing.assert_allclose(inv_d * rmsnorm_gain, d_ij, rtol=1e-9, atol=1e-9)


def test_synthesize_boundary_probe_enforces_positive_margin_and_topk_membership() -> None:
    rng = np.random.default_rng(42)
    router_weights = rng.normal(size=(8, 32))
    rmsnorm_gain = rng.uniform(0.75, 1.5, size=(32,))

    # Start from a hidden state favoring experts 0 & 1 and actively opposing expert 3.
    base_hidden = (
        5.0 * router_weights[0]
        + 5.0 * router_weights[1]
        - 3.0 * router_weights[3]
        + 0.1 * rng.normal(size=(32,))
    )
    initial_check = verify_topk_membership(base_hidden, router_weights, expert_i=3, k=2, expert_j=6)
    assert initial_check.in_topk is False

    probe = synthesize_boundary_probe(
        base_hidden,
        router_weights,
        expert_i=3,
        expert_j=6,
        k=2,
        margin=0.1,
        rmsnorm_weight=rmsnorm_gain,
    )

    assert probe.calibration_space == "hidden_state_activation"
    assert probe.gain_transformed_normal is not None
    # Positive projection sign: (w_3 - w_6)^T v_36 > 0
    assert float(np.dot(probe.d_ij, probe.v_ij)) > 0.0
    assert probe.margin_ij >= 0.1 - 1e-6
    # Expert 3 must be in TopKRouter(v_36)
    assert probe.membership.in_topk is True
    assert 3 in probe.membership.topk_indices
