"""Isolated FEED hidden-state boundary normal synthesis (pure NumPy research interface).

CRITICAL ARCHITECTURAL BOUNDARY (Dec 26 Verification Dossier Patch #2):
- FEED (`arXiv:2612.29854v1`, `njustwhj/FEED-MoE`) operates strictly in **hidden-state
  activation space** (`v_ij in R^d`), NOT discrete token IDs fed to stock `llama-imatrix`.
- This module is intentionally isolated under `rgamp.experimental` to keep hidden-state
  activation synthesis cleanly separated from stock text `llama-imatrix --dkl-probe`.

Core equations implemented:
- Router decision boundary normal: `d_{ij} = w_i - w_j`
- RMSNorm gain transform: forward `g * d_{ij}` (pre-gain sensitivity) and inverse pull-back
  `d_{ij} / safe(g)` so `d_{ij}^T (g * u) = (g * d_{ij})^T u`.
- Top-K router membership verification: `i in TopKRouter(v_{ij})` with positive margin
  `(w_i - w_j)^T v_{ij} > 0`.

Reference:
- arXiv:2612.29854v1 (FEED: Feature-space Expert Boundary Exploration for MoE Quantization).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

CALIBRATION_SPACE = "hidden_state_activation"
COMPATIBLE_WITH_STOCK_LLAMA_IMATRIX_TOKENS = False


@dataclass(frozen=True)
class TopKMembershipCheck:
    """Verification of `i in TopKRouter(v_{ij})` and boundary logit margin."""

    expert_i: int
    expert_j: int | None
    k: int
    in_topk: bool
    expert_i_rank: int
    logit_i: float
    logit_j: float | None
    margin_ij: float | None
    topk_indices: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["topk_indices"] = list(self.topk_indices)
        return payload


@dataclass(frozen=True)
class FeedBoundaryProbe:
    """Single synthesized hidden-state probe near the expert-i / expert-j router boundary."""

    expert_i: int
    expert_j: int
    v_ij: NDArray[np.float64]
    d_ij: NDArray[np.float64]
    unit_d_ij: NDArray[np.float64]
    gain_transformed_normal: NDArray[np.float64] | None
    margin_ij: float
    membership: TopKMembershipCheck
    calibration_space: str = CALIBRATION_SPACE


def rmsnorm(
    hidden_states: NDArray[np.float64],
    rmsnorm_weight: NDArray[np.float64],
    *,
    eps: float = 1e-6,
) -> NDArray[np.float64]:
    """Compute RMSNorm(x; g) = g * x / sqrt(mean(x^2) + eps) along the last axis."""
    x = np.asarray(hidden_states, dtype=np.float64)
    g = np.asarray(rmsnorm_weight, dtype=np.float64)
    if x.shape[-1] != g.shape[0]:
        raise ValueError(f"RMSNorm dimension mismatch: hidden={x.shape[-1]} vs weight={g.shape[0]}")
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return np.asarray((x / rms) * g, dtype=np.float64)


def compute_router_decision_normal(
    router_weights: NDArray[np.float64],
    expert_i: int,
    expert_j: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute router boundary normal `d_{ij} = w_i - w_j` and its unit vector."""
    w = np.asarray(router_weights, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError(f"router_weights must be 2D (n_experts, hidden_dim); got shape {w.shape}")
    n_experts = w.shape[0]
    if not (0 <= expert_i < n_experts and 0 <= expert_j < n_experts):
        raise IndexError(
            f"Expert indices ({expert_i}, {expert_j}) out of range for n_experts={n_experts}."
        )
    if expert_i == expert_j:
        raise ValueError("expert_i and expert_j must be distinct experts.")

    d_ij = w[expert_i] - w[expert_j]
    norm = float(np.linalg.norm(d_ij))
    if norm <= 1e-12:
        raise ValueError(
            f"Degenerate router normal for experts ({expert_i}, {expert_j}): ||w_i - w_j||_2 ~ 0."
        )
    return d_ij, d_ij / norm


def apply_rmsnorm_gain_transform(
    normal_vec: NDArray[np.float64],
    rmsnorm_weight: NDArray[np.float64],
    *,
    inverse: bool = False,
    eps: float = 1e-6,
) -> NDArray[np.float64]:
    """Transform a router normal across RMSNorm gain `g`.

    - `inverse=False` (default): returns `g * d_{ij}`, satisfying
      `(g * d_{ij})^T u == d_{ij}^T (g * u)` for normalized pre-gain activations `u = x / rms(x)`.
    - `inverse=True`: returns safe pull-back `d_{ij} / g` so multiplying by `g` recovers `d_{ij}`.
    """
    d = np.asarray(normal_vec, dtype=np.float64)
    g = np.asarray(rmsnorm_weight, dtype=np.float64)
    if d.shape != g.shape:
        raise ValueError(f"Shape mismatch: normal_vec={d.shape} vs rmsnorm_weight={g.shape}")
    if not inverse:
        return g * d
    safe_g = np.where(np.abs(g) < eps, np.where(g >= 0.0, eps, -eps), g)
    return np.asarray(d / safe_g, dtype=np.float64)


def topk_router(
    hidden_states: NDArray[np.float64],
    router_weights: NDArray[np.float64],
    k: int,
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate linear MoE TopKRouter(v) returning (topk_indices, topk_probs, full_logits)."""
    v = np.asarray(hidden_states, dtype=np.float64)
    w = np.asarray(router_weights, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError(f"router_weights must be 2D; got {w.shape}")
    n_experts = w.shape[0]
    if not (1 <= k <= n_experts):
        raise ValueError(f"k must satisfy 1 <= k <= {n_experts}; got {k}")

    squeeze = v.ndim == 1
    v_2d = v[None, :] if squeeze else v
    logits = v_2d @ w.T  # (batch, n_experts)

    # Stable descending sort by logit (tie-break by lower expert index).
    order = np.argsort(-logits, axis=-1, kind="mergesort")
    topk_idx = order[:, :k].astype(np.int64)
    topk_logits = np.take_along_axis(logits, topk_idx, axis=-1)
    shifted = topk_logits - np.max(topk_logits, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    topk_probs = exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)

    if squeeze:
        return topk_idx[0], topk_probs[0], logits[0]
    return topk_idx, topk_probs, logits


def verify_topk_membership(
    v_ij: NDArray[np.float64],
    router_weights: NDArray[np.float64],
    expert_i: int,
    k: int,
    *,
    expert_j: int | None = None,
) -> TopKMembershipCheck:
    """Verify whether `expert_i in TopKRouter(v_{ij})` and compute exact margin & rank."""
    topk_idx, _probs, logits = topk_router(v_ij, router_weights, k)
    ranked = np.argsort(-logits, kind="mergesort")
    rank_positions = np.where(ranked == expert_i)[0]
    rank = int(rank_positions[0])
    in_topk = bool(expert_i in set(int(idx) for idx in topk_idx.tolist()))

    logit_i = float(logits[expert_i])
    logit_j = float(logits[expert_j]) if expert_j is not None else None
    margin_ij = (logit_i - logit_j) if logit_j is not None else None

    return TopKMembershipCheck(
        expert_i=expert_i,
        expert_j=expert_j,
        k=k,
        in_topk=in_topk,
        expert_i_rank=rank,
        logit_i=round(logit_i, 10),
        logit_j=round(logit_j, 10) if logit_j is not None else None,
        margin_ij=round(margin_ij, 10) if margin_ij is not None else None,
        topk_indices=tuple(int(idx) for idx in topk_idx.tolist()),
    )


def synthesize_boundary_probe(
    base_hidden: NDArray[np.float64],
    router_weights: NDArray[np.float64],
    expert_i: int,
    expert_j: int,
    *,
    k: int = 2,
    margin: float = 0.05,
    rmsnorm_weight: NDArray[np.float64] | None = None,
    max_steps: int = 32,
) -> FeedBoundaryProbe:
    """Synthesize hidden-state probe `v_{ij}` near `(i, j)` boundary (`i in TopKRouter(v_{ij})`).

    1. Computes `d_{ij} = w_i - w_j`.
    2. Projects `base_hidden` onto the half-space `(w_i - w_j)^T v = margin > 0`.
    3. If other experts suppress `i` below Top-K, boosts along `(w_i + w_j)` orthogonal
       to `d_{ij}` (preserving exact boundary margin) until `i in TopKRouter(v_{ij})`.
    """
    if margin <= 0.0:
        raise ValueError("margin must be strictly positive.")

    v0 = np.asarray(base_hidden, dtype=np.float64).copy()
    w = np.asarray(router_weights, dtype=np.float64)
    if v0.ndim != 1 or v0.shape[0] != w.shape[1]:
        raise ValueError(
            f"base_hidden shape {v0.shape} incompatible with router_weights shape {w.shape}."
        )

    d_ij, unit_d_ij = compute_router_decision_normal(w, expert_i, expert_j)
    gain_normal = (
        apply_rmsnorm_gain_transform(d_ij, rmsnorm_weight, inverse=False)
        if rmsnorm_weight is not None
        else None
    )

    # Exact orthogonal projection onto hyperplane d_{ij}^T v = margin.
    denom = float(np.dot(d_ij, d_ij))
    current_dot = float(np.dot(d_ij, v0))
    v = v0 + ((margin - current_dot) / denom) * d_ij

    membership = verify_topk_membership(v, w, expert_i, k, expert_j=expert_j)
    if not membership.in_topk:
        # Boost along (w_i + w_j) orthogonalized against d_{ij} so d_{ij}^T v stays exact == margin.
        pair_sum = w[expert_i] + w[expert_j]
        ortho_boost = pair_sum - (float(np.dot(pair_sum, d_ij)) / denom) * d_ij
        boost_norm = float(np.linalg.norm(ortho_boost))
        if boost_norm <= 1e-12:
            ortho_boost = w[expert_i]
            boost_norm = max(float(np.linalg.norm(ortho_boost)), 1e-12)
        ortho_dir = ortho_boost / boost_norm

        step_size = max(1.0, float(np.linalg.norm(v))) * 0.5
        for _ in range(max_steps):
            v = v + step_size * ortho_dir
            # Re-pin exact positive margin along d_{ij}.
            dot_now = float(np.dot(d_ij, v))
            if dot_now < margin:
                v = v + ((margin - dot_now) / denom) * d_ij
            membership = verify_topk_membership(v, w, expert_i, k, expert_j=expert_j)
            if membership.in_topk:
                break
            step_size *= 1.5

    actual_margin = float(np.dot(d_ij, v))
    return FeedBoundaryProbe(
        expert_i=expert_i,
        expert_j=expert_j,
        v_ij=v,
        d_ij=d_ij,
        unit_d_ij=unit_d_ij,
        gain_transformed_normal=gain_normal,
        margin_ij=round(actual_margin, 10),
        membership=membership,
    )
