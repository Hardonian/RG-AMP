"""Tests for exact HiGHS MCKP solver, Interface B/C coupling, anchored regexes, and layer split."""

from __future__ import annotations

import itertools
import re

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rgamp.gguf_inspector import (
    ModelInspectionReport,
    classify_tensor,
    inspect_tensor_specs,
)
from rgamp.hardware import parse_nvidia_smi_csv
from rgamp.policy import check_outlier_injection_sanity
from rgamp.profiles import (
    EXOTIC_GGML_TYPES,
    GGML_TYPES,
    ExoticTypeError,
    check_ggml_type_compatibility,
    estimate_tensor_bytes,
    get_profile,
    list_profiles,
    validate_profile_against_schema,
)
from rgamp.sensitivity import (
    SensitivityDataset,
    TensorSensitivity,
    compute_expert_coverage_entropy,
)
from rgamp.solver import (
    InfeasibleBudgetError,
    RegexCollisionError,
    solve_mckp,
    verify_anchored_regex_rules,
)
from tests.conftest import MOCK_EPYC_NVIDIA_SMI_CSV


def test_all_builtin_profiles_validate_against_json_schema() -> None:
    profiles = list_profiles()
    assert len(profiles) == 4
    for profile in profiles:
        validate_profile_against_schema(profile)
        assert profile.exotic_ggml_types_allowed is False
        for qtype in profile.allowed_ggml_types:
            assert qtype not in EXOTIC_GGML_TYPES


def test_exotic_ggml_types_blocked_by_default_and_warn_on_opt_in() -> None:
    for exotic in ("TQ1_0", "PTQ1_0", "MXFP4_MOE", "IQ1_S"):
        with pytest.raises(ExoticTypeError):
            check_ggml_type_compatibility(["Q4_K_M", exotic], allow_exotic=False)

        compat = check_ggml_type_compatibility(["Q4_K_M", exotic], allow_exotic=True)
        assert compat.compatible_drop_in is False
        assert exotic in compat.exotic_types_found
        assert any("Ollama" in w or "LM Studio" in w for w in compat.warnings)


def test_mckp_matches_brute_force_global_optimum() -> None:
    """Verify HiGHS MILP matches exact brute-force enumeration on a small synthetic model."""
    tensors = [
        classify_tensor("blk.0.ffn_gate_exps.weight", (4, 64, 64), "F16", n_layers=2),
        classify_tensor("blk.0.ffn_up_exps.weight", (4, 64, 64), "F16", n_layers=2),
        classify_tensor("blk.1.ffn_gate_exps.weight", (4, 64, 64), "F16", n_layers=2),
        classify_tensor("blk.1.ffn_down_exps.weight", (4, 64, 64), "F16", n_layers=2),
    ]
    model = inspect_tensor_specs(tensors, synthetic=True)
    candidates = ("Q3_K_M", "Q4_K_M", "Q6_K")

    sens_entries = {
        tensors[0].name: TensorSensitivity(tensors[0].name, base_sensitivity=10.0),
        tensors[1].name: TensorSensitivity(tensors[1].name, base_sensitivity=1.0),
        tensors[2].name: TensorSensitivity(tensors[2].name, base_sensitivity=7.0),
        tensors[3].name: TensorSensitivity(tensors[3].name, base_sensitivity=0.5),
    }
    sens = SensitivityDataset(
        source="synthetic",
        synthetic=True,
        tensors=sens_entries,
        layer_expert_counts={},
        coverage_report=compute_expert_coverage_entropy({}),
        outlier_report=check_outlier_injection_sanity([10.0, 1.0, 7.0, 0.5]),
    )

    profile = get_profile("drop-in-safe")
    target_bpw = 4.90
    res = solve_mckp(
        model,
        sens,
        profile,
        target_bpw=target_bpw,
        allowed_types_override=candidates,
        couple_interface_bc=False,
    )
    budget_bytes = res.telemetry.requested_bytes

    # Brute-force optimum over 3^4 = 81 combinations.
    best_cost = float("inf")
    for combo in itertools.product(candidates, repeat=len(tensors)):
        total_bytes = sum(
            estimate_tensor_bytes(t.n_elements, qt) for t, qt in zip(tensors, combo, strict=True)
        )
        if total_bytes <= budget_bytes:
            cost = sum(
                sens.cost_for_tensor(t.name, qt) for t, qt in zip(tensors, combo, strict=True)
            )
            if cost < best_cost:
                best_cost = cost

    assert res.telemetry.achieved_bytes <= budget_bytes
    assert res.telemetry.total_kl_objective == pytest.approx(best_cost, abs=1e-7)


@given(
    sens_vals=st.lists(
        st.floats(min_value=0.1, max_value=20.0, allow_nan=False), min_size=4, max_size=4
    ),
    target_bpw=st.floats(min_value=4.2, max_value=6.2, allow_nan=False),
)
@settings(max_examples=20, deadline=None)
def test_mckp_property_respects_budget_and_determinism(
    sens_vals: list[float], target_bpw: float
) -> None:
    tensors = [
        classify_tensor(f"blk.{i}.ffn_gate_exps.weight", (2, 64, 64), "F16", n_layers=4)
        for i in range(4)
    ]
    model = inspect_tensor_specs(tensors, synthetic=True)
    entries = {
        t.name: TensorSensitivity(t.name, base_sensitivity=v)
        for t, v in zip(tensors, sens_vals, strict=True)
    }
    sens = SensitivityDataset(
        source="synthetic",
        synthetic=True,
        tensors=entries,
        layer_expert_counts={},
        coverage_report=compute_expert_coverage_entropy({}),
        outlier_report=check_outlier_injection_sanity(sens_vals),
    )
    profile = get_profile("drop-in-safe")
    r1 = solve_mckp(model, sens, profile, target_bpw=target_bpw, couple_interface_bc=False)
    r2 = solve_mckp(model, sens, profile, target_bpw=target_bpw, couple_interface_bc=False)

    assert r1.telemetry.achieved_bytes <= r1.telemetry.requested_bytes
    assert r1.anchored_regex_lines == r2.anchored_regex_lines
    assert [(a.tensor_name, a.ggml_type) for a in r1.allocations] == [
        (a.tensor_name, a.ggml_type) for a in r2.allocations
    ]


def test_interface_bc_coupling_and_pinned_tensor_floors(
    synthetic_model_report: ModelInspectionReport,
    synthetic_sensitivity_dataset: SensitivityDataset,
) -> None:
    profile = get_profile("agentic-precision")
    result = solve_mckp(
        synthetic_model_report,
        synthetic_sensitivity_dataset,
        profile,
        target_bpw=5.2,
        couple_interface_bc=True,
    )

    assert result.telemetry.coupled_group_count == synthetic_model_report.n_layers
    by_group: dict[str, set[str]] = {}
    for alloc in result.allocations:
        if alloc.coupled_group_id:
            by_group.setdefault(alloc.coupled_group_id, set()).add(alloc.ggml_type)
        # Verify strict agentic-precision pinning rules.
        if alloc.role in {"router", "shared_expert", "token_embd", "output"}:
            assert GGML_TYPES[alloc.ggml_type].precision_rank >= GGML_TYPES["Q8_0"].precision_rank
        if alloc.role in {"norm", "mmproj"}:
            assert GGML_TYPES[alloc.ggml_type].precision_rank >= GGML_TYPES["F16"].precision_rank

    # Every Interface B/C coupled group assigns a single uniform ggml_type across its members.
    assert all(len(types) == 1 for types in by_group.values())


def test_anchored_regex_collision_freedom_and_rejection(
    synthetic_model_report: ModelInspectionReport,
    synthetic_sensitivity_dataset: SensitivityDataset,
) -> None:
    profile = get_profile("drop-in-safe")
    result = solve_mckp(
        synthetic_model_report,
        synthetic_sensitivity_dataset,
        profile,
        target_bpw=5.5,
    )

    # Ensure blk.0 and blk.10 and blk.11 all exist and every emitted rule matches exactly 1 tensor.
    names = [t.name for t in synthetic_model_report.tensors]
    assert any(n.startswith("blk.0.") for n in names)
    assert any(n.startswith("blk.10.") for n in names)
    assert any(n.startswith("blk.11.") for n in names)

    for line in result.anchored_regex_lines:
        pat, _ = line.rsplit("=", 1)
        assert pat.startswith("^") and pat.endswith("$")
        matches = [n for n in names if re.search(pat, n)]
        assert len(matches) == 1

    # Unanchored blk.0 colliding with blk.10 MUST be rejected.
    with pytest.raises(RegexCollisionError, match="Unanchored"):
        verify_anchored_regex_rules(["blk.0=Q4_K_M"], synthetic_model_report.tensors, profile)

    # Broad anchored wildcard causing multi-tensor collision MUST be rejected.
    with pytest.raises(RegexCollisionError, match="collision"):
        verify_anchored_regex_rules(
            [r"^blk\.1\d?\.ffn_gate_exps\.weight$=Q4_K_M"],
            synthetic_model_report.tensors,
            profile,
        )

    # Downgrading a protected router below Q8_0 MUST be rejected.
    with pytest.raises(RegexCollisionError, match="Protected tensor"):
        verify_anchored_regex_rules(
            [r"^blk\.0\.ffn_gate_inp\.weight$=Q3_K_M"],
            synthetic_model_report.tensors,
            profile,
        )


def test_infeasible_budget_error_is_actionable(
    synthetic_model_report: ModelInspectionReport,
    synthetic_sensitivity_dataset: SensitivityDataset,
) -> None:
    profile = get_profile("agentic-precision")
    with pytest.raises(InfeasibleBudgetError) as exc_info:
        solve_mckp(
            synthetic_model_report,
            synthetic_sensitivity_dataset,
            profile,
            target_bpw=1.50,
        )
    err = exc_info.value
    assert err.min_feasible_bpw > err.requested_bpw
    assert err.min_feasible_bytes > err.requested_bytes
    assert "Minimum feasible budget" in str(err)


def test_diff_report_zero_silent_omissions_and_layer_split_plan(
    synthetic_model_report: ModelInspectionReport,
    synthetic_sensitivity_dataset: SensitivityDataset,
) -> None:
    gpus = parse_nvidia_smi_csv(MOCK_EPYC_NVIDIA_SMI_CSV, cuda_version="12.6")
    profile = get_profile("max-context")
    result = solve_mckp(
        synthetic_model_report,
        synthetic_sensitivity_dataset,
        profile,
        target_bpw=4.30,
        gpus=gpus,
    )

    diff = result.diff_report
    assert diff.total_tensors == len(synthetic_model_report.tensors)
    assert diff.upgraded_count + diff.downgraded_count + diff.unchanged_count == diff.total_tensors
    assert len(diff.entries) == diff.total_tensors

    assert result.layer_split_plan is not None
    split = result.layer_split_plan
    assert split.split_mode == "layer"
    assert split.llama_cpp_args[:3] == ("-sm", "layer", "-ts")
    assert sum(split.layer_counts) == synthetic_model_report.n_layers
    assert split.fits_all_layers is True
    assert split.host_ram_ple_mib > 0.0
    # Verify V100 GPU0 preserves >=2048 MiB min_free_headroom_mib.
    v100_alloc = split.per_gpu[0]
    assert v100_alloc.sm_arch == "sm_70"
    assert v100_alloc.min_free_headroom_mib >= 2048
    assert v100_alloc.cuda_context_overhead_mib >= 300


def test_b13805_tensor_type_file_omits_comments_uses_ggml_names_and_skips_1d_f32() -> None:
    """Verify all 3 llama.cpp b13805 --tensor-type-file compatibility fixes."""
    tensors = [
        classify_tensor("blk.0.attn_norm.weight", (2560,), "F32", n_layers=2),
        classify_tensor("blk.0.ssm_a", (32,), "F32", n_layers=2),
        classify_tensor("blk.0.ssm_dt.bias", (32,), "F32", n_layers=2),
        classify_tensor("blk.0.attn_q.weight", (2560, 2560), "BF16", n_layers=2),
        classify_tensor("blk.0.attn_output.weight", (2560, 2560), "BF16", n_layers=2),
        classify_tensor("blk.0.ffn_gate.weight", (2560, 9216), "BF16", n_layers=2),
        classify_tensor("blk.0.ffn_up.weight", (2560, 9216), "BF16", n_layers=2),
    ]
    model = inspect_tensor_specs(tensors, synthetic=True)
    sens = SensitivityDataset(
        source="dkl_probe_measured",
        synthetic=True,
        tensors={
            "blk.0.attn_q.weight": TensorSensitivity("blk.0.attn_q.weight", 0.005),
            "blk.0.attn_output.weight": TensorSensitivity("blk.0.attn_output.weight", 0.004),
            "blk.0.ffn_gate.weight": TensorSensitivity("blk.0.ffn_gate.weight", 0.001),
            "blk.0.ffn_up.weight": TensorSensitivity("blk.0.ffn_up.weight", 0.0005),
        },
        layer_expert_counts={},
        coverage_report=compute_expert_coverage_entropy({}),
        outlier_report=check_outlier_injection_sanity([0.005, 0.004, 0.001, 0.0005]),
    )

    profile = get_profile("drop-in-safe")
    result = solve_mckp(
        model,
        sens,
        profile,
        target_bpw=4.30,
        allowed_types_override=("IQ3_XS", "Q4_K_M", "Q5_K_M", "Q8_0"),
        couple_interface_bc=True,
    )

    # (a) Rendered --tensor-type-file has zero '#' comment lines.
    rendered = result.render_tensor_type_file()
    lines = [line for line in rendered.splitlines() if line.strip()]
    assert len(lines) == 4
    assert all(not line.lstrip().startswith("#") for line in lines)

    # (b) Emitted values are lowercase b13805 ggml_type_name() strings (never Q5_K_M / IQ3_XS).
    valid_b13805_names = {"iq3_s", "q4_K", "q5_K", "q8_0", "f16", "bf16", "f32"}
    for line in lines:
        _, gtype = line.rsplit("=", 1)
        assert gtype in valid_b13805_names
        assert gtype not in {"Q5_K_M", "Q4_K_M", "IQ3_XS", "iq3_xs"}

    # (c) Native 1D F32 tensors stay unquantized F32 in allocations and are omitted from overrides,
    # without dragging coupled 2D attention weights to F32.
    alloc_by_name = {a.tensor_name: a for a in result.allocations}
    for f32_name in ("blk.0.attn_norm.weight", "blk.0.ssm_a", "blk.0.ssm_dt.bias"):
        assert alloc_by_name[f32_name].ggml_type == "F32"
        assert f32_name not in rendered
    assert alloc_by_name["blk.0.attn_q.weight"].ggml_type != "F32"

    # verify_anchored_regex_rules explicitly rejects '#' comment lines.
    with pytest.raises(RegexCollisionError, match="Comment line rejected"):
        verify_anchored_regex_rules(["# header comment", *lines], model.tensors, profile)
