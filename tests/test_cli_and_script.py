"""End-to-end CLI `--json` contract tests and `scripts/epyc_verify.sh` syntax/guardrail tests."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from rgamp.cli import build_parser
from rgamp.cli import main as cli_main
from rgamp.receipt import build_unsigned_receipt, sha256_file
from tests.conftest import MOCK_EPYC_NVIDIA_SMI_CSV


def _run_cli_json(
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    expected_rc: int = 0,
) -> dict[str, object]:
    rc = cli_main(argv)
    captured = capsys.readouterr()
    assert rc == expected_rc, (
        f"CLI {argv} exited {rc} != {expected_rc}. stdout={captured.out} stderr={captured.err}"
    )
    parsed = json.loads(captured.out)
    assert isinstance(parsed, dict)
    return parsed


def test_cli_end_to_end_all_subcommands_emit_valid_json(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    synthetic_moe_gguf: Path,
    synthetic_sensitivity_file: Path,
) -> None:
    # 1. version
    ver = _run_cli_json(capsys, ["version", "--json"])
    assert ver["tool"] == "rgamp-gguf"
    assert "Phase 0" in str(ver["status"])

    # 2. detect (mocked EPYC CSV with BDFs/UUIDs scrubbed)
    mock_csv = tmp_path / "epyc_nvidia.csv"
    mock_csv.write_text(MOCK_EPYC_NVIDIA_SMI_CSV, encoding="utf-8")
    det = _run_cli_json(
        capsys,
        ["detect", "--mock-nvidia-smi", str(mock_csv), "--cuda-version", "12.6", "--json"],
    )
    assert len(det["gpus"]) == 3  # type: ignore[arg-type]
    assert "81:00.0" not in json.dumps(det)
    hw_json = tmp_path / "hw.json"
    hw_json.write_text(json.dumps(det), encoding="utf-8")

    # 3. inspect
    ins = _run_cli_json(capsys, ["inspect", str(synthetic_moe_gguf), "--json"])
    assert ins["gguf_version"] == 3
    assert ins["is_base_full_precision"] is True

    # 4. calibrate (--dry-run --offline)
    cal_corpus = tmp_path / "cal.txt"
    eval_prompts = tmp_path / "eval.txt"
    cal_corpus.write_text("Synthetic calibration paragraph alpha.\n", encoding="utf-8")
    eval_prompts.write_text("Synthetic disjoint eval prompt beta.\n", encoding="utf-8")
    imatrix_out = tmp_path / "synthetic_imatrix.gguf"
    cal = _run_cli_json(
        capsys,
        [
            "calibrate",
            "--model",
            str(synthetic_moe_gguf),
            "--corpus",
            str(cal_corpus),
            "--eval-prompts",
            str(eval_prompts),
            "--output",
            str(imatrix_out),
            "--simulate-disk-used-pct",
            "40.0",
            "--dry-run",
            "--offline",
            "--json",
        ],
    )
    assert cal["contamination"]["contaminated"] is False  # type: ignore[index]
    assert "--cache-ram" in cal["plan"]["argv"]  # type: ignore[index]

    # 5. solve
    tt_out = tmp_path / "rgamp_tensor_types.txt"
    rep_out = tmp_path / "solve_report.json"
    sol = _run_cli_json(
        capsys,
        [
            "solve",
            "--model",
            str(synthetic_moe_gguf),
            "--sensitivity",
            str(synthetic_sensitivity_file),
            "--profile",
            "agentic-precision",
            "--target-bpw",
            "5.20",
            "--hardware",
            str(hw_json),
            "--out-tensor-types",
            str(tt_out),
            "--out-report",
            str(rep_out),
            "--json",
        ],
    )
    assert sol["telemetry"]["anchored_regex_verified"] is True  # type: ignore[index]
    assert tt_out.exists() and rep_out.exists()

    # 6. pack (--dry-run --offline)
    pack_out = tmp_path / "packed.gguf"
    pck = _run_cli_json(
        capsys,
        [
            "pack",
            "--model",
            str(synthetic_moe_gguf),
            "--imatrix",
            str(imatrix_out),
            "--tensor-types",
            str(tt_out),
            "--output",
            str(pack_out),
            "--target-bpw",
            "5.20",
            "--simulate-disk-used-pct",
            "40.0",
            "--dry-run",
            "--offline",
            "--json",
        ],
    )
    assert pck["license_policy"]["allowed"] is True  # type: ignore[index]
    assert "--target-scoring" in pck["plan"]["argv"]  # type: ignore[index]

    # 7. eval (--dry-run --offline)
    evl = _run_cli_json(
        capsys,
        [
            "eval",
            "--model",
            str(synthetic_moe_gguf),
            "--eval-corpus",
            str(eval_prompts),
            "--kl-base",
            str(tmp_path / "kl_base.dat"),
            "--tensor-split",
            "4,5,3",
            "--dry-run",
            "--offline",
            "--json",
        ],
    )
    assert "--kl-divergence-base" in evl["plan"]["argv"]  # type: ignore[index]

    # 8. receipt keygen -> sign -> verify
    priv = tmp_path / "cli.priv.pem"
    pub = tmp_path / "cli.pub.pem"
    kg = _run_cli_json(
        capsys,
        ["receipt", "keygen", "--private-out", str(priv), "--public-out", str(pub), "--json"],
    )
    assert len(str(kg["key_id"])) == 16

    unsigned_manifest = build_unsigned_receipt(
        base_model_basename=synthetic_moe_gguf.name,
        base_model_sha256=sha256_file(synthetic_moe_gguf),
        architecture="qwen3moe",
        source_dtype="F16",
        license_spdx="Apache-2.0",
        corpus_sha256=sha256_file(cal_corpus),
        imatrix_sha256="c" * 64,
        tensor_type_file_sha256=sha256_file(tt_out),
        output_filename=synthetic_moe_gguf.name,
        output_sha256=sha256_file(synthetic_moe_gguf),
        output_size_bytes=synthetic_moe_gguf.stat().st_size,
        profile_name="agentic-precision",
        target_bpw=5.20,
        achieved_bpw=5.15,
        total_bytes=synthetic_moe_gguf.stat().st_size,
        quantize_argv=list(pck["plan"]["argv"]),  # type: ignore[index]
        synthetic=True,
    )
    unsigned_path = tmp_path / "unsigned.json"
    signed_path = tmp_path / "signed.rgamp.json"
    unsigned_path.write_text(json.dumps(unsigned_manifest, indent=2), encoding="utf-8")

    sgn = _run_cli_json(
        capsys,
        [
            "receipt",
            "sign",
            "--manifest",
            str(unsigned_path),
            "--private-key",
            str(priv),
            "--output",
            str(signed_path),
            "--json",
        ],
    )
    assert sgn["key_id"] == kg["key_id"]

    vrf = _run_cli_json(
        capsys,
        [
            "receipt",
            "verify",
            "--manifest",
            str(signed_path),
            "--public-key",
            str(pub),
            "--json",
        ],
    )
    assert vrf["valid"] is True

    # 9. gate (both PASS exit 0 and FAIL exit 2)
    eval_pass_path = tmp_path / "eval_pass.json"
    eval_pass_payload = {
        "profile_name": "drop-in-safe",
        "synthetic": True,
        "baseline_q4km_imatrix": {
            "name": "baseline_q4km_imatrix",
            "size_bytes": 1000000,
            "bpw": 4.85,
            "kld_seeds": [0.019, 0.020, 0.0195],
            "router_flip_rate_delta_q": 0.025,
            "tool_json_validity_seeds": [0.985, 0.984, 0.986],
            "context_recall_curve": {"8k": 0.98, "64k": 0.95},
            "cache_ram_mib": 0,
            "cache_prompt": False,
        },
        "baseline_stock_target_bpw": {
            "name": "baseline_stock_target_bpw",
            "size_bytes": 1000000,
            "bpw": 4.85,
            "kld_seeds": [0.015, 0.0155, 0.0152],
            "router_flip_rate_delta_q": 0.020,
            "tool_json_validity_seeds": [0.988, 0.989, 0.987],
            "context_recall_curve": {"8k": 0.98, "64k": 0.955},
            "cache_ram_mib": 0,
            "cache_prompt": False,
        },
        "candidate_rgamp": {
            "name": "candidate_rgamp",
            "size_bytes": 998000,
            "bpw": 4.84,
            "kld_seeds": [0.011, 0.0112, 0.0111],
            "router_flip_rate_delta_q": 0.012,
            "tool_json_validity_seeds": [0.992, 0.991, 0.993],
            "context_recall_curve": {"8k": 0.99, "64k": 0.97},
            "cache_ram_mib": 0,
            "cache_prompt": False,
        },
    }
    eval_pass_path.write_text(json.dumps(eval_pass_payload, indent=2), encoding="utf-8")
    gate_go = _run_cli_json(
        capsys, ["gate", "--input", str(eval_pass_path), "--json"], expected_rc=0
    )
    assert gate_go["verdict"] == "GO"

    eval_fail_path = tmp_path / "eval_fail.json"
    eval_pass_payload["candidate_rgamp"]["kld_seeds"] = [0.018, 0.0181, 0.0182]  # type: ignore[index]
    eval_fail_path.write_text(json.dumps(eval_pass_payload, indent=2), encoding="utf-8")
    gate_nogo = _run_cli_json(
        capsys, ["gate", "--input", str(eval_fail_path), "--json"], expected_rc=2
    )
    assert gate_nogo["verdict"] == "NO_GO"


def _find_bash_executable() -> str:
    git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
    if os.name == "nt" and git_bash.exists():
        return str(git_bash)
    found = shutil.which("bash")
    assert found is not None, "bash executable required to validate scripts/epyc_verify.sh"
    return found


def test_epyc_verify_script_bash_syntax_with_tmpdir_unset_and_guardrails() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "epyc_verify.sh"
    assert script_path.exists()

    raw_bytes = script_path.read_bytes()
    assert b"\r\n" not in raw_bytes, "scripts/epyc_verify.sh must use LF line endings"

    text = raw_bytes.decode("utf-8")
    # Static guardrail assertions
    assert "/tmp/" not in text, (
        "Hardcoded /tmp/ path forbidden; use ${TMPDIR:-${HOME}/.cache/ai-standards/tmp}"
    )
    assert "TMPDIR:-${HOME}/.cache/ai-standards/tmp" in text
    non_comment_lines = [
        line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")
    ]
    for line in non_comment_lines:
        assert re.search(r"(?:^|[;&|(\s])sudo\b", line) is None, f"Forbidden sudo command: {line}"
    assert "--cache-ram 0" in text
    assert "-sm layer" in text
    assert "18446" in text
    assert "18445" in text
    assert "Settler" in text
    assert "2048" in text
    assert "580." in text
    assert "12.6" in text
    assert "ai-lab-watchdog.timer" in text

    # Execute `bash -n scripts/epyc_verify.sh` with TMPDIR explicitly removed from env.
    bash_bin = _find_bash_executable()
    env_without_tmpdir = {k: v for k, v in os.environ.items() if k.upper() != "TMPDIR"}
    proc = subprocess.run(
        [bash_bin, "-n", str(script_path)],
        shell=False,
        env=env_without_tmpdir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"bash -n failed: stdout={proc.stdout} stderr={proc.stderr}"
    assert "-ge 80" in text
    assert "nvcc" in text


def test_python314_argparse_detect_help_formats_without_percent_error() -> None:
    """Verify `--storage-path` help string escapes `%` cleanly on Python 3.14+ argparse."""
    parser = build_parser()
    # Format top-level and `detect` subparser help (triggers argparse `_expand_help`).
    top_help = parser.format_help()
    assert "detect" in top_help
    sub_actions = [
        a for a in parser._actions if hasattr(a, "choices") and isinstance(a.choices, dict)
    ]
    assert sub_actions
    detect_parser = sub_actions[0].choices["detect"]
    detect_help = detect_parser.format_help()
    assert "<80%" in detect_help
