"""Command-line interface for `rgamp-gguf` (`rgamp`).

Subcommands:
  detect   - Profile host CPU, RAM, disk, and GPUs (scrubbing PCI BDFs & UUIDs)
  inspect  - Lazily inspect a GGUF v3 model via `gguf-py` memmap and classify MoE roles
  calibrate- Check contamination & build/run deterministic `llama-imatrix --dkl-probe`
  solve    - Solve exact MCKP via HiGHS, emit collision-free anchored regexes & diff report
  pack     - Validate base precision/license/compat & build/run `llama-quantize`
  wrap-v2  - Plan measured b13813 quantization and sign an offline DRY_RUN receipt
  eval     - Build/run deterministic `llama-perplexity --kl-divergence-base --cache-ram 0`
  receipt  - Ed25519 keygen, canonical JSON signing, and tamper-rejecting verification
  gate     - Evaluate 3-baseline comparison and enforce Phase 0 Go/No-Go kill gate
  version  - Report version, Phase 0 status, and target mainline `llama.cpp` version

Every subcommand supports `--json`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import load_pem_private_key

from rgamp import PHASE_STATUS, TARGET_LLAMA_CPP_VERSION, __version__, wrapper_v2
from rgamp.eval_gate import evaluate_phase0_gate, load_evaluation_json
from rgamp.gguf_inspector import inspect_gguf_file
from rgamp.hardware import GpuDevice, detect_host_hardware, parse_nvidia_smi_csv
from rgamp.planner import (
    build_imatrix_plan,
    build_perplexity_plan,
    build_quantize_plan,
    execute_command_plan,
)
from rgamp.policy import (
    LicensePolicyError,
    check_spdx_license,
    enforce_offline_mode,
    get_tracer,
)
from rgamp.profiles import get_profile, list_profiles
from rgamp.receipt import (
    generate_ed25519_keypair,
    sha256_bytes,
    sign_receipt,
    verify_receipt,
)
from rgamp.sensitivity import check_corpus_files_contamination, load_sensitivity
from rgamp.solver import solve_mckp


def _emit(payload: dict[str, Any], *, as_json: bool, human_lines: Sequence[str] = ()) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        if human_lines:
            for line in human_lines:
                print(line)
        else:
            print(json.dumps(payload, indent=2, sort_keys=True))


def _parse_int_csv(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def _cmd_version(args: argparse.Namespace) -> int:
    payload = {
        "tool": "rgamp-gguf",
        "version": __version__,
        "status": PHASE_STATUS,
        "target_llama_cpp": TARGET_LLAMA_CPP_VERSION,
        "profiles": [p.name for p in list_profiles()],
    }
    _emit(
        payload,
        as_json=args.json,
        human_lines=[
            f"rgamp-gguf {__version__}",
            f"Status: {PHASE_STATUS}",
            f"Target upstream: stock mainline llama.cpp {TARGET_LLAMA_CPP_VERSION}",
            f"Profiles: {', '.join(payload['profiles'])}",
        ],
    )
    return 0


def _cmd_detect(args: argparse.Namespace) -> int:
    mock_csv: str | None = None
    if args.mock_nvidia_smi:
        mock_csv = Path(args.mock_nvidia_smi).read_text(encoding="utf-8")

    hw = detect_host_hardware(
        storage_path=Path(args.storage_path) if args.storage_path else None,
        nvidia_smi_csv=mock_csv,
        cuda_version=args.cuda_version,
        invoke_nvidia_smi=not args.no_nvidia_smi,
    )
    payload = hw.to_dict()
    lines = [
        f"Host: {hw.os_name} {hw.architecture} ({hw.cpu_logical_cores} logical CPUs, "
        f"{hw.ram_available_gib:.1f}/{hw.ram_total_gib:.1f} GiB RAM available)",
        f"Disk ({hw.disk.path}): {hw.disk.used_pct:.1f}% used "
        f"({'OK <80%' if hw.disk.within_safe_headroom else 'ABORT >=80%'})",
        f"GPUs detected: {len(hw.gpus)} (split mode: -sm {hw.recommended_split_mode})",
    ]
    for gpu in hw.gpus:
        lines.append(
            f"  [{gpu.slot_label}] {gpu.name} ({gpu.sm_arch}, {gpu.memory_type}) "
            f"free={gpu.memory_free_mib} MiB usable={gpu.usable_vram_mib} MiB"
        )
    for w in hw.warnings:
        lines.append(f"WARNING: {w}")
    _emit(payload, as_json=args.json, human_lines=lines)
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    report = inspect_gguf_file(Path(args.model))
    payload = report.to_dict()
    lines = [
        f"Model: {report.model_name} (arch={report.architecture}, GGUF v{report.gguf_version})",
        f"Parameters: {report.total_parameters:,} across {len(report.tensors)} tensors "
        f"(layers={report.n_layers}, experts={report.n_experts})",
        f"Full-precision base (BF16/F16/F32): {report.is_base_full_precision} "
        f"| dtypes={report.source_dtype_summary}",
        f"Roles: {report.role_counts}",
    ]
    for w in report.warnings:
        lines.append(f"WARNING: {w}")
    _emit(payload, as_json=args.json, human_lines=lines)
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    contamination_dict: dict[str, Any] | None = None
    if args.eval_prompts:
        contam = check_corpus_files_contamination(
            Path(args.corpus),
            Path(args.eval_prompts),
            fail_on_overlap=True,
        )
        contamination_dict = contam.to_dict()

    plan = build_imatrix_plan(
        model_path=Path(args.model),
        corpus_path=Path(args.corpus),
        output_path=Path(args.output),
        binary=args.binary,
        chunks=args.chunks,
        ctx_size=args.ctx_size,
        threads=args.threads,
        n_gpu_layers=args.n_gpu_layers,
        split_mode=args.split_mode,
        tensor_split_layers=_parse_int_csv(args.tensor_split),
        cache_ram_mib=args.cache_ram,
        cache_prompt=args.cache_prompt,
        simulated_disk_used_pct=args.simulate_disk_used_pct,
    )
    exec_res = execute_command_plan(plan, dry_run=args.dry_run)
    payload: dict[str, Any] = {
        "contamination": contamination_dict,
        "plan": plan.to_dict(),
        "execution": exec_res.to_dict(),
    }
    _emit(
        payload,
        as_json=args.json,
        human_lines=[
            f"Calibrate ({'DRY-RUN' if args.dry_run else 'EXECUTED'}): rc={exec_res.returncode}",
            f"argv: {' '.join(plan.argv)}",
        ],
    )
    return exec_res.returncode


def _load_gpus_for_solve(args: argparse.Namespace) -> list[GpuDevice]:
    if not args.hardware:
        return []
    hw_path = Path(args.hardware)
    text = hw_path.read_text(encoding="utf-8")
    if hw_path.suffix.lower() == ".json":
        parsed = json.loads(text)
        raw_gpus = parsed.get("gpus", [])
        devices: list[GpuDevice] = []
        for g in raw_gpus:
            devices.append(
                GpuDevice(
                    index=int(g["index"]),
                    slot_label=str(g["slot_label"]),
                    vendor=str(g.get("vendor", "nvidia")),
                    name=str(g["name"]),
                    compute_cap=str(g.get("compute_cap", "unknown")),
                    sm_arch=str(g["sm_arch"]),
                    memory_type=str(g.get("memory_type", "GDDR")),
                    memory_total_mib=int(g["memory_total_mib"]),
                    memory_free_mib=int(g["memory_free_mib"]),
                    memory_used_mib=int(g.get("memory_used_mib", 0)),
                    driver_version=g.get("driver_version"),
                    cuda_version=g.get("cuda_version"),
                    cuda_context_overhead_mib=int(g.get("cuda_context_overhead_mib", 500)),
                    min_free_headroom_mib=int(g.get("min_free_headroom_mib", 1024)),
                    usable_vram_mib=int(g.get("usable_vram_mib", 0)),
                    features=tuple(g.get("features", ())),
                    warnings=tuple(g.get("warnings", ())),
                )
            )
        return devices
    return parse_nvidia_smi_csv(text)


def _cmd_solve(args: argparse.Namespace) -> int:
    model = inspect_gguf_file(Path(args.model))
    sens = load_sensitivity(Path(args.sensitivity))
    profile = get_profile(args.profile)
    gpus = _load_gpus_for_solve(args)

    result = solve_mckp(
        model,
        sens,
        profile,
        target_bpw=args.target_bpw,
        target_bytes=args.target_bytes,
        allow_exotic=args.allow_exotic,
        couple_interface_bc=not args.no_couple_interface_bc,
        gpus=gpus,
    )

    rendered_types = result.render_tensor_type_file()
    tensor_types_sha = sha256_bytes(rendered_types.encode("utf-8"))

    if args.out_tensor_types:
        out_tt = Path(args.out_tensor_types)
        out_tt.parent.mkdir(parents=True, exist_ok=True)
        tmp_tt = out_tt.parent / f".{out_tt.name}.{os.getpid()}.tmp"
        tmp_tt.write_text(rendered_types, encoding="utf-8")
        os.replace(tmp_tt, out_tt)

    payload = result.to_dict()
    payload["tensor_type_file_sha256"] = tensor_types_sha
    if args.out_report:
        out_rep = Path(args.out_report)
        out_rep.parent.mkdir(parents=True, exist_ok=True)
        tmp_rep = out_rep.parent / f".{out_rep.name}.{os.getpid()}.tmp"
        tmp_rep.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_rep, out_rep)

    tel = result.telemetry
    diff = result.diff_report
    lines = [
        f"MCKP Solve [{profile.name}] status={tel.status} gap={tel.optimality_gap:.6f} "
        f"time={tel.solve_time_s:.4f}s",
        f"BPW: achieved={tel.achieved_bpw:.4f} / target={tel.requested_bpw:.4f} "
        f"(min_feasible={tel.min_feasible_bpw:.4f}, bytes={tel.achieved_bytes:,})",
        f"Diff vs Q4_K_M ({diff.total_tensors} tensors): "
        f"+{diff.upgraded_count} upgraded, -{diff.downgraded_count} downgraded, "
        f"={diff.unchanged_count} unchanged ({diff.pinned_count} pinned)",
    ]
    if result.layer_split_plan is not None:
        lines.append(
            f"Recommended split: {' '.join(result.layer_split_plan.llama_cpp_args)} "
            f"(fits_all_layers={result.layer_split_plan.fits_all_layers})"
        )
    _emit(payload, as_json=args.json, human_lines=lines)
    return 0


def _cmd_pack(args: argparse.Namespace) -> int:
    model_path = Path(args.model)
    inspection = inspect_gguf_file(model_path)

    spdx = args.license or inspection.license_spdx
    lic_decision = check_spdx_license(
        spdx,
        model_identifiers=(inspection.model_name, model_path.name),
        allow_restricted=args.allow_restricted_license,
    )
    if not lic_decision.allowed:
        raise LicensePolicyError("; ".join(lic_decision.errors))

    used_types: list[str] = []
    tt_path = Path(args.tensor_types)
    if tt_path.exists():
        for raw_line in tt_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            used_types.append(line.rsplit("=", 1)[1].strip())

    plan = build_quantize_plan(
        model_path=model_path,
        imatrix_path=Path(args.imatrix),
        tensor_type_file=tt_path,
        output_path=Path(args.output),
        base_quant_type=args.base_quant_type,
        target_bpw=args.target_bpw,
        target_size_bytes=args.target_size,
        state_file=Path(args.state_file) if args.state_file else None,
        binary=args.binary,
        threads=args.threads,
        model_inspection=inspection,
        allow_requantize=args.allow_requantize,
        allow_exotic=args.allow_exotic,
        used_ggml_types=used_types,
        simulated_disk_used_pct=args.simulate_disk_used_pct,
    )
    exec_res = execute_command_plan(plan, dry_run=args.dry_run)
    payload: dict[str, Any] = {
        "license_policy": lic_decision.to_dict(),
        "inspection_summary": {
            "model_name": inspection.model_name,
            "architecture": inspection.architecture,
            "is_base_full_precision": inspection.is_base_full_precision,
            "warnings": list(inspection.warnings),
        },
        "plan": plan.to_dict(),
        "execution": exec_res.to_dict(),
    }
    _emit(
        payload,
        as_json=args.json,
        human_lines=[
            f"Pack ({'DRY-RUN' if args.dry_run else 'EXECUTED'}): rc={exec_res.returncode}",
            f"License: {lic_decision.license_spdx} ({lic_decision.status})",
            f"argv: {' '.join(plan.argv)}",
        ],
    )
    return exec_res.returncode


def _cmd_wrap_v2(args: argparse.Namespace) -> int:
    quantize = wrapper_v2.build_quantize_argv(
        model=args.model, imatrix=args.imatrix, output=args.output, target_bpw=args.target_bpw
    )
    placement = wrapper_v2.build_placement_args(args.tensor_split, cpu=args.cpu)
    server = wrapper_v2.build_server_plan(args.output, placement)
    key = load_pem_private_key(args.private_key.read_bytes(), password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise ValueError("Expected an Ed25519 private PEM key")
    receipt = wrapper_v2.sign_receipt(
        key,
        model_sha256=args.model_sha256,
        imatrix_sha256=args.imatrix_sha256,
        target_bpw=args.target_bpw,
        placement_args=placement,
    )
    if not args.json:
        print(
            json.dumps(
                {"quantize": quantize, "server": server.argv, "cache_prompt": server.cache_prompt}
            ),
            file=sys.stderr,
        )
    sys.stdout.buffer.write(receipt)
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    plan = build_perplexity_plan(
        model_path=Path(args.model),
        eval_corpus_path=Path(args.eval_corpus),
        kl_divergence_base=Path(args.kl_base),
        binary=args.binary,
        ctx_size=args.ctx_size,
        chunks=args.chunks,
        threads=args.threads,
        n_gpu_layers=args.n_gpu_layers,
        split_mode=args.split_mode,
        tensor_split_layers=_parse_int_csv(args.tensor_split),
        cache_ram_mib=args.cache_ram,
        cache_prompt=args.cache_prompt,
    )
    exec_res = execute_command_plan(plan, dry_run=args.dry_run)
    payload = {
        "plan": plan.to_dict(),
        "execution": exec_res.to_dict(),
    }
    _emit(
        payload,
        as_json=args.json,
        human_lines=[
            f"Eval ({'DRY-RUN' if args.dry_run else 'EXECUTED'}): rc={exec_res.returncode}",
            f"argv: {' '.join(plan.argv)}",
        ],
    )
    return exec_res.returncode


def _cmd_receipt_keygen(args: argparse.Namespace) -> int:
    info = generate_ed25519_keypair(Path(args.private_out), Path(args.public_out))
    payload = info.to_dict()
    _emit(
        payload,
        as_json=args.json,
        human_lines=[
            f"Generated Ed25519 keypair (key_id={info.key_id})",
            f"Private key: {info.private_key_path}",
            f"Public key:  {info.public_key_path}",
        ],
    )
    return 0


def _cmd_receipt_sign(args: argparse.Namespace) -> int:
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    priv_pem = Path(args.private_key).read_bytes()
    signed = sign_receipt(manifest, priv_pem)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.parent / f".{out_path.name}.{os.getpid()}.tmp"
    tmp_out.write_text(json.dumps(signed, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_out, out_path)

    payload = {
        "signed_output": str(out_path),
        "key_id": signed["signature"]["key_id"],
        "payload_sha256": signed["signature"]["payload_sha256"],
        "status": signed["status"],
    }
    _emit(
        payload,
        as_json=args.json,
        human_lines=[
            f"Signed receipt -> {out_path}",
            f"key_id={payload['key_id']} sha256={payload['payload_sha256']}",
        ],
    )
    return 0


def _cmd_receipt_verify(args: argparse.Namespace) -> int:
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    pub_pem = Path(args.public_key).read_bytes() if args.public_key else None
    result = verify_receipt(manifest, public_key_pem=pub_pem)
    payload = result.to_dict()
    _emit(
        payload,
        as_json=args.json,
        human_lines=[
            f"Receipt VERIFIED (key_id={result.key_id}, pinned_key={result.pinned_key_verified})",
            f"payload_sha256={result.payload_sha256} status={result.status}",
        ],
    )
    return 0


def _cmd_gate(args: argparse.Namespace) -> int:
    evaluation = load_evaluation_json(Path(args.input))
    profile = get_profile(args.profile) if args.profile else None
    report = evaluate_phase0_gate(
        evaluation,
        profile=profile,
        max_byte_mismatch_pct=args.max_byte_mismatch_pct,
        min_kld_improvement=args.min_kld_improvement,
    )
    payload = report.to_dict()
    lines = [
        f"Phase 0 Gate Verdict: {report.verdict} (exit_code={report.exit_code}, "
        f"profile={report.profile_name}, synthetic={report.synthetic})",
        f"KLD delta vs stock --target-bpw: {report.kld_delta_vs_stock_target_bpw:+.6f} "
        f"(byte mismatch: {report.byte_mismatch_pct_vs_stock:.3f}%)",
    ]
    for check in report.checks:
        mark = "PASS" if check.passed else "FAIL"
        lines.append(f"  [{mark}] {check.name}: {check.detail}")
    _emit(payload, as_json=args.json, human_lines=lines)
    return report.exit_code


def _add_common_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true", default=False, help="Emit structured JSON.")
    parser.add_argument(
        "--offline",
        action="store_true",
        default=False,
        help="Hard-block all outbound network access (air-gap mode).",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rgamp-gguf" if Path(sys.argv[0]).name == "rgamp-gguf" else "rgamp",
        description=(
            "RG-AMP (`rgamp-gguf`): Router-Guided imatrix & Asymmetric Mixed-Precision GGUF."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # version
    p_ver = sub.add_parser("version", help="Show rgamp-gguf version and Phase 0 status.")
    _add_common_flags(p_ver)
    p_ver.set_defaults(func=_cmd_version)

    # detect
    p_det = sub.add_parser(
        "detect", help="Detect host CPU/RAM/disk/GPU capabilities (BDF-scrubbed)."
    )
    _add_common_flags(p_det)
    p_det.add_argument("--storage-path", default=None, help="Path to check for <80%% disk usage.")
    p_det.add_argument(
        "--mock-nvidia-smi", default=None, help="Path to mocked nvidia-smi CSV fixture."
    )
    p_det.add_argument(
        "--cuda-version", default=None, help="Override detected CUDA version string."
    )
    p_det.add_argument(
        "--no-nvidia-smi",
        action="store_true",
        default=False,
        help="Skip invoking local nvidia-smi.",
    )
    p_det.set_defaults(func=_cmd_detect)

    # inspect
    p_ins = sub.add_parser("inspect", help="Lazily inspect GGUF v3 headers & MoE tensor roles.")
    _add_common_flags(p_ins)
    p_ins.add_argument("model", help="Path to local GGUF v3 model.")
    p_ins.set_defaults(func=_cmd_inspect)

    # calibrate
    p_cal = sub.add_parser("calibrate", help="Plan/run deterministic llama-imatrix --dkl-probe.")
    _add_common_flags(p_cal)
    p_cal.add_argument("--model", required=True, help="Path to BF16/F16 base GGUF.")
    p_cal.add_argument("--corpus", required=True, help="Path to calibration text corpus.")
    p_cal.add_argument("--output", required=True, help="Output imatrix .gguf path.")
    p_cal.add_argument(
        "--eval-prompts", default=None, help="Optional eval prompts file to check contamination."
    )
    p_cal.add_argument("--binary", default="llama-imatrix")
    p_cal.add_argument("--chunks", type=int, default=None)
    p_cal.add_argument("--ctx-size", type=int, default=512)
    p_cal.add_argument("--threads", type=int, default=None)
    p_cal.add_argument("--n-gpu-layers", type=int, default=None)
    p_cal.add_argument("--split-mode", default="layer")
    p_cal.add_argument("--tensor-split", default=None, help="Comma-separated layer counts.")
    p_cal.add_argument(
        "--cache-ram", type=int, default=0, help="Must remain 0 (arXiv:2609.04748v3)."
    )
    p_cal.add_argument("--cache-prompt", action="store_true", default=False)
    p_cal.add_argument("--simulate-disk-used-pct", type=float, default=None)
    p_cal.add_argument("--dry-run", action="store_true", default=False)
    p_cal.set_defaults(func=_cmd_calibrate)

    # solve
    p_sol = sub.add_parser("solve", help="Solve exact MCKP mixed-precision allocation via HiGHS.")
    _add_common_flags(p_sol)
    p_sol.add_argument("--model", required=True, help="Path to base GGUF v3 file.")
    p_sol.add_argument(
        "--sensitivity", required=True, help="Path to JSON or GGUF imatrix sensitivity file."
    )
    p_sol.add_argument(
        "--profile",
        default="drop-in-safe",
        choices=["drop-in-safe", "max-context", "agentic-precision", "edge-laptop"],
    )
    p_sol.add_argument("--target-bpw", type=float, default=None)
    p_sol.add_argument("--target-bytes", type=int, default=None)
    p_sol.add_argument(
        "--hardware", default=None, help="Optional detect JSON or nvidia-smi CSV for layer split."
    )
    p_sol.add_argument("--allow-exotic", action="store_true", default=False)
    p_sol.add_argument("--no-couple-interface-bc", action="store_true", default=False)
    p_sol.add_argument(
        "--out-tensor-types", default=None, help="Output path for anchored tensor-type file."
    )
    p_sol.add_argument("--out-report", default=None, help="Output path for full solve JSON report.")
    p_sol.set_defaults(func=_cmd_solve)

    # pack
    p_pck = sub.add_parser("pack", help="Validate policy & plan/run stock llama-quantize.")
    _add_common_flags(p_pck)
    p_pck.add_argument("--model", required=True, help="Path to BF16/F16 base GGUF.")
    p_pck.add_argument("--imatrix", required=True, help="Path to imatrix .gguf.")
    p_pck.add_argument("--tensor-types", required=True, help="Path to anchored tensor-type file.")
    p_pck.add_argument("--output", required=True, help="Final output quantized .gguf path.")
    p_pck.add_argument("--base-quant-type", default="Q4_K_M")
    p_pck.add_argument("--target-bpw", type=float, default=None)
    p_pck.add_argument("--target-size", type=int, default=None)
    p_pck.add_argument("--state-file", default=None)
    p_pck.add_argument("--binary", default="llama-quantize")
    p_pck.add_argument("--threads", type=int, default=None)
    p_pck.add_argument("--allow-requantize", action="store_true", default=False)
    p_pck.add_argument("--allow-exotic", action="store_true", default=False)
    p_pck.add_argument("--license", default=None, help="Override SPDX license identifier.")
    p_pck.add_argument("--allow-restricted-license", action="store_true", default=False)
    p_pck.add_argument("--simulate-disk-used-pct", type=float, default=None)
    p_pck.add_argument("--dry-run", action="store_true", default=False)
    p_pck.set_defaults(func=_cmd_pack)

    # wrap-v2
    p_wrap = sub.add_parser(
        "wrap-v2", help="Sign a b13813 dry-run plan using precomputed hashes.", allow_abbrev=False
    )
    _add_common_flags(p_wrap)
    p_wrap.add_argument("--dry-run", action="store_true", required=True)
    p_wrap.add_argument("--model", type=Path, required=True, help="Planned BF16/F16 input path.")
    p_wrap.add_argument("--imatrix", type=Path, required=True, help="Planned dKL imatrix path.")
    p_wrap.add_argument("--output", type=Path, required=True, help="Planned quantized GGUF path.")
    p_wrap.add_argument("--model-sha256", required=True, help="Precomputed input digest.")
    p_wrap.add_argument("--imatrix-sha256", required=True, help="Precomputed imatrix digest.")
    p_wrap.add_argument("--target-bpw", type=float, required=True)
    p_wrap.add_argument(
        "-ts", "--tensor-split", required=True, help="Layer counts in device order."
    )
    p_wrap.add_argument("--cpu", action="store_true", help="Add -ngl 0 to the server plan.")
    p_wrap.add_argument("--private-key", type=Path, required=True, help="Ed25519 private PEM.")
    p_wrap.set_defaults(func=_cmd_wrap_v2)

    # eval
    p_evl = sub.add_parser(
        "eval", help="Plan/run deterministic llama-perplexity KL-divergence eval."
    )
    _add_common_flags(p_evl)
    p_evl.add_argument("--model", required=True)
    p_evl.add_argument("--eval-corpus", required=True)
    p_evl.add_argument("--kl-base", required=True)
    p_evl.add_argument("--binary", default="llama-perplexity")
    p_evl.add_argument("--ctx-size", type=int, default=4096)
    p_evl.add_argument("--chunks", type=int, default=None)
    p_evl.add_argument("--threads", type=int, default=None)
    p_evl.add_argument("--n-gpu-layers", type=int, default=None)
    p_evl.add_argument("--split-mode", default="layer")
    p_evl.add_argument("--tensor-split", default=None)
    p_evl.add_argument("--cache-ram", type=int, default=0)
    p_evl.add_argument("--cache-prompt", action="store_true", default=False)
    p_evl.add_argument("--dry-run", action="store_true", default=False)
    p_evl.set_defaults(func=_cmd_eval)

    # receipt
    p_rec = sub.add_parser("receipt", help="Ed25519 receipt keygen, sign, and verify.")
    rec_sub = p_rec.add_subparsers(dest="receipt_command", required=True)

    p_kg = rec_sub.add_parser("keygen", help="Generate an Ed25519 keypair (PEM).")
    _add_common_flags(p_kg)
    p_kg.add_argument("--private-out", required=True)
    p_kg.add_argument("--public-out", required=True)
    p_kg.set_defaults(func=_cmd_receipt_keygen)

    p_sg = rec_sub.add_parser("sign", help="Sign a canonical RG-AMP manifest with Ed25519.")
    _add_common_flags(p_sg)
    p_sg.add_argument("--manifest", required=True)
    p_sg.add_argument("--private-key", required=True)
    p_sg.add_argument("--output", required=True)
    p_sg.set_defaults(func=_cmd_receipt_sign)

    p_vf = rec_sub.add_parser("verify", help="Verify a signed *.rgamp.json receipt.")
    _add_common_flags(p_vf)
    p_vf.add_argument("--manifest", required=True)
    p_vf.add_argument("--public-key", default=None)
    p_vf.set_defaults(func=_cmd_receipt_verify)

    # gate
    p_gat = sub.add_parser("gate", help="Run 3-baseline Phase 0 Go/No-Go kill gate (exit 0 or 2).")
    _add_common_flags(p_gat)
    p_gat.add_argument("--input", required=True, help="Path to 3-baseline evaluation JSON.")
    p_gat.add_argument(
        "--profile",
        default=None,
        choices=["drop-in-safe", "max-context", "agentic-precision", "edge-laptop"],
    )
    p_gat.add_argument("--max-byte-mismatch-pct", type=float, default=1.0)
    p_gat.add_argument("--min-kld-improvement", type=float, default=0.0)
    p_gat.set_defaults(func=_cmd_gate)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    as_json = bool(getattr(args, "json", False))
    offline = bool(getattr(args, "offline", False))

    tracer = get_tracer("rgamp.cli")
    try:
        with enforce_offline_mode(offline), tracer.start_as_current_span(f"rgamp.{args.command}"):
            rc: int = int(args.func(args))
            return rc
    except Exception as exc:
        err_payload = {
            "ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        if as_json:
            print(json.dumps(err_payload, indent=2, sort_keys=True))
        else:
            print(f"ERROR [{type(exc).__name__}]: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
