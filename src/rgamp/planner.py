"""Pure `argv` command builders for stock mainline `llama.cpp v1.2.0` (zero `shell=True`).

Mandatory Red-Team Spec Patches Baked In:
- Determinism pin (arXiv:2609.04748v3): Always pin `--cache-ram 0` and `cache_prompt: false`;
  fail loudly if prompt cache is enabled during golden evals/probes.
- No re-quantization loss compounding: Refuse non-BF16/F16/F32 source checkpoints unless
  `allow_requantize=True` (flagged as `degraded` for receipt logging).
- `<70%` disk headroom pre-flight guard before writes.
- Atomic `.tmp` output path + `os.replace` rename + `--state-file` crash-resume support.
- `-sm layer` only on multi-GPU runs (reject `--rpc` and `-sm tensor`).
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rgamp.gguf_inspector import ModelInspectionReport
from rgamp.hardware import DiskInfo, inspect_disk_usage
from rgamp.profiles import check_ggml_type_compatibility


class DeterminismConfigError(ValueError):
    """Raised when prompt caching (`--cache-ram != 0` or `cache_prompt=True`) is requested."""


class DiskHeadroomError(RuntimeError):
    """Raised when target storage volume usage is >= 70.0%."""


class RequantizationError(ValueError):
    """Raised when packing from a pre-quantized (non-BF16/F16) model without explicit override."""


class SplitModeError(ValueError):
    """Raised when unsupported split mode (`tensor` or `--rpc`) is requested."""


@dataclass(frozen=True)
class CommandPlan:
    """Validated, shell-free argv command plan with atomic output semantics."""

    step: str
    argv: tuple[str, ...]
    final_output: str | None = None
    temp_output: str | None = None
    state_file: str | None = None
    cache_ram_mib: int = 0
    cache_prompt: bool = False
    degraded_requantize: bool = False
    warnings: tuple[str, ...] = ()
    disk_info: DiskInfo | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["argv"] = list(self.argv)
        payload["warnings"] = list(self.warnings)
        return payload


@dataclass(frozen=True)
class ExecutionResult:
    """Result of executing (or dry-running) a CommandPlan."""

    step: str
    dry_run: bool
    argv: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    final_output: str | None
    atomic_rename_performed: bool
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["argv"] = list(self.argv)
        payload["warnings"] = list(self.warnings)
        return payload


def enforce_determinism_pin(*, cache_ram_mib: int = 0, cache_prompt: bool = False) -> None:
    """Enforce `--cache-ram 0` and `cache_prompt: false` (arXiv:2609.04748v3)."""
    if cache_ram_mib != 0:
        raise DeterminismConfigError(
            f"Determinism pin violated (arXiv:2609.04748v3): --cache-ram must be 0 "
            f"(received {cache_ram_mib}). Default 8192 MiB prompt cache caused 31/80 (38.8%) "
            "repeated-run divergence vs 1/80 (1.2%) with --cache-ram 0."
        )
    if cache_prompt:
        raise DeterminismConfigError(
            "Determinism pin violated (arXiv:2609.04748v3): `cache_prompt` MUST be false "
            "during golden probes and evaluations."
        )


def check_disk_headroom(
    target_path: Path,
    *,
    max_used_pct: float = 70.0,
    simulated_used_pct: float | None = None,
) -> DiskInfo:
    """Abort if storage usage is >= 70.0% before writing artifacts."""
    if simulated_used_pct is not None:
        info = DiskInfo(
            path=str(target_path),
            total_gib=1000.0,
            used_gib=round(simulated_used_pct * 10.0, 2),
            free_gib=round((100.0 - simulated_used_pct) * 10.0, 2),
            used_pct=round(simulated_used_pct, 2),
            within_safe_headroom=simulated_used_pct < max_used_pct,
        )
    else:
        info = inspect_disk_usage(target_path, max_used_pct=max_used_pct)

    if not info.within_safe_headroom:
        raise DiskHeadroomError(
            f"Storage pre-flight aborted: '{info.path}' disk utilization is {info.used_pct:.2f}% "
            f"(>= {max_used_pct:.1f}% safety limit). Free space before writing artifacts."
        )
    return info


def make_atomic_temp_path(final_path: Path) -> Path:
    """Return a sibling `.tmp` path in the same directory for atomic `os.replace`."""
    return final_path.parent / f".{final_path.name}.rgamp.{os.getpid()}.tmp"


def _validate_split_args(
    split_mode: str,
    tensor_split_layers: Sequence[int] | None,
) -> list[str]:
    if split_mode != "layer":
        raise SplitModeError(
            f"Unsupported split mode '{split_mode}'. RG-AMP enforces `-sm layer` only "
            "(never `-sm tensor` or `--rpc`)."
        )
    args: list[str] = []
    if tensor_split_layers:
        if any(n < 0 for n in tensor_split_layers):
            raise SplitModeError("tensor_split_layers cannot contain negative counts.")
        args.extend(["-sm", "layer", "-ts", ",".join(str(n) for n in tensor_split_layers)])
    return args


def build_imatrix_plan(
    *,
    model_path: Path,
    corpus_path: Path,
    output_path: Path,
    binary: str = "llama-imatrix",
    chunks: int | None = None,
    ctx_size: int = 512,
    threads: int | None = None,
    n_gpu_layers: int | None = None,
    split_mode: str = "layer",
    tensor_split_layers: Sequence[int] | None = None,
    cache_ram_mib: int = 0,
    cache_prompt: bool = False,
    simulated_disk_used_pct: float | None = None,
) -> CommandPlan:
    """Build pure-argv plan for `llama-imatrix --dkl-probe --output-format gguf --cache-ram 0`."""
    enforce_determinism_pin(cache_ram_mib=cache_ram_mib, cache_prompt=cache_prompt)
    disk = check_disk_headroom(output_path, simulated_used_pct=simulated_disk_used_pct)
    tmp_out = make_atomic_temp_path(output_path)

    argv: list[str] = [
        binary,
        "-m",
        str(model_path),
        "-f",
        str(corpus_path),
        "-o",
        str(tmp_out),
        "--dkl-probe",
        "--output-format",
        "gguf",
        "--cache-ram",
        "0",
        "-c",
        str(ctx_size),
    ]
    if chunks is not None:
        argv.extend(["--chunks", str(chunks)])
    if threads is not None:
        argv.extend(["-t", str(threads)])
    if n_gpu_layers is not None:
        argv.extend(["-ngl", str(n_gpu_layers)])
    argv.extend(_validate_split_args(split_mode, tensor_split_layers))

    return CommandPlan(
        step="imatrix_calibrate",
        argv=tuple(argv),
        final_output=str(output_path),
        temp_output=str(tmp_out),
        cache_ram_mib=0,
        cache_prompt=False,
        disk_info=disk,
    )


def build_quantize_plan(
    *,
    model_path: Path,
    imatrix_path: Path,
    tensor_type_file: Path,
    output_path: Path,
    base_quant_type: str = "Q4_K_M",
    target_bpw: float | None = None,
    target_size_bytes: int | None = None,
    state_file: Path | None = None,
    binary: str = "llama-quantize",
    threads: int | None = None,
    model_inspection: ModelInspectionReport | None = None,
    allow_requantize: bool = False,
    allow_exotic: bool = False,
    used_ggml_types: Sequence[str] = (),
    simulated_disk_used_pct: float | None = None,
) -> CommandPlan:
    """Build pure-argv plan for stock `llama-quantize` with safety & crash-resume guards."""
    warnings: list[str] = []
    degraded_requantize = False

    if model_inspection is not None and not model_inspection.is_base_full_precision:
        if not allow_requantize:
            raise RequantizationError(
                f"Refusing to re-quantize pre-quantized checkpoint '{model_path}' "
                f"(source dtypes: {model_inspection.source_dtype_summary}). "
                "Re-quantizing from Q4/Q8 compounds quantization loss; supply BF16/F16 base "
                "weights or pass --allow-requantize (logged as degraded in receipt)."
            )
        degraded_requantize = True
        warnings.append(
            "DEGRADED OVERRIDE: --allow-requantize enabled on non-BF16/F16 input; "
            "compounded quantization loss will be recorded in the signed receipt."
        )

    types_to_check = [base_quant_type, *list(used_ggml_types)]
    compat = check_ggml_type_compatibility(types_to_check, allow_exotic=allow_exotic)
    warnings.extend(compat.warnings)

    disk = check_disk_headroom(output_path, simulated_used_pct=simulated_disk_used_pct)
    tmp_out = make_atomic_temp_path(output_path)
    resolved_state = state_file or (output_path.parent / f"{output_path.stem}.quantize.state")

    argv: list[str] = [
        binary,
        "--imatrix",
        str(imatrix_path),
        "--tensor-type-file",
        str(tensor_type_file),
        "--target-scoring",
        "measured",
        "--state-file",
        str(resolved_state),
    ]
    if target_bpw is not None:
        argv.extend(["--target-bpw", f"{target_bpw:.4f}"])
    if target_size_bytes is not None:
        argv.extend(["--target-size", str(target_size_bytes)])
    if allow_requantize:
        argv.append("--allow-requantize")
    argv.extend([str(model_path), str(tmp_out), base_quant_type])
    if threads is not None:
        argv.append(str(threads))

    return CommandPlan(
        step="quantize_pack",
        argv=tuple(argv),
        final_output=str(output_path),
        temp_output=str(tmp_out),
        state_file=str(resolved_state),
        cache_ram_mib=0,
        cache_prompt=False,
        degraded_requantize=degraded_requantize,
        warnings=tuple(warnings),
        disk_info=disk,
    )


def build_perplexity_plan(
    *,
    model_path: Path,
    eval_corpus_path: Path,
    kl_divergence_base: Path,
    binary: str = "llama-perplexity",
    ctx_size: int = 4096,
    chunks: int | None = None,
    threads: int | None = None,
    n_gpu_layers: int | None = None,
    split_mode: str = "layer",
    tensor_split_layers: Sequence[int] | None = None,
    cache_ram_mib: int = 0,
    cache_prompt: bool = False,
) -> CommandPlan:
    """Build pure-argv plan for `llama-perplexity --kl-divergence-base ... --cache-ram 0`."""
    enforce_determinism_pin(cache_ram_mib=cache_ram_mib, cache_prompt=cache_prompt)
    argv: list[str] = [
        binary,
        "-m",
        str(model_path),
        "-f",
        str(eval_corpus_path),
        "--kl-divergence-base",
        str(kl_divergence_base),
        "--cache-ram",
        "0",
        "-c",
        str(ctx_size),
    ]
    if chunks is not None:
        argv.extend(["--chunks", str(chunks)])
    if threads is not None:
        argv.extend(["-t", str(threads)])
    if n_gpu_layers is not None:
        argv.extend(["-ngl", str(n_gpu_layers)])
    argv.extend(_validate_split_args(split_mode, tensor_split_layers))

    return CommandPlan(
        step="perplexity_eval",
        argv=tuple(argv),
        cache_ram_mib=0,
        cache_prompt=False,
    )


def build_server_eval_payload(
    prompt: str,
    *,
    seed: int = 42,
    temperature: float = 0.0,
    n_predict: int = 256,
    cache_prompt: bool = False,
    cache_ram_mib: int = 0,
) -> dict[str, Any]:
    """Build deterministic `llama-server` evaluation payload pinning `cache_prompt: false`."""
    enforce_determinism_pin(cache_ram_mib=cache_ram_mib, cache_prompt=cache_prompt)
    return {
        "prompt": prompt,
        "seed": int(seed),
        "temperature": float(temperature),
        "n_predict": int(n_predict),
        "cache_prompt": False,
    }


def execute_command_plan(
    plan: CommandPlan,
    *,
    dry_run: bool = True,
    timeout_s: int = 3600,
) -> ExecutionResult:
    """Execute a CommandPlan via `subprocess.run(..., shell=False)` with atomic rename."""
    if dry_run:
        return ExecutionResult(
            step=plan.step,
            dry_run=True,
            argv=plan.argv,
            returncode=0,
            stdout="",
            stderr="",
            final_output=plan.final_output,
            atomic_rename_performed=False,
            warnings=plan.warnings,
        )

    proc = subprocess.run(
        list(plan.argv),
        shell=False,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    renamed = False
    if proc.returncode == 0 and plan.temp_output and plan.final_output:
        tmp_path = Path(plan.temp_output)
        final_path = Path(plan.final_output)
        if tmp_path.exists():
            final_path.parent.mkdir(parents=True, exist_ok=True)
            os.replace(tmp_path, final_path)
            renamed = True

    return ExecutionResult(
        step=plan.step,
        dry_run=False,
        argv=plan.argv,
        returncode=int(proc.returncode),
        stdout=proc.stdout,
        stderr=proc.stderr,
        final_output=plan.final_output,
        atomic_rename_performed=renamed,
        warnings=plan.warnings,
    )
