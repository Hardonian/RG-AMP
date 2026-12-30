"""Offline b13813 command planning and canonical Ed25519 receipts."""

from __future__ import annotations

import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Any, Literal, NoReturn

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from jsonschema import Draft202012Validator, ValidationError

from rgamp.gguf_inspector import TensorDescriptor
from rgamp.planner import CommandPlan
from rgamp.profiles import EXOTIC_GGML_TYPES
from rgamp.receipt import SCHEMA_DIR, ReceiptVerificationError, compute_key_id
from rgamp.solver import RECIPE_TO_B13805_GGML_TYPE

LLAMA_CPP_COMMIT = "f7415fd02db02b0b1e0285cebf85ea1eddb6130c"  # b13813
Verdict = Literal["GO", "NO_GO", "DRY_RUN"]

# Reuse the solver's stock spellings, never its recipe aliases or opt-in exotic types.
_TENSOR_TYPES = {
    name for recipe, name in RECIPE_TO_B13805_GGML_TYPE.items() if recipe not in EXOTIC_GGML_TYPES
} | {"q1_0", "q2_0", "q4_1", "q5_0", "q5_1"}


def sanitize_tensor_type_file(text: str, tensors: Sequence[TensorDescriptor]) -> str:
    """Convert literal or exactly anchored inventory names to stock regex=ggml_type tokens."""
    inventory = {tensor.name: tensor for tensor in tensors}
    if len(inventory) != len(tensors):
        raise ValueError("Duplicate tensor in inventory")
    anchored = {f"^{re.escape(name)}$": name for name in inventory}
    rules: dict[str, str] = {}
    for line in text.splitlines():
        for token in line.partition("#")[0].split():
            pattern, _, ggml_type = token.partition("=")
            if ggml_type not in _TENSOR_TYPES:
                raise ValueError(f"Expected an exact ggml type, got {ggml_type!r}")
            name = anchored.get(pattern, pattern)
            if name not in inventory or not re.fullmatch(r"[a-z0-9_.-]+", name):
                raise ValueError(f"Unknown or unsafe tensor name: {pattern!r}")
            if name in rules:
                raise ValueError(f"Duplicate override: {name}")
            rules[name] = ggml_type

    lines = []
    for name, ggml_type in sorted(rules.items()):
        tensor = inventory[name]
        if tensor.dtype_name.upper() == "F32" and len(tensor.shape) <= 1:
            continue
        lines.append(f"^{re.escape(name)}$={ggml_type}\n")
    return "".join(lines)


def _validate_bpw(value: float) -> None:
    if isinstance(value, bool) or not 0 <= value <= 16 or not math.isfinite(value):
        raise ValueError("target_bpw must be finite and in [0, 16]")


def build_quantize_argv(
    *,
    model: Path,
    imatrix: Path,
    output: Path,
    target_bpw: float,
    tensor_type_file: Path | None = None,
    tensors: Sequence[TensorDescriptor] = (),
) -> tuple[str, ...]:
    """Plan measured quantization. Only an explicitly supplied rule file is read."""
    _validate_bpw(target_bpw)
    if output in (model, imatrix, tensor_type_file):
        raise ValueError("Output must differ from all inputs")
    if any(str(path).startswith("-") for path in (model, imatrix, output, tensor_type_file)):
        raise ValueError("Paths must not be command-line options")
    argv = [
        "llama-quantize",
        "--imatrix",
        str(imatrix),
        "--target-bpw",
        str(float(target_bpw)),
        "--target-scoring",
        "measured",
    ]
    if tensor_type_file is not None:
        raw = tensor_type_file.read_bytes()
        clean = sanitize_tensor_type_file(raw.decode("utf-8"), tensors)
        if raw != clean.encode("utf-8"):
            raise ValueError("Write the sanitized tensor type file before planning")
        if clean:
            argv.extend(["--tensor-type-file", str(tensor_type_file)])
    # A numeric output prefix can be parsed as a file type by llama-quantize.
    destination = str(output)
    if destination[0].isdigit():
        destination = f"./{destination}"
    return (*argv, str(model), destination)


@cache
def _validator() -> Draft202012Validator:
    name = "rgamp-receipt-v2.schema.json"
    path = SCHEMA_DIR / name
    if not path.is_file():
        path = Path(sys.prefix) / "share" / "rgamp" / name
    schema = json.loads(path.read_bytes())
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def validate_placement_args(args: Sequence[str]) -> None:
    """Accept only the complete pinned sequence, including the optional CPU pair."""
    validator = _validator()
    schema = validator.schema
    if not isinstance(schema, Mapping):
        raise ValueError("Expected a receipt schema object")
    placement = schema["properties"]["placement_args"]
    if not validator.evolve(schema=placement).is_valid(list(args)):
        raise ValueError("Expected -sm layer -ts COUNTS --cache-ram 0 [-ngl 0]")


def build_placement_args(tensor_split: str, *, cpu: bool = False) -> tuple[str, ...]:
    """Use caller-supplied per-device layer counts in device order."""
    args: tuple[str, ...] = ("-sm", "layer", "-ts", tensor_split, "--cache-ram", "0")
    if cpu:
        args += ("-ngl", "0")
    validate_placement_args(args)
    return args


def build_server_plan(model: Path, placement_args: Sequence[str]) -> CommandPlan:
    """Pin the loopback smoke endpoint. cache_prompt belongs to each request."""
    if str(model).startswith("-"):
        raise ValueError("Model path must not be a command-line option")
    placement = tuple(placement_args)
    validate_placement_args(placement)
    return CommandPlan(
        step="server",
        argv=(
            "llama-server",
            "-m",
            str(model),
            "--host",
            "127.0.0.1",
            "--port",
            "18446",
            *placement,
        ),
        cache_ram_mib=0,
        cache_prompt=False,
    )


def completion_payload(prompt: str) -> dict[str, str | bool]:
    return {"prompt": prompt, "cache_prompt": False}


def _canonical(payload: Mapping[str, Any]) -> bytes:
    # Unlike v1, preserve the complete BPW value. No whitespace or trailing newline.
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _validate_receipt(receipt: dict[str, Any]) -> None:
    try:
        _validator().validate(receipt)
        _validate_bpw(receipt["target_bpw"])
        datetime.fromisoformat(receipt["created_at_utc"])
    except (ValidationError, ValueError) as exc:
        raise ReceiptVerificationError("Invalid v2 receipt") from exc


def sign_receipt(
    private_key: Ed25519PrivateKey,
    *,
    model_sha256: str,
    imatrix_sha256: str,
    target_bpw: float,
    placement_args: Sequence[str],
    verdict: Verdict = "DRY_RUN",
    created_at_utc: datetime | None = None,
) -> bytes:
    """Sign all fields except signature. A gate caller supplies GO or NO_GO explicitly."""
    _validate_bpw(target_bpw)
    timestamp = created_at_utc or datetime.now(UTC)
    if timestamp.utcoffset() is None:
        raise ValueError("created_at_utc must be timezone-aware")
    payload: dict[str, Any] = {
        "key_id": compute_key_id(private_key.public_key()),
        "llama_cpp_commit": LLAMA_CPP_COMMIT,
        "model_sha256": model_sha256,
        "imatrix_sha256": imatrix_sha256,
        "target_bpw": float(target_bpw),
        "target_scoring": "measured",
        "placement_args": list(placement_args),
        "verdict": verdict,
        "exit_code": 2 if verdict == "NO_GO" else 0,
        "created_at_utc": timestamp.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    signature = private_key.sign(_canonical(payload))
    signed = {**payload, "signature": signature.hex()}
    _validate_receipt(signed)
    return _canonical(signed)


def _reject_constant(value: str) -> NoReturn:
    raise ReceiptVerificationError(f"Non-finite JSON number: {value}")


def verify_receipt(raw: bytes, public_key: Ed25519PublicKey) -> dict[str, Any]:
    """Return authenticated fields only after checking the original bytes and trusted key."""
    try:
        receipt = json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
        if not isinstance(receipt, dict) or _canonical(receipt) != raw:
            raise ReceiptVerificationError("Non-canonical receipt bytes")
    except (ValueError, RecursionError) as exc:
        raise ReceiptVerificationError("Invalid receipt encoding") from exc
    _validate_receipt(receipt)
    if receipt["key_id"] != compute_key_id(public_key):
        raise ReceiptVerificationError("key_id mismatch")
    signature = bytes.fromhex(receipt.pop("signature"))
    try:
        public_key.verify(signature, _canonical(receipt))
    except InvalidSignature as exc:
        raise ReceiptVerificationError("Invalid Ed25519 signature") from exc
    return receipt
