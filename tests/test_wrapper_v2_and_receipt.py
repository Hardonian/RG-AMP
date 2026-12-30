"""Synthetic CPU-only fixtures. Never launch a llama.cpp binary or access a model."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import gguf
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import load_pem_public_key
from jsonschema import Draft202012Validator, ValidationError

from rgamp import cli, sensitivity
from rgamp import wrapper_v2 as v2
from rgamp.gguf_inspector import TensorDescriptor, classify_tensor
from rgamp.receipt import ReceiptVerificationError, compute_key_id, generate_ed25519_keypair

SPLIT = ("-sm", "layer", "-ts", "4,0,2", "--cache-ram", "0")
MODEL_HASH = "a" * 64
IMATRIX_HASH = "b" * 64
FIXED_TIME = datetime(2026, 12, 30, 12, 0, tzinfo=UTC)


@pytest.fixture
def tensors() -> tuple[TensorDescriptor, ...]:
    return (
        classify_tensor("blk.0.attn_q.weight", (256, 256), "BF16"),
        classify_tensor("blk.10.attn_q.weight", (256, 256), "F16"),
        classify_tensor("output_norm.weight", (256,), "F32"),
    )


def test_sanitizer_and_measured_argv(tmp_path: Path, tensors: tuple[TensorDescriptor, ...]) -> None:
    text = (
        "# synthetic overrides\n"
        "blk.10.attn_q.weight=iq3_s  # inline comment\n"
        "output_norm.weight=q5_K\n"
        r"^blk\.0\.attn_q\.weight$=q5_K"
        "\n"
    )
    clean = v2.sanitize_tensor_type_file(text, tensors)
    assert clean == "^blk\\.0\\.attn_q\\.weight$=q5_K\n^blk\\.10\\.attn_q\\.weight$=iq3_s\n"
    assert v2.sanitize_tensor_type_file(clean, tensors) == clean
    assert v2.sanitize_tensor_type_file("output_norm.weight=f32", tensors) == ""

    rules = tmp_path / "types.txt"
    build = partial(
        v2.build_quantize_argv,
        model=Path("base.gguf"),
        imatrix=Path("probe.gguf"),
        output=Path("out.gguf"),
        target_bpw=5.1267,
    )
    stock = build()
    assert stock == (
        "llama-quantize",
        "--imatrix",
        "probe.gguf",
        "--target-bpw",
        "5.1267",
        "--target-scoring",
        "measured",
        "base.gguf",
        "out.gguf",
    )
    rules.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="sanitized"):
        build(tensor_type_file=rules, tensors=tensors)
    rules.write_bytes(clean.encode())
    argv = build(tensor_type_file=rules, tensors=tensors)
    assert argv == (*stock[:-2], "--tensor-type-file", str(rules), *stock[-2:])
    rules.write_bytes(b"")
    assert build(tensor_type_file=rules, tensors=tensors) == stock


@pytest.mark.parametrize("bad", ["Q5_K_M", "IQ3_XS", "Q5_K", "q5_k", "unknown", ""])
def test_reject_recipe_or_invalid_type(bad: str, tensors: tuple[TensorDescriptor, ...]) -> None:
    with pytest.raises(ValueError, match="ggml type"):
        v2.sanitize_tensor_type_file(f"blk.0.attn_q.weight={bad}", tensors)


@pytest.mark.parametrize(
    "rule",
    [
        "unknown.weight=q5_K",
        "^blk.*$=q5_K",
        r"^blk\.0\.attn_q\.weight$=q5_K blk.0.attn_q.weight=iq3_s",
    ],
)
def test_reject_unknown_or_overlapping_rules(
    rule: str, tensors: tuple[TensorDescriptor, ...]
) -> None:
    with pytest.raises(ValueError):
        v2.sanitize_tensor_type_file(rule, tensors)


def test_server_pins_and_request() -> None:
    assert v2.build_placement_args("4,0,2") == SPLIT
    cpu = v2.build_placement_args("4,0,2", cpu=True)
    assert cpu == (*SPLIT, "-ngl", "0")
    plan = v2.build_server_plan(Path("out.gguf"), cpu)
    assert plan.argv == (
        "llama-server",
        "-m",
        "out.gguf",
        "--host",
        "127.0.0.1",
        "--port",
        "18446",
        *cpu,
    )
    assert plan.cache_ram_mib == 0 and plan.cache_prompt is False
    assert v2.completion_payload("synthetic") == {"prompt": "synthetic", "cache_prompt": False}


@pytest.mark.parametrize(
    "bad",
    [
        (*SPLIT, "--rpc", "host:1"),
        (*SPLIT, "--rpc=host:1"),
        ("-sm", "tensor", *SPLIT[2:]),
        ("--split-mode=tensor", *SPLIT[2:]),
        (*SPLIT, "--split-mode", "tensor"),
        (*SPLIT[:-1], "1"),
        (*SPLIT, "--cache-ram", "0"),
        (*SPLIT, "-ngl"),
        (*SPLIT, "--nextn"),
        (*SPLIT, "--dkl-probe"),
        SPLIT[:4],
    ],
)
def test_forbidden_server_args(bad: tuple[str, ...]) -> None:
    with pytest.raises(ValueError):
        v2.build_server_plan(Path("out.gguf"), bad)


@pytest.mark.parametrize("split", ["", "0,0", "-1,2", "1,,2", "1,2\n", "1,inf", "1," * 16 + "1"])
def test_invalid_layer_counts(split: str) -> None:
    with pytest.raises(ValueError):
        v2.build_placement_args(split)


@pytest.fixture
def key() -> Ed25519PrivateKey:
    return Ed25519PrivateKey.generate()


def _sign(
    key: Ed25519PrivateKey, target_bpw: float = 5.1267, verdict: v2.Verdict = "DRY_RUN"
) -> bytes:
    return v2.sign_receipt(
        key,
        model_sha256=MODEL_HASH,
        imatrix_sha256=IMATRIX_HASH,
        target_bpw=target_bpw,
        placement_args=SPLIT,
        verdict=verdict,
        created_at_utc=FIXED_TIME,
    )


@pytest.fixture
def raw(key: Ed25519PrivateKey) -> bytes:
    return _sign(key)


@pytest.fixture
def schema() -> Draft202012Validator:
    path = Path(__file__).resolve().parents[1] / "schemas" / "rgamp-receipt-v2.schema.json"
    document = json.loads(path.read_bytes())
    Draft202012Validator.check_schema(document)
    return Draft202012Validator(document)


def test_canonical_round_trip(
    key: Ed25519PrivateKey, raw: bytes, schema: Draft202012Validator
) -> None:
    signed = json.loads(raw)
    schema.validate(signed)
    assert raw == json.dumps(signed, sort_keys=True, separators=(",", ":")).encode()
    fields = v2.verify_receipt(raw, key.public_key())
    assert fields == {
        "key_id": compute_key_id(key.public_key()),
        "llama_cpp_commit": "f7415fd02db02b0b1e0285cebf85ea1eddb6130c",
        "model_sha256": MODEL_HASH,
        "imatrix_sha256": IMATRIX_HASH,
        "target_bpw": 5.1267,
        "target_scoring": "measured",
        "placement_args": list(SPLIT),
        "verdict": "DRY_RUN",
        "exit_code": 0,
        "created_at_utc": "2026-12-30T12:00:00Z",
    }
    assert _sign(key) == raw


@pytest.mark.parametrize("target", [0.0, 16.0])
def test_stock_bounds_and_gate_exit_codes(key: Ed25519PrivateKey, target: float) -> None:
    assert v2.verify_receipt(_sign(key, target, "GO"), key.public_key())["exit_code"] == 0
    assert v2.verify_receipt(_sign(key, target, "NO_GO"), key.public_key())["exit_code"] == 2


def test_tamper_and_wrong_key(key: Ed25519PrivateKey, raw: bytes) -> None:
    changed = bytearray(raw)
    changed[raw.index(IMATRIX_HASH.encode())] ^= 1
    with pytest.raises(ReceiptVerificationError, match="signature"):
        v2.verify_receipt(bytes(changed), key.public_key())
    for bad in (
        raw + b"\n",
        b" " + raw,
        raw.replace(b"5.1267", b"5.12670"),
        raw.replace(b"{", b'{"target_bpw":5.1267,', 1),
        b"\xff" + raw,
    ):
        with pytest.raises(ReceiptVerificationError):
            v2.verify_receipt(bad, key.public_key())
    with pytest.raises(ReceiptVerificationError, match="key_id"):
        v2.verify_receipt(raw, Ed25519PrivateKey.generate().public_key())
    signed = json.loads(raw)
    signed["key_id"] = "0" * 16
    with pytest.raises(ReceiptVerificationError, match="key_id"):
        v2.verify_receipt(
            json.dumps(signed, sort_keys=True, separators=(",", ":")).encode(), key.public_key()
        )


def test_strict_schema_and_verify(
    raw: bytes, key: Ed25519PrivateKey, schema: Draft202012Validator
) -> None:
    signed = json.loads(raw)
    invalid = [{k: v for k, v in signed.items() if k != field} for field in signed]
    invalid.extend(
        {**signed, **change}
        for change in (
            {"unexpected": True},
            {"model_sha256": "a" * 63},
            {"imatrix_sha256": "g" * 64},
            {"llama_cpp_commit": "f7415fd"},
            {"key_id": "A" * 16},
            {"signature": "0" * 127},
            {"verdict": "PASS"},
            {"exit_code": 2},
            {"target_scoring": "estimated"},
            {"target_bpw": -0.01},
            {"target_bpw": 16.01},
            {"target_bpw": True},
            {"placement_args": [*SPLIT, "--rpc"]},
            {"created_at_utc": "2026-12-30T12:00:00+00:00"},
        )
    )
    for bad in invalid:
        with pytest.raises(ValidationError):
            schema.validate(bad)
        with pytest.raises(ReceiptVerificationError):
            v2.verify_receipt(
                json.dumps(bad, sort_keys=True, separators=(",", ":")).encode(), key.public_key()
            )


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1e999", "-1", "17"])
def test_invalid_bpw_rejected_before_signing_and_on_wire(
    key: Ed25519PrivateKey, raw: bytes, value: str
) -> None:
    target = float(value)
    with pytest.raises(ValueError):
        v2.build_quantize_argv(
            model=Path("base"), imatrix=Path("probe"), output=Path("out"), target_bpw=target
        )
    with pytest.raises(ValueError):
        _sign(key, target)
    with pytest.raises(ReceiptVerificationError):
        v2.verify_receipt(raw.replace(b"5.1267", value.encode()), key.public_key())


def test_dry_run_cli_without_subprocess_or_model_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsysbinary: pytest.CaptureFixture[bytes]
) -> None:
    blocked = Mock(side_effect=AssertionError("No subprocesses allowed"))
    monkeypatch.setattr("subprocess.run", blocked)
    monkeypatch.setattr("subprocess.Popen", blocked)
    private, public = tmp_path / "key.pem", tmp_path / "pub.pem"
    generate_ed25519_keypair(private, public)
    argv = [
        "wrap-v2",
        "--dry-run",
        "--model",
        str(tmp_path / "missing.gguf"),
        "--imatrix",
        str(tmp_path / "missing-probe.gguf"),
        "--output",
        str(tmp_path / "out.gguf"),
        "--target-bpw",
        "5.1267",
        "--model-sha256",
        MODEL_HASH,
        "--imatrix-sha256",
        IMATRIX_HASH,
        "--private-key",
        str(private),
        "-ts",
        "4,0,2",
        "--cpu",
    ]
    assert cli.main(argv) == 0
    captured = capsysbinary.readouterr()
    public_key = load_pem_public_key(public.read_bytes())
    assert isinstance(public_key, Ed25519PublicKey)
    receipt = v2.verify_receipt(captured.out, public_key)
    assert receipt["verdict"] == "DRY_RUN" and receipt["exit_code"] == 0
    assert receipt["placement_args"] == [*SPLIT, "-ngl", "0"]
    plan = json.loads(captured.err)
    assert plan["cache_prompt"] is False
    assert plan["server"][-8:] == receipt["placement_args"]
    assert plan["quantize"][0] == "llama-quantize"
    assert not (tmp_path / "out.gguf").exists()
    for forbidden in (["--rpc=host:1"], ["-sm", "tensor"], ["--cache-ram", "1"]):
        with pytest.raises(SystemExit, match="2"):
            cli.main([*argv, *forbidden])
    blocked.assert_not_called()


def test_python314_help(capsys: pytest.CaptureFixture[str]) -> None:
    for command in ("detect", "wrap-v2"):
        with pytest.raises(SystemExit, match="0"):
            cli.main([command, "--help"])
        help_text = capsys.readouterr().out
        assert ("<80%" if command == "detect" else "--dry-run") in help_text
        assert "%%" not in help_text


def test_probe_and_stats_skipped_before_array_conversion(monkeypatch: pytest.MonkeyPatch) -> None:
    class Ignored:
        def __init__(self, name: str) -> None:
            self.name = name

        @property
        def data(self) -> Any:
            raise AssertionError(f"Read ignored tensor {self.name}")

    fields = {
        "imatrix.probe.tensors": ["blk.0.attn_q.weight"],
        "imatrix.probe.types": ["q5_K"],
        "imatrix.probe.dkl": [0.125],
        "rgamp.synthetic": True,
    }
    reader = SimpleNamespace(
        get_field=lambda name: (
            SimpleNamespace(contents=lambda: fields[name]) if name in fields else None
        ),
        tensors=[
            Ignored("imatrix.probe.dkl"),
            Ignored("imatrix.probe.tokens"),
            Ignored("blk.0.attn_q.weight.stats"),
            Ignored("blk.0.attn_q.weight.in_sum"),
            SimpleNamespace(name="blk.1.attn_q.weight.in_sum2", data=[1.0, 3.0]),
        ],
    )
    monkeypatch.setattr(gguf, "GGUFReader", Mock(return_value=reader))
    result = sensitivity.load_imatrix_gguf(Path("synthetic.gguf"))
    assert set(result.tensors) == {"blk.0.attn_q.weight", "blk.1.attn_q.weight"}
    assert result.tensors["blk.0.attn_q.weight"].dkl_by_type == {"Q5_K": 0.125}
    assert result.tensors["blk.1.attn_q.weight"].base_sensitivity == 2.0
    assert result.synthetic
