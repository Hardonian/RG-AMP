"""Artifact & receipt registry adapters obeying `--offline` air-gap enforcement.

Includes a full local filesystem adapter plus Hugging Face, OCI, and S3 Phase 0 stubs.
Never uses `trust_remote_code=True` or pickle deserialization.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from rgamp.policy import assert_network_allowed
from rgamp.receipt import ReceiptVerificationResult, sha256_file, verify_receipt


@dataclass(frozen=True)
class RegistryRecord:
    """Metadata for a published artifact and signed `*.rgamp.json` receipt."""

    artifact_id: str
    artifact_path: str
    receipt_path: str
    artifact_sha256: str
    receipt_key_id: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RegistryAdapter(Protocol):
    """Protocol implemented by local and remote artifact registries."""

    def publish(
        self,
        artifact_id: str,
        artifact_path: Path,
        receipt_path: Path,
        *,
        public_key_pem: bytes | None = None,
    ) -> RegistryRecord: ...

    def fetch(self, artifact_id: str, destination_dir: Path) -> RegistryRecord: ...

    def list_artifacts(self) -> list[str]: ...


class LocalFilesystemRegistry:
    """Local air-gap-safe filesystem registry for GGUF artifacts and signed receipts."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _entry_dir(self, artifact_id: str) -> Path:
        safe_id = artifact_id.strip().replace("\\", "/").strip("/")
        if not safe_id or ".." in Path(safe_id).parts:
            raise ValueError(f"Invalid registry artifact_id: {artifact_id!r}")
        return self.root_dir / safe_id

    def publish(
        self,
        artifact_id: str,
        artifact_path: Path,
        receipt_path: Path,
        *,
        public_key_pem: bytes | None = None,
    ) -> RegistryRecord:
        manifest = json.loads(receipt_path.read_text(encoding="utf-8"))
        verification: ReceiptVerificationResult = verify_receipt(
            manifest, public_key_pem=public_key_pem
        )
        actual_sha = sha256_file(artifact_path)
        expected_sha = str(manifest["output_artifact"]["sha256"])
        if actual_sha != expected_sha:
            raise ValueError(
                f"Artifact SHA-256 mismatch before publish: file={actual_sha}, "
                f"receipt={expected_sha}."
            )

        entry_dir = self._entry_dir(artifact_id)
        entry_dir.mkdir(parents=True, exist_ok=True)

        dest_artifact = entry_dir / artifact_path.name
        dest_receipt = entry_dir / f"{artifact_path.stem}.rgamp.json"

        tmp_art = entry_dir / f".{artifact_path.name}.{os.getpid()}.tmp"
        shutil.copy2(artifact_path, tmp_art)
        os.replace(tmp_art, dest_artifact)

        tmp_rec = entry_dir / f".{dest_receipt.name}.{os.getpid()}.tmp"
        tmp_rec.write_text(
            json.dumps(manifest, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_rec, dest_receipt)

        return RegistryRecord(
            artifact_id=artifact_id,
            artifact_path=str(dest_artifact),
            receipt_path=str(dest_receipt),
            artifact_sha256=actual_sha,
            receipt_key_id=verification.key_id,
        )

    def fetch(self, artifact_id: str, destination_dir: Path) -> RegistryRecord:
        entry_dir = self._entry_dir(artifact_id)
        if not entry_dir.exists():
            raise FileNotFoundError(f"Artifact '{artifact_id}' not found in local registry.")

        receipts = sorted(entry_dir.glob("*.rgamp.json"))
        if not receipts:
            raise FileNotFoundError(f"No *.rgamp.json receipt found for '{artifact_id}'.")
        src_receipt = receipts[0]
        manifest = json.loads(src_receipt.read_text(encoding="utf-8"))
        verification = verify_receipt(manifest)

        artifact_name = str(manifest["output_artifact"]["filename"])
        src_artifact = entry_dir / artifact_name
        if not src_artifact.exists():
            raise FileNotFoundError(
                f"Artifact payload '{artifact_name}' missing for '{artifact_id}'."
            )

        destination_dir.mkdir(parents=True, exist_ok=True)
        dst_art = destination_dir / src_artifact.name
        dst_rec = destination_dir / src_receipt.name
        shutil.copy2(src_artifact, dst_art)
        shutil.copy2(src_receipt, dst_rec)

        return RegistryRecord(
            artifact_id=artifact_id,
            artifact_path=str(dst_art),
            receipt_path=str(dst_rec),
            artifact_sha256=sha256_file(dst_art),
            receipt_key_id=verification.key_id,
        )

    def list_artifacts(self) -> list[str]:
        found: list[str] = []
        for receipt in sorted(self.root_dir.rglob("*.rgamp.json")):
            rel = receipt.parent.relative_to(self.root_dir).as_posix()
            if rel not in found:
                found.append(rel)
        return found


class _RemoteRegistryStub:
    """Base Phase 0 remote stub that strictly enforces `--offline` before any action."""

    backend_name: str = "remote"
    extra_hint: str = ""

    def __init__(self, endpoint: str) -> None:
        self.endpoint = endpoint

    def _guard_online(self, action: str) -> None:
        assert_network_allowed(f"{self.backend_name}.{action}", self.endpoint)
        raise NotImplementedError(
            f"{self.backend_name} registry adapter targeting '{self.endpoint}' is a Phase 0 "
            f"stub{self.extra_hint}. Use LocalFilesystemRegistry for air-gapped workflows."
        )

    def publish(
        self,
        artifact_id: str,
        artifact_path: Path,
        receipt_path: Path,
        *,
        public_key_pem: bytes | None = None,
    ) -> RegistryRecord:
        _ = (artifact_id, artifact_path, receipt_path, public_key_pem)
        self._guard_online("publish")
        raise AssertionError("unreachable")

    def fetch(self, artifact_id: str, destination_dir: Path) -> RegistryRecord:
        _ = (artifact_id, destination_dir)
        self._guard_online("fetch")
        raise AssertionError("unreachable")

    def list_artifacts(self) -> list[str]:
        self._guard_online("list_artifacts")
        raise AssertionError("unreachable")


class HuggingFaceRegistryStub(_RemoteRegistryStub):
    """Phase 0 Hugging Face Hub stub (never enables `trust_remote_code=True`)."""

    backend_name = "huggingface"
    extra_hint = " (install optional extra `rgamp-gguf[hf]` for future Hub integration)"


class OCIRegistryStub(_RemoteRegistryStub):
    """Phase 0 OCI artifact registry stub."""

    backend_name = "oci"
    extra_hint = " (OCI ORAS integration planned post-Phase 0)"


class S3RegistryStub(_RemoteRegistryStub):
    """Phase 0 S3 object store registry stub."""

    backend_name = "s3"
    extra_hint = " (install optional extra `rgamp-gguf[s3]` for future S3 integration)"
