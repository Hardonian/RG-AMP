"""Non-root, Termux-portable advisory GPU leasing without hardcoded temp paths or `sudo`.

Lock directory resolves strictly from `${TMPDIR:-${HOME}/.cache/ai-standards/tmp}`.
Zero raw PCI BDFs or GPU UUIDs are ever persisted in lease metadata.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any


class GpuLeaseBusyError(RuntimeError):
    """Raised when an advisory GPU lease is already held by another process."""


def resolve_lease_dir(base_dir: Path | None = None) -> Path:
    """Resolve portable lease directory using `${TMPDIR:-${HOME}/.cache/ai-standards/tmp}`."""
    if base_dir is not None:
        root = base_dir
    else:
        env_tmp = os.environ.get("TMPDIR", "").strip()
        root = Path(env_tmp) if env_tmp else Path.home() / ".cache" / "ai-standards" / "tmp"
    lease_dir = root / "rgamp-gpu-leases"
    lease_dir.mkdir(parents=True, exist_ok=True)
    return lease_dir


@dataclass(frozen=True)
class LeaseMetadata:
    """Sanitized advisory GPU lease record."""

    lease_name: str
    gpu_indices: tuple[int, ...]
    holder: str
    pid: int
    acquired_at_utc: str
    ttl_seconds: int

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["gpu_indices"] = list(self.gpu_indices)
        return payload


def _try_lock_file(fh: IO[str]) -> bool:
    if sys.platform == "win32":
        import msvcrt

        try:
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    else:
        import fcntl

        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            return False


def _unlock_file(fh: IO[str]) -> None:
    if sys.platform == "win32":
        import msvcrt

        with contextlib.suppress(OSError):
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        with contextlib.suppress(OSError):
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


class GpuLease:
    """Cross-platform advisory file lock for coordinating multi-GPU runs without `sudo`."""

    def __init__(
        self,
        gpu_indices: Sequence[int] = (0,),
        *,
        holder: str = "rgamp",
        ttl_seconds: int = 3600,
        timeout_seconds: float = 0.0,
        base_dir: Path | None = None,
    ) -> None:
        self.gpu_indices = tuple(sorted(set(int(i) for i in gpu_indices)))
        self.holder = holder
        self.ttl_seconds = int(ttl_seconds)
        self.timeout_seconds = float(timeout_seconds)
        self.lease_dir = resolve_lease_dir(base_dir)
        suffix = "_".join(str(i) for i in self.gpu_indices) if self.gpu_indices else "cpu"
        self.lease_name = f"gpu_{suffix}"
        self.lock_path = self.lease_dir / f"{self.lease_name}.lock"
        self.meta_path = self.lease_dir / f"{self.lease_name}.meta.json"
        self._fh: IO[str] | None = None
        self.metadata: LeaseMetadata | None = None

    def acquire(self) -> LeaseMetadata:
        deadline = time.monotonic() + max(0.0, self.timeout_seconds)
        # Ensure lock file has at least 1 byte for Windows msvcrt byte-range locking.
        if not self.lock_path.exists():
            self.lock_path.write_text("0", encoding="utf-8")

        while True:
            fh = self.lock_path.open("r+", encoding="utf-8")
            if _try_lock_file(fh):
                self._fh = fh
                meta = LeaseMetadata(
                    lease_name=self.lease_name,
                    gpu_indices=self.gpu_indices,
                    holder=self.holder,
                    pid=os.getpid(),
                    acquired_at_utc=datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    ttl_seconds=self.ttl_seconds,
                )
                tmp_meta = self.lease_dir / f".{self.lease_name}.{os.getpid()}.tmp"
                tmp_meta.write_text(json.dumps(meta.to_dict(), sort_keys=True), encoding="utf-8")
                os.replace(tmp_meta, self.meta_path)
                self.metadata = meta
                return meta

            fh.close()
            if time.monotonic() >= deadline:
                existing = self.read_metadata()
                raise GpuLeaseBusyError(
                    f"Advisory GPU lease '{self.lease_name}' is busy "
                    f"(current holder metadata: {existing})."
                )
            time.sleep(0.05)

    def release(self) -> None:
        if self._fh is not None:
            try:
                if self.meta_path.exists():
                    self.meta_path.unlink()
            except OSError:
                pass
            _unlock_file(self._fh)
            self._fh.close()
            self._fh = None
            self.metadata = None

    def read_metadata(self) -> dict[str, Any] | None:
        if not self.meta_path.exists():
            return None
        try:
            return json.loads(self.meta_path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]
        except Exception:
            return None

    def __enter__(self) -> LeaseMetadata:
        return self.acquire()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()
