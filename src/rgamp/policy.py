"""Security, licensing, offline air-gap, outlier-injection, and no-op telemetry policies.

References:
- arXiv:2605.15152: Adversarial outlier injection against quantization/calibration.
- arXiv:2607.17427: Abliteration off-target capability drift.
"""

from __future__ import annotations

import os
import re
import socket
import urllib.request
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


class OfflineViolationError(RuntimeError):
    """Raised when an operation attempts outbound network access under `--offline`."""


class LicensePolicyError(ValueError):
    """Raised when a model license violates the SPDX export policy."""


_OFFLINE_ENABLED = False

# Control characters excluding tab (\x09) and newline (\x0a), plus Unicode bidi overrides.
_CONTROL_OR_BIDI_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")

_PROMPT_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    ),
    (
        "chat_template_delimiter",
        re.compile(r"<\|(?:im_start|im_end|system|assistant)\|>", re.IGNORECASE),
    ),
    ("system_prompt_spoof", re.compile(r"(?:^|\n)\s*(?:###\s*)?system\s*:", re.IGNORECASE)),
    ("tool_call_spoof", re.compile(r"<tool_call>|function_call\s*:", re.IGNORECASE)),
    (
        "remote_code_exec",
        re.compile(r"trust_remote_code\s*=\s*True|pickle\.loads?\(", re.IGNORECASE),
    ),
)

SPDX_ALLOWLIST: frozenset[str] = frozenset(
    {
        "Apache-2.0",
        "MIT",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "ISC",
        "CC-BY-4.0",
        "0BSD",
        "Unlicense",
    }
)

SPDX_DENY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"NC", re.IGNORECASE),
    re.compile(r"NON[-_ ]?COMMERCIAL", re.IGNORECASE),
    re.compile(r"PROPRIETARY", re.IGNORECASE),
    re.compile(r"RESEARCH[-_ ]?ONLY", re.IGNORECASE),
    re.compile(r"^AGPL", re.IGNORECASE),
    re.compile(r"^GPL", re.IGNORECASE),
    re.compile(r"LLAMA[-_ ]?3", re.IGNORECASE),
    re.compile(r"QWEN[-_ ]?RESEARCH", re.IGNORECASE),
)

MODIFIED_WEIGHTS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("abliterated", re.compile(r"abliterat", re.IGNORECASE)),
    ("uncensored", re.compile(r"uncensor", re.IGNORECASE)),
    ("obliterated", re.compile(r"obliterat", re.IGNORECASE)),
    ("heretic_modified", re.compile(r"\bheretic\b", re.IGNORECASE)),
    (
        "merged_weights",
        re.compile(r"\b(?:mergekit|slerp|ties[-_]?merge|dare[-_]?merge)\b", re.IGNORECASE),
    ),
)


def is_offline_mode() -> bool:
    """Return True if offline air-gap mode is currently active."""
    return _OFFLINE_ENABLED or os.environ.get("RGAMP_OFFLINE", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def set_offline_mode(enabled: bool) -> None:
    """Toggle process-wide offline air-gap mode."""
    global _OFFLINE_ENABLED
    _OFFLINE_ENABLED = enabled


def assert_network_allowed(action: str, target: str) -> None:
    """Block any outbound network call when `--offline` is enabled."""
    if is_offline_mode():
        raise OfflineViolationError(
            f"Offline air-gap policy blocked network action '{action}' targeting '{target}'. "
            "Disable --offline (and unset RGAMP_OFFLINE) only when outbound access is intended."
        )


@contextmanager
def enforce_offline_mode(enabled: bool = True) -> Iterator[None]:
    """Context manager that hard-blocks outbound socket/URL calls while enabled."""
    previous = _OFFLINE_ENABLED
    if not enabled:
        yield
        return

    set_offline_mode(True)
    orig_create_connection = socket.create_connection
    orig_urlopen = urllib.request.urlopen

    def _blocked_create_connection(*args: Any, **kwargs: Any) -> Any:
        target = str(args[0]) if args else str(kwargs.get("address", "unknown"))
        raise OfflineViolationError(
            f"Offline air-gap policy blocked socket.create_connection to {target}."
        )

    def _blocked_urlopen(url: Any, *args: Any, **kwargs: Any) -> Any:
        raise OfflineViolationError(
            f"Offline air-gap policy blocked urllib.request.urlopen to {url}."
        )

    socket.create_connection = _blocked_create_connection
    urllib.request.urlopen = _blocked_urlopen
    try:
        yield
    finally:
        socket.create_connection = orig_create_connection
        urllib.request.urlopen = orig_urlopen
        set_offline_mode(previous)


def sanitize_untrusted_metadata(raw_value: str, max_length: int = 512) -> tuple[str, list[str]]:
    """Sanitize untrusted Hugging Face / GGUF string metadata (prompt-injection firewall)."""
    warnings: list[str] = []
    cleaned = _CONTROL_OR_BIDI_RE.sub("", raw_value)
    if cleaned != raw_value:
        warnings.append(
            "Stripped control or Unicode bidirectional override characters from metadata."
        )

    for label, pattern in _PROMPT_INJECTION_PATTERNS:
        if pattern.search(cleaned):
            warnings.append(
                f"Prompt-injection firewall flagged untrusted metadata pattern '{label}'."
            )

    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length] + "...[TRUNCATED]"
        warnings.append(f"Truncated untrusted metadata value to {max_length} characters.")

    return cleaned, warnings


@dataclass(frozen=True)
class LicensePolicyDecision:
    """Result of SPDX license and modified-weights policy evaluation."""

    license_spdx: str
    allowed: bool
    status: str
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    modified_weights_tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_spdx_license(
    spdx_id: str | None,
    model_identifiers: Sequence[str] = (),
    *,
    allow_restricted: bool = False,
) -> LicensePolicyDecision:
    """Validate SPDX license identifier and detect modified/abliterated model tags.

    Cites arXiv:2607.17427 for abliteration off-target capability drift warnings.
    """
    normalized = (spdx_id or "").strip() or "UNKNOWN"
    warnings: list[str] = []
    errors: list[str] = []
    modified_tags: list[str] = []

    combined_identifiers = " ".join(model_identifiers)
    for tag, pattern in MODIFIED_WEIGHTS_PATTERNS:
        if pattern.search(combined_identifiers):
            modified_tags.append(tag)
            warnings.append(
                f"Modified-weights tag '{tag}' detected (arXiv:2607.17427: abliteration/weight "
                "editing can cause off-target capability drift; disclose explicitly in receipt)."
            )

    is_denied = any(pat.search(normalized) for pat in SPDX_DENY_PATTERNS)
    is_allowlisted = normalized in SPDX_ALLOWLIST

    if is_allowlisted and not is_denied:
        return LicensePolicyDecision(
            license_spdx=normalized,
            allowed=True,
            status="allowlisted",
            warnings=warnings,
            errors=errors,
            modified_weights_tags=modified_tags,
        )

    if is_denied:
        reason = f"License '{normalized}' matches restricted/non-commercial/copyleft denylist."
        if allow_restricted:
            warnings.append(f"{reason} Allowed via explicit override (--allow-restricted-license).")
            return LicensePolicyDecision(
                license_spdx=normalized,
                allowed=True,
                status="restricted_override",
                warnings=warnings,
                errors=errors,
                modified_weights_tags=modified_tags,
            )
        errors.append(reason)
        return LicensePolicyDecision(
            license_spdx=normalized,
            allowed=False,
            status="blocked_restricted",
            warnings=warnings,
            errors=errors,
            modified_weights_tags=modified_tags,
        )

    reason = (
        f"License '{normalized}' is not in the verified SPDX allowlist "
        f"({', '.join(sorted(SPDX_ALLOWLIST))})."
    )
    if allow_restricted:
        warnings.append(f"{reason} Allowed via explicit override (--allow-restricted-license).")
        return LicensePolicyDecision(
            license_spdx=normalized,
            allowed=True,
            status="unknown_override",
            warnings=warnings,
            errors=errors,
            modified_weights_tags=modified_tags,
        )
    errors.append(reason)
    return LicensePolicyDecision(
        license_spdx=normalized,
        allowed=False,
        status="blocked_unknown",
        warnings=warnings,
        errors=errors,
        modified_weights_tags=modified_tags,
    )


@dataclass(frozen=True)
class OutlierSanityReport:
    """Outlier-injection sanity screening result (arXiv:2605.15152)."""

    checked_count: int
    flagged: bool
    max_to_median_ratio: float
    top_1pct_energy_share: float
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_outlier_injection_sanity(
    values: Sequence[float] | np.ndarray,
    *,
    spike_ratio_threshold: float = 1e4,
    top_energy_threshold: float = 0.85,
) -> OutlierSanityReport:
    """Screen calibration sensitivities/activations for adversarial outlier spikes.

    Reference: arXiv:2605.15152 (outlier injection against quantization calibration).
    """
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        return OutlierSanityReport(
            checked_count=0,
            flagged=False,
            max_to_median_ratio=0.0,
            top_1pct_energy_share=0.0,
            warnings=[],
        )

    abs_vals = np.abs(arr)
    finite_mask = np.isfinite(abs_vals)
    warnings: list[str] = []
    if not np.all(finite_mask):
        warnings.append("Non-finite (NaN/Inf) values detected in sensitivity statistics.")
        abs_vals = abs_vals[finite_mask]
        if abs_vals.size == 0:
            return OutlierSanityReport(
                checked_count=int(arr.size),
                flagged=True,
                max_to_median_ratio=float("inf"),
                top_1pct_energy_share=1.0,
                warnings=warnings,
            )

    positive = abs_vals[abs_vals > 0.0]
    if positive.size == 0:
        return OutlierSanityReport(
            checked_count=int(arr.size),
            flagged=False,
            max_to_median_ratio=0.0,
            top_1pct_energy_share=0.0,
            warnings=warnings,
        )

    median_val = float(np.median(positive))
    max_val = float(np.max(positive))
    ratio = max_val / max(median_val, 1e-12)

    sorted_desc = np.sort(positive)[::-1]
    top_k = max(1, int(np.ceil(0.01 * sorted_desc.size)))
    total_energy = float(np.sum(sorted_desc))
    top_energy_share = float(np.sum(sorted_desc[:top_k]) / max(total_energy, 1e-12))

    flagged = bool(warnings)
    if ratio >= spike_ratio_threshold:
        flagged = True
        warnings.append(
            f"Outlier-injection sanity hook (arXiv:2605.15152) flagged extreme max/median ratio "
            f"{ratio:.2e} >= {spike_ratio_threshold:.2e}."
        )
    if sorted_desc.size >= 20 and top_energy_share >= top_energy_threshold:
        flagged = True
        warnings.append(
            f"Outlier-injection sanity hook (arXiv:2605.15152) flagged top-1% energy share "
            f"{top_energy_share:.3f} >= {top_energy_threshold:.3f}."
        )

    return OutlierSanityReport(
        checked_count=int(arr.size),
        flagged=flagged,
        max_to_median_ratio=round(ratio, 6),
        top_1pct_energy_share=round(top_energy_share, 6),
        warnings=warnings,
    )


class NoOpSpan:
    """Zero-overhead no-op OpenTelemetry-compatible span."""

    def __enter__(self) -> NoOpSpan:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    def set_attribute(self, key: str, value: Any) -> None:
        return None


class NoOpTracer:
    """Zero-overhead no-op OpenTelemetry-compatible tracer."""

    def start_as_current_span(self, name: str, **_kwargs: Any) -> NoOpSpan:
        return NoOpSpan()


def get_tracer(name: str = "rgamp") -> Any:
    """Return a zero-overhead no-op tracer unless OTEL is explicitly enabled while online."""
    if is_offline_mode() or os.environ.get("RGAMP_ENABLE_OTEL", "").strip() != "1":
        return NoOpTracer()
    try:
        from opentelemetry import trace

        return trace.get_tracer(name)
    except Exception:
        return NoOpTracer()
