"""RG-AMP (`rgamp-gguf`): Router-Guided imatrix & Asymmetric Mixed-Precision GGUF Packing.

Status: Phase 0 Internal Research / Pre-Release (34/100 Dec 26 Red-Team Audit).
Targets stock mainline `llama.cpp v1.2.0` (no hard fork).
"""

from __future__ import annotations

__all__ = [
    "PHASE_STATUS",
    "TARGET_LLAMA_CPP_VERSION",
    "__version__",
]

__version__ = "0.1.0a0"
PHASE_STATUS = "Phase 0 Internal Research / Pre-Release (34/100 Dec 26 Red-Team Audit)"
TARGET_LLAMA_CPP_VERSION = "v1.2.0"
