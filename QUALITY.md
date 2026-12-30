# QUALITY.md — Outcome Contract & Verification Gates

## 1. Outcome Contract
- **Primary Deliverable:** `rgamp-gguf` Apache 2.0 Python CLI and library for router-guided imatrix calibration planning, exact HiGHS MCKP mixed-precision packing, 3-baseline evaluation gating, and Ed25519-signed provenance receipts targeting stock mainline `llama.cpp v1.2.0`.
- **Release Maturity:** Phase 0 Internal Research / Pre-Release (34/100 Dec 26 Red-Team Audit).
- **Core Scientific Standard:** RG-AMP MUST beat stock `llama-quantize --imatrix --target-bpw --target-scoring measured` (Baseline #2) at matched byte size on real EPYC multi-seed runs to advance past Phase 0. Failure returns exit code `2` (`NO_GO`).

## 2. Mandatory Local Gates (CPU-Only / CI)
Every change must pass all gates with exit code `0`:
1. `ruff check src tests` — zero lint/security (`S`) warnings.
2. `ruff format --check src tests` — consistent formatting.
3. `mypy src` — strict static typing cleanly passing.
4. `env -u TMPDIR bash -n scripts/epyc_verify.sh` — valid POSIX/Bash syntax with `TMPDIR` unset.
5. `pytest -q` — full unit, property, contract, crypto, and CLI end-to-end test suite passing on explicitly synthetic fixtures.

## 3. Correctness & Safety Invariants
- **Zero `shell=True`:** All subprocess calls use explicit `list[str]` argv arrays.
- **Determinism Pin (`arXiv:2609.04748v3`):** Every probe/eval command builder pins `--cache-ram 0` and `cache_prompt: false`; enabling prompt cache during golden evals raises a hard error.
- **Regex Collision Freedom (`doi:10.20944/preprints202610.1935.v1`):** Every emitted tensor-type rule is anchored (`^...$`) and mechanically verified to match exactly one tensor with zero overlaps and zero downgrades of protected tensors.
- **Contamination Rejection (`arXiv:2612.40417v1`):** Calibration vs evaluation prompt SHA-256 overlap is blocked before calibration proceeds.
- **No Silent Omissions:** Solver diff reports account for every tensor in the inspected model (upgraded, downgraded, pinned, unchanged).
- **No Re-Quantization Loss Compounding:** Non-BF16/F16/F32 inputs are refused unless `--allow-requantize` is explicitly passed and recorded as `status="degraded"` in the receipt.
- **Hardware Privacy:** Zero raw PCI BDFs (`0000:xx:yy.z`) or GPU UUIDs appear in CLI output, JSON payloads, logs, or receipts.
- **Storage Safety:** Pre-flight disk check aborts before writes at `>=70%` disk usage; all outputs write atomically via `.tmp` + rename.

## 4. Hygiene Rules
- Never fabricate GPU tok/s, perplexity, KLD, or needle-in-a-haystack metrics.
- Mark every synthetic fixture with `"synthetic": true` (or explicit `SYNTHETIC` naming).
- Keep experimental hidden-state activation math (`src/rgamp/experimental/feed_activation.py`) decoupled from stock text `llama-imatrix` calibration.
