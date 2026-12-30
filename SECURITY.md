# SECURITY.md — Security Policy & Integrity Controls

## 1. Zero-Secrets, Zero-UUID, Zero-BDF Policy
- **Never** commit API tokens, private signing keys (`*.pem`, `*.rgamp.key`), hostnames/IPs, GPU UUIDs (`GPU-...`), or raw PCI Bus-Device-Function addresses (`0000:xx:yy.z`).
- `rgamp.hardware` automatically scrubs PCI BDF addresses and UUID strings from all parsed `nvidia-smi` output and JSON reports.

## 2. Ed25519 Provenance Key Custody
- Signed `*.rgamp.json` provenance receipts use **Ed25519** over canonical UTF-8 JSON (sorted keys, deterministic float rounding) paired with SHA-256 digests of the base checkpoint, calibration corpus, solver tensor-type file, and output GGUF.
- **Private key storage:** Generate keys locally via `rgamp receipt keygen`, store private PEM keys outside any Git repository with restrictive permissions (`0600` on POSIX / user-only ACL on Windows), and distribute only the public key PEM and `key_id`.
- **Verification:** Always pass `--public-key <pinned.pem>` to `rgamp receipt verify` in CI or deployment pipelines; any tampered byte, missing field, or mismatched key causes immediate rejection.

## 3. Untrusted Model & Metadata Firewall
- **No `trust_remote_code=True`:** RG-AMP never executes Python code embedded in model repositories.
- **No Pickle Deserialization:** RG-AMP never calls `pickle.load` or `torch.load` without safe formats; model inspection uses `gguf-py` (`np.memmap`) read-only header/tensor metadata parsing only.
- **Prompt-Injection Firewall:** Hugging Face model cards, remote registry metadata, and GGUF KV text fields are treated as untrusted data and sanitized via `rgamp.policy.sanitize_untrusted_metadata` (stripping control/bidi characters and flagging instruction-injection patterns).

## 4. Air-Gap (`--offline`) Enforcement
- Passing `--offline` activates a runtime network guard (`rgamp.policy.enforce_offline_mode`) that blocks outbound registry/hub calls and raises `OfflineViolationError` on any attempted network access.
- Optional OpenTelemetry hooks remain zero-overhead no-ops unless explicitly opted in and never transmit while `--offline` is active.

## 5. Modified Weights, Outlier Injection & License Compliance
- **License Gate:** `rgamp.policy.check_spdx_license` validates SPDX identifiers against an allowlist and flags non-commercial, restricted, or unknown licenses prior to packing/export.
- **Modified Weights Disclosure (`arXiv:2607.17427`):** Checkpoints tagged as abliterated, uncensored, merged, or modified are explicitly flagged for off-target drift risk and recorded in the signed receipt.
- **Outlier-Injection Sanity Check (`arXiv:2605.15152`):** Sensitivity/activation profiles are screened for adversarial outlier spikes that could distort imatrix curvature weighting.

## 6. Subprocess & Host Safety
- Zero `shell=True` subprocess calls anywhere in the codebase (`list[str]` argv only).
- Zero `sudo` usage; advisory GPU locks use `${TMPDIR:-${HOME}/.cache/ai-standards/tmp}` (never hardcoded `/tmp`).
- Pre-flight disk check aborts before writes if target storage usage is `>=70%`.
