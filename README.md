# `rgamp-gguf` — Router-Guided imatrix & Asymmetric Mixed-Precision GGUF Packing

> **Phase 0 internal research / pre-release** · Dec 26 red-team audit 34/100
>
> **`NO_GO` (exit code 2)** for blind-pinned MCKP on dense Qwen3.5-4B. The v2 wrapper plans stock measured quantization and signs the dry run.

## Phase 0 EPYC results

On Dec 29, 2026, `rgamp gate` compared three quantizations of `Qwen3.5-4B-BF16.gguf` on an EPYC 7452 with 32 CPU threads and `-ngl 0`. The run used stock `llama.cpp b13805` (`7bbd21307`) built with CUDA 12.6. The RG-AMP file was 0.090% smaller than the stock measured file.

| Method | Achieved BPW | Mean OOD KLD (3 seeds) | 99.9% tail KLD | Top-1 agreement | CPU tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Q4_K_M` + imatrix | 5.1267 | 0.022584 | 0.575065 | 93.627% | 25.60 |
| Stock `--target-bpw 5.1267 --target-scoring measured` | 5.1267 | **0.013908** | **0.138052** | **94.804%** | **27.77** |
| RG-AMP `agentic-precision` MCKP | 5.1220 | 0.062553 | 0.739664 | 90.980% | 23.47 |

The candidate's mean KLD was **4.5×** that of stock measured scoring. Pinning embeddings and attention/SSM projections at high precision forced all 99 dense FFN tensors down to `iq3_s`. Stock scoring allocated bits using measured changes in KL divergence for each tensor.

The [Phase 0 report](docs/PHASE0_EPYC_RESULTS.md) covers the calibration, evaluation and signed receipt. The run left 64K needle recall and MoE routing metrics unmeasured. The repository tests use synthetic fixtures.

## v2 stock measured BPW

[`rgamp-gguf wrap-v2 --dry-run`](src/rgamp/wrapper_v2.py) targets stock `llama.cpp b13813` (`f7415fd`). The table above reports the earlier b13805 CPU run. Supply the target bits per weight (BPW) and an imatrix with `--dkl-probe` rows. The wrapper plans `llama-quantize --imatrix … --target-bpw … --target-scoring measured` and leaves tensor allocation to stock scoring.

Supply layer counts in device order for `-sm layer -ts`. The server plan sets `--cache-ram 0` and each completion request uses `cache_prompt: false`.

The CLI signs a canonical `DRY_RUN` receipt with Ed25519 using the supplied SHA-256 digests. It reads the signing key and [v2 schema](schemas/rgamp-receipt-v2.schema.json). The model and imatrix paths appear only in the planned commands. See the [offline verification tests](tests/test_wrapper_v2_and_receipt.py).

Custom MCKP overrides remain experimental. Revisit them on a real MoE such as `Qwen3.6-35B-A3B` or `Qwen4-35B-A3B` only if they reduce both router flips (`Δ_Q`) and KLD against stock measured scoring at matched size. Advancing past Phase 0 still requires the three-baseline gate on EPYC.

## Overview

`rgamp-gguf` is an **Apache 2.0** Python CLI and library for stock `llama.cpp`. The existing research commands support calibration, experimental packing and evaluation.

1. **Lazy GGUF v3 Inspection (`rgamp inspect`):** Uses `gguf-py` (`np.memmap`) to inspect headers and tensor maps without loading full BF16 weights into host RAM, with exact MoE role classification for `Qwen3.6-35B-A3B` and `Qwen4-35B-A3B` (`ffn_gate_inp` routers, shared experts, norms, `token_embd`, `output`, `mmproj`, Qwen4 20B n-gram embeddings, and 2B MTP tensors).
2. **Hardware Profiling (`rgamp detect`):** Parses mixed GPU hosts (e.g., V100 SM70 + P40 SM61 + RTX 3060 SM86) plus CPU/RAM/disk while scrubbing raw PCI BDF addresses and GPU UUIDs.
3. **Contamination-Guarded Calibration Planning (`rgamp calibrate`):** Builds `llama-imatrix --dkl-probe --output-format gguf --cache-ram 0` commands, checks calibration vs. evaluation SHA-256 prompt overlap (`arXiv:2612.40417v1`), checks per-expert activation entropy, and runs outlier-injection sanity checks (`arXiv:2605.15152`).
4. **Experimental MCKP Mixed-Precision Solver (`rgamp solve`):** Uses `scipy.optimize.milp` (HiGHS) to solve the exact Multiple-Choice Knapsack Problem over tensor sensitivity scores with Interface B/C coupled tensor groups (`arXiv:2607.20981v1`), hard-pinned critical tensors, collision-free anchored regex emission (`^blk\.0\.ffn_gate\.weight$`), explicit `--tensor-split` layer-count recommendations (`-sm layer -ts ...`), and full per-tensor diff reports against uniform `Q4_K_M`.
5. **Experimental Packing & Atomic Execution (`rgamp pack`):** Generates pure `argv` lists (zero `shell=True`) for `llama-quantize --imatrix ... --tensor-type-file ... --target-bpw ... --target-scoring measured --state-file ...`, enforcing `<80%` disk headroom, atomic `.tmp` rename, and BF16/F16 base checkpoint checks. Re-quantization is refused by default.
6. **3-Baseline Fair Evaluation & Kill Gate (`rgamp eval`, `rgamp gate`):** Compares:
   1. `Q4_K_M + imatrix`
   2. Stock `llama-quantize --imatrix --target-bpw --target-scoring measured`
   3. `RG-AMP`
   Returns exit code `0` (`GO`) only if RG-AMP beats Baseline #2 at matched byte size while satisfying profile numeric gates and determinism pins; otherwise returns exit code `2` (`NO_GO`).
7. **Ed25519 Signed Provenance Receipts (`rgamp receipt keygen|sign|verify`):** Produces canonical JSON `*.rgamp.json` manifests with SHA-256 artifact digests and Ed25519 signatures validated against [`schemas/rgamp.manifest.schema.json`](schemas/rgamp.manifest.schema.json).

## Verified Upstream Spec & Baked-In Red-Team Patches

- **Determinism Pin (`arXiv:2609.04748v3`):** Every probe and eval builder pins `--cache-ram 0` (overriding the 8192 MiB default) and per-request `cache_prompt: false`. Enabling prompt cache during golden evals fails loudly.
- **FEED Calibration Space (`arXiv:2612.29854v1`, `njustwhj/FEED-MoE`):** Router boundary normal synthesis (`d_ij = w_i - w_j`, RMSNorm gain transform, `i in TopKRouter(v_ij)`) operates strictly in **hidden-state activation space**, NOT discrete token IDs fed to stock `llama-imatrix`. It is isolated in `src/rgamp/experimental/feed_activation.py`.
- **TurboQuant Honesty (`arXiv:2504.19874`):** Stock mainline `llama.cpp v1.2.0` does **NOT** ship fused `tq3` CUDA kernels. TurboQuant does not work out-of-the-box with stock `llama.cpp`. External forks (`TheTom/llama-cpp-turboquant`, `AmesianX/TurboQuant`, `ik_llama.cpp #1509`) may only be documented as an optional `kv_compression_ref` field in manifests.
- **`--tensor-split` Layer vs. Byte Reality:** Stock `--tensor-split` allocates proportional **layer counts**, not exact byte budgets. `rgamp solve` computes both exact byte-constrained MCKP and an explicit layer-count split (`-sm layer -ts N0,N1,N2`) accounting for 300–900 MiB CUDA context overhead per GPU and `>=2048 MiB` free headroom on V100 SM70.
- **No Re-Quantization Loss Compounding:** Non-BF16/F16/F32 inputs are refused by default; overriding via `--allow-requantize` marks the receipt `status="degraded"`.
- **Regex Collision Protection (`doi:10.20944/preprints202610.1935.v1`):** All tensor-type rules are strictly anchored (`^...$`) and automatically verified for zero overlaps and zero downgrades of protected tensors.

## Drop-In Compatibility Caveats

- **Exotic `ggml_type` Warning:** Types `TQ1_0`, `PTQ1_0`, `MXFP4_MOE`, and `IQ1_S` are flagged as compatibility-risky for **Ollama**, **LM Studio**, and **Unsloth Desktop** and are disabled across all four named profiles (`drop-in-safe`, `max-context`, `agentic-precision`, `edge-laptop`) unless explicitly opted in with `--allow-exotic`.
- **Multimodal Projectors (`mmproj`):** Vision/audio projector tensors are protected at `F16` minimum and emit an explicit protection warning when detected.
- **Qwen4 Architectural Notes:**
  - `20B` n-gram / per-layer embedding tables emit a `--ple` host-RAM residency note.
  - `2B` MTP (`--nextn`) tensors are flagged as an **open EPYC verification item** for KV-cache sharing compatibility.

## Execution Split: HX 370 Laptop vs. EPYC Multi-GPU Host

| Environment | Role | Allowed Work |
| --- | --- | --- |
| **Ryzen AI 9 HX 370 (CPU-only)** | Development & CI | Code authoring, `ruff`, `mypy`, `pytest`, HiGHS CPU MCKP solver, mocked `llama.cpp` CLI contracts, Ed25519 signing/verification, `bash -n` syntax validation |
| **EPYC Multi-GPU Host (R580 / CUDA 12.6)** | Phase 0 Hardware Verification | Real `llama-imatrix --dkl-probe`, `llama-quantize`, `llama-perplexity`, 3-seed KLD & 64K needle eval via `scripts/epyc_verify.sh` using `-sm layer`, `--cache-ram 0`, and alternate port `:18446` (leaving live `:18445` untouched) |

## Quickstart (Local CPU-Only Dev Setup)

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"

rgamp version --json
rgamp detect --no-nvidia-smi --json
rgamp-gguf wrap-v2 --help
```

For an offline plan, set the two digest variables from previously computed SHA-256 hashes and point `RGAMP_PRIVATE_PEM` to an existing Ed25519 private key. The example uses the Phase 0 target and a single split weight. The plan goes to stderr and the signed receipt goes to stdout.

```bash
rgamp-gguf wrap-v2 --dry-run --offline --cpu \
  --model base.gguf --imatrix probe.gguf --output packed.gguf \
  --model-sha256 "$MODEL_SHA256" --imatrix-sha256 "$IMATRIX_SHA256" \
  --target-bpw 5.1267 --tensor-split 1 --private-key "$RGAMP_PRIVATE_PEM" \
  > receipt-v2.json
```

Pass the original receipt bytes and a trusted Ed25519 public key to `rgamp.wrapper_v2.verify_receipt()`. Preserve the bytes exactly, including the absence of a trailing newline.

## Experimental MCKP Profiles

| Profile | Default Target BPW | Range | Exotic Types | Key Pinned Tensors | Primary Target |
| --- | --- | --- | --- | --- | --- |
| `drop-in-safe` | `4.85` | `4.25–6.50` | Blocked | routers `Q8_0`, norms/mmproj `F16`, embd/output `Q6_K`, shared `Q5_K_M` | Ollama / LM Studio / Unsloth safe |
| `max-context` | `3.85` | `2.80–4.75` | Blocked | routers `Q8_0`, norms/mmproj `F16`, sink attention `Q6_K`, 30% KV headroom | Long-context cold-expert packing |
| `agentic-precision` | `4.65` | `3.75–6.50` | Blocked | routers/shared/embd/output `Q8_0`, norms/mmproj `F16` | Tool-calling (`>=99.5%` JSON gate) |
| `edge-laptop` | `3.50` | `2.50–4.60` | Blocked | routers `Q8_0`, norms/mmproj `F16`, output `Q6_K` | 8 / 16 / 24 GB VRAM (`>=1024 MiB` reserve) |

## Research Citations

- `arXiv:2612.29854` (`arXiv:2612.29854v1`) — FEED hidden-state boundary normal synthesis (`njustwhj/FEED-MoE`)
- `arXiv:2506.13329v3` — EAQuant (expert-aware MoE quantization sensitivity)
- `arXiv:2607.20981v1` — Interface B/C coupled quantization/compression error bound (`Δ_CQ >= Δ_Q + Δ_C - Δ_Q·Δ_C`)
- `doi:10.20944/preprints202610.1935.v1` — Controlled per-tensor MCKP mixed-precision allocation
- `arXiv:2504.19874` — TurboQuant KV compression (external fork reference only; not in stock `llama.cpp v1.2.0`)
- `arXiv:2508.04257` — KVSink attention sink precision preservation
- `arXiv:2605.17887v2` — OASIS long-context sensitivity preservation
- `arXiv:2609.04748v3` — `--cache-ram 0` and `cache_prompt: false` determinism pin
- `arXiv:2605.15152` — Adversarial outlier injection against calibration/quantization
- `arXiv:2607.17427` — Abliteration off-target capability drift
- `arXiv:2612.40417v1` — Benchmark contamination and Goodharting in quantization evaluation

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
