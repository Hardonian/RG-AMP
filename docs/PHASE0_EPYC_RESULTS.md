# Phase 0 EPYC Falsification Results (Dec 29, 2026) — `NO_GO` (`rc=2`)

## Summary & Verdict

The first real end-to-end Phase 0 3-baseline falsification run on the EPYC host returned **`NO_GO` (exit code `2`)** from `rgamp gate`. At strictly matched byte size (~2.78 GB / ~5.12 BPW), stock `llama.cpp b13805` `--target-bpw --target-scoring measured` decisively outperformed both uniform `Q4_K_M + imatrix` and RG-AMP's `agentic-precision` MCKP profile.

## Test Configuration

- **Base Checkpoint:** `unsloth/Qwen3.5-4B-MTP-GGUF` (`Qwen3.5-4B-BF16.gguf`, 4.33B params, 441 tensors, 33 layers including MTP `blk.32.nextn.*`, Apache-2.0, zero re-quantization)
- **Runtime:** Stock `llama.cpp b13805` (`7bbd21307`), built with NVIDIA R580 (`580.196.11`) + CUDA 12.6 (`SM 61;70;86`, `GGML_RPC=OFF`)
- **Execution Mode:** CPU (`-ngl 0`, 32 threads on EPYC 7452) with `-sm layer`, leaving live `:18445` untouched (`HTTP 200 OK`) and GPU0 V100 headroom untouched (`1723 MiB` free)
- **Determinism Pin (`arXiv:2609.04748v3`):** `--cache-ram 0` on `:18446` `llama-server` and `cache_prompt: false` on every request
- **Calibration & Disjoint Eval:** 160 KB clean domain calibration corpus (24 chunks + 249-tensor `--dkl-probe`) vs. 40 KB disjoint held-out OOD corpus (BF16 PPL = `4.8434 ± 0.3704`); verified **0** SHA-256 prompt overlaps (`0/7` golden prompts, `0/141` OOD chunks)

## Real 3-Baseline Comparison Table

| Metric | Baseline 1 (`Q4_K_M + imatrix`) | Baseline 2 (Stock `b13805 --target-bpw 5.1267 --target-scoring measured`) | Candidate (`RG-AMP`, `agentic-precision`) |
| --- | --- | --- | --- |
| **Exact File Size** | `2,783,455,648` B | `2,783,455,648` B | `2,780,949,408` B (`-0.090%` vs B2) |
| **Achieved BPW** | `5.1267` | `5.1267` | `5.1220` |
| **HiGHS Solve Time** | `N/A` | `N/A` | `0.0655 s` (`optimal`, gap `1.1e-7`) |
| **Mean PPL(Q)** (BF16 = `4.8434`) | `4.8904` (`+0.0470`) | **`4.8681` (`+0.0247`)** | `5.0707` (`+0.2273`) |
| **3-Seed OOD KLD (mean ± seed std)** | `0.022584 ± 0.000000` (SE `±0.001473`) | **`0.013908 ± 0.000000`** (SE `±0.000584`, **−38.4%** vs B1) | `0.062553 ± 0.000000` (SE `±0.002797`, **4.5× worse** than B2) |
| **99.9% Tail KLD** | `0.575065` | **`0.138052`** (**−76.0%** vs B1) | `0.739664` |
| **Same Top-1 Token (`%`)** | `93.627%` | **`94.804%`** | `90.980%` |
| **Tool + JSON Validity (3 seeds)** | `100.0%` (5/5 × 3) | `100.0%` (5/5 × 3) | `100.0%` (5/5 × 3) |
| **`8K` / `32K` / `64K` Needle Recall** | `1.00` / `1.00` / `NOT_RUN` | `1.00` / `1.00` / `NOT_RUN` | `1.00` / `1.00` / `NOT_RUN` |
| **Decode `tok/s` (`:18446` CPU)** | `25.60` | **`27.77`** | `23.47` (`−15.5%` vs B2) |
| **MoE `Δ_Q` / `Δ_CQ` / `ρ`** | `NOT_RUN` (dense 4B) | `NOT_RUN` (dense 4B) | `NOT_RUN` (dense 4B) |

## Root Cause of `NO_GO` & Bugs Surfaced on Real `b13805`

1. **Blind Pinning vs. Measured Per-Tensor Scoring:** `agentic-precision` hard-pinned `token_embd` (~15% of 4B params) and attention/SSM projections to `Q8_0`/`Q6_K`, forcing the solver to compress all 99 dense FFN tensors down to `iq3_s`. Stock `b13805 --target-scoring measured` allocated bits directly from measured degrade-one dKL without blind pinning, achieving **−38.4% KLD** and **−76.0% tail KLD** over `Q4_K_M` while decoding faster (`27.77` vs. `23.47` tok/s).
2. **Real Upstream Integration Fixes Landed in `fix/phase0-b13805-findings`:**
   - Python 3.14 `argparse` unescaped `%` in `--storage-path` help (`<80%%`).
   - `llama.cpp b13805` `--dkl-probe` GGUF schema stores probes in `imatrix.probe.*` KV arrays and appends `.stats` tensors (which can hold `NaN`).
   - `llama.cpp b13805` `--tensor-type-file` parser (`while (file >> arg)`) rejects `#` comment lines, rejects file-level recipe names (`Q5_K_M`, `IQ3_XS` — requires lowercase `ggml_type_name()` values such as `q5_K`, `iq3_s`), and expects native 1D `F32` tensors to stay unquantized.
   - NVIDIA R580 `nvidia-smi` prints driver-max API `CUDA Version: 13.0` even when `nvcc` is strictly pinned to CUDA 12.6; `scripts/epyc_verify.sh` now validates `nvcc --version` first.
   - Verified `llama-imatrix --nextn` collects stats for `blk.32.nextn.*` cleanly while `--dkl-probe` skips `NextN` tensors.

## Signed Receipt & Pivot Recommendation

- **Provenance Receipt:** Signed off-repo with Ed25519 key (`key_id: 322e6ad70eac3bed`), verified `valid: true` (`synthetic: false`), and confirmed tamper rejection on a modified copy.
- **Decision / Pivot:** Honor the Phase 0 `NO_GO` kill gate for blind-pinned dense MCKP overrides. Pivot `rgamp-gguf` to wrap **stock `llama.cpp` `--target-bpw --target-scoring measured` + Ed25519 signed provenance receipts + hardware-aware `-sm layer -ts` placement**, and revisit custom MCKP overrides only if a real MoE run (e.g., `Qwen3.6-35B-A3B-BF16` with freed GPU headroom) demonstrates measurable router-flip (`Δ_Q`) and KLD improvements over stock measured scoring.
