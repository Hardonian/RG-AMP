#!/usr/bin/env bash
# RG-AMP Phase 0 EPYC Multi-GPU Verification Runbook
# - Zero-sudo, Termux/non-root portable (${TMPDIR:-${HOME}/.cache/ai-standards/tmp})
# - Targets stock mainline llama.cpp v1.2.0 on NVIDIA R580 / CUDA 12.6
# - Enforces -sm layer only (no --rpc, no -sm tensor, no CUDA 13) and --cache-ram 0
# - Never touches ~/.cache/uv, ai-lab-watchdog.timer, kept models, live :18445, or Settler
# - DO NOT execute CUDA paths on CPU-only HX 370 laptop; run on the EPYC GPU host.

set -euo pipefail

# ---------------------------------------------------------------------------
# 1. Hard-skip boundary & non-root portable temp workspace
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

case "${REPO_ROOT}:${PWD}:${BASE_MODEL_BF16:-}" in
  *Settler*|*Settler.git*)
    echo "ABORT: Hard-skip guardrail triggered (path references Settler)." >&2
    exit 1
    ;;
esac

if [[ "$(id -u 2>/dev/null || echo 1000)" -eq 0 ]]; then
  echo "ABORT: Run scripts/epyc_verify.sh as a non-root user (zero-sudo policy)." >&2
  exit 1
fi

TMP_ROOT="${TMPDIR:-${HOME}/.cache/ai-standards/tmp}"
mkdir -p "${TMP_ROOT}"
WORK_DIR="$(mktemp -d "${TMP_ROOT}/rgamp-epyc-verify-XXXXXX")"
cleanup() {
  rm -rf "${WORK_DIR}"
}
trap cleanup EXIT

STORAGE_DIR="${RGAMP_STORAGE_DIR:-/mnt/ai-storage}"
LIVE_PORT=18445
SMOKE_PORT="${RGAMP_SMOKE_PORT:-18446}"
RGAMP_PROFILE="${RGAMP_PROFILE:-agentic-precision}"
RGAMP_TARGET_BPW="${RGAMP_TARGET_BPW:-4.65}"
RGAMP_EXTRA_LLAMA_FLAGS="${RGAMP_EXTRA_LLAMA_FLAGS:-}"

if [[ "${SMOKE_PORT}" == "${LIVE_PORT}" ]]; then
  echo "ABORT: Smoke check must use alternate port :18446, never live :${LIVE_PORT}." >&2
  exit 1
fi

# Reject forbidden split modes / RPC flags
case " ${RGAMP_EXTRA_LLAMA_FLAGS} " in
  *"--rpc"*|*"-sm tensor"*|*"--split-mode tensor"*|*"--split-mode=tensor"*)
    echo "ABORT: Forbidden llama.cpp flag detected (--rpc or -sm tensor). Use -sm layer only." >&2
    exit 1
    ;;
esac

# ---------------------------------------------------------------------------
# 2. Pre-flight: <80% disk usage discipline
# ---------------------------------------------------------------------------
CHECK_PATH="${STORAGE_DIR}"
if [[ ! -d "${CHECK_PATH}" ]]; then
  echo "INFO: ${STORAGE_DIR} not present; falling back to ${REPO_ROOT} for disk check."
  CHECK_PATH="${REPO_ROOT}"
fi

DISK_USED_PCT="$(df -P "${CHECK_PATH}" | awk 'NR==2 {gsub(/%/, "", $5); print $5}')"
if [[ -z "${DISK_USED_PCT}" || "${DISK_USED_PCT}" -ge 80 ]]; then
  echo "ABORT: Storage '${CHECK_PATH}' usage is ${DISK_USED_PCT:-unknown}% (>= 80% hard ceiling)." >&2
  exit 1
fi
echo "OK: Storage '${CHECK_PATH}' usage=${DISK_USED_PCT}% (<80%)."

# Confirm ai-lab-watchdog.timer is read-only / never modified by this script
if command -v systemctl >/dev/null 2>&1; then
  WATCHDOG_STATE="$(systemctl --user is-active ai-lab-watchdog.timer 2>/dev/null || echo 'not-present')"
  echo "INFO: ai-lab-watchdog.timer observed (read-only, untouched): ${WATCHDOG_STATE}"
fi

# ---------------------------------------------------------------------------
# 3. Pre-flight: NVIDIA R580 / CUDA 12.6 & V100 GPU0 >=2048 MiB free VRAM
# ---------------------------------------------------------------------------
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ABORT: nvidia-smi not found. This script must be run on the EPYC CUDA host." >&2
  exit 1
fi

DRIVER_VER="$(nvidia-smi --id=0 --query-gpu=driver_version --format=csv,noheader | tr -d '[:space:]')"
NVCC_BIN="${NVCC_BIN:-}"
if [[ -z "${NVCC_BIN}" ]]; then
  if [[ -x "/usr/local/cuda-12.6/bin/nvcc" ]]; then
    NVCC_BIN="/usr/local/cuda-12.6/bin/nvcc"
  elif [[ -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/nvcc" ]]; then
    NVCC_BIN="${CUDA_HOME}/bin/nvcc"
  elif command -v nvcc >/dev/null 2>&1; then
    NVCC_BIN="$(command -v nvcc)"
  fi
fi
# The driver's CUDA compatibility level does not identify the installed toolkit.
if [[ -z "${NVCC_BIN}" || ! -x "${NVCC_BIN}" ]]; then
  echo "ABORT: Set NVCC_BIN to the CUDA 12.6 nvcc executable." >&2
  exit 1
fi
nvcc_release='(^|[[:space:]])release[[:space:]]+([0-9]+\.[0-9]+)(,|[[:space:]]|$)'
if ! nvcc_version="$(LC_ALL=C "${NVCC_BIN}" --version)" || [[ ! ${nvcc_version} =~ ${nvcc_release} ]]; then
  echo "ABORT: Cannot determine the CUDA toolkit release from nvcc --version." >&2
  exit 1
fi
CUDA_VER="${BASH_REMATCH[2]}"

case "${DRIVER_VER}" in
  580.*)
    echo "OK: NVIDIA R580 driver detected (${DRIVER_VER})."
    ;;
  *)
    echo "ABORT: Expected NVIDIA R580 (580.x) driver on EPYC; found '${DRIVER_VER}'." >&2
    exit 1
    ;;
esac

case "${CUDA_VER}" in
  12.6)
    echo "OK: CUDA 12.6 toolkit detected via nvcc."
    ;;
  13.*)
    echo "ABORT: CUDA 13 (${CUDA_VER}) is blocked on Pascal/Volta (SM61/SM70); pin CUDA 12.6." >&2
    exit 1
    ;;
  *)
    echo "ABORT: Expected CUDA 12.6 toolkit; nvcc reported '${CUDA_VER}'." >&2
    exit 1
    ;;
esac

GPU0_NAME="$(nvidia-smi --id=0 --query-gpu=name --format=csv,noheader | head -n 1)"
GPU0_FREE_MIB="$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
if [[ -z "${GPU0_FREE_MIB}" || "${GPU0_FREE_MIB}" -lt 2048 ]]; then
  echo "ABORT: GPU0 (${GPU0_NAME}) free VRAM ${GPU0_FREE_MIB:-0} MiB < 2048 MiB V100 safety floor." >&2
  exit 1
fi
echo "OK: GPU0 (${GPU0_NAME}) free VRAM=${GPU0_FREE_MIB} MiB (>=2048 MiB)."

# ---------------------------------------------------------------------------
# 4. Resolve local RG-AMP CLI (never touches ~/.cache/uv)
# ---------------------------------------------------------------------------
RGAMP_BIN="${RGAMP_BIN:-}"
if [[ -z "${RGAMP_BIN}" ]]; then
  if [[ -x "${REPO_ROOT}/.venv/bin/rgamp" ]]; then
    RGAMP_BIN="${REPO_ROOT}/.venv/bin/rgamp"
  elif command -v rgamp >/dev/null 2>&1; then
    RGAMP_BIN="$(command -v rgamp)"
  else
    echo "ABORT: rgamp CLI not found. Install in ${REPO_ROOT}/.venv first." >&2
    exit 1
  fi
fi

# ---------------------------------------------------------------------------
# 5. Hardware detection (BDF/UUID automatically scrubbed)
# ---------------------------------------------------------------------------
HW_JSON="${WORK_DIR}/hardware.json"
"${RGAMP_BIN}" detect --storage-path "${CHECK_PATH}" --json > "${HW_JSON}"
echo "OK: Wrote BDF-scrubbed hardware profile to ${HW_JSON}."

# ---------------------------------------------------------------------------
# 6. Optional real Phase 0 pack (requires BASE_MODEL_BF16) vs dry-run contract
# ---------------------------------------------------------------------------
KEYS_DIR="${WORK_DIR}/keys"
mkdir -p "${KEYS_DIR}"
"${RGAMP_BIN}" receipt keygen \
  --private-out "${KEYS_DIR}/epyc_ephemeral.priv.pem" \
  --public-out "${KEYS_DIR}/epyc_ephemeral.pub.pem" \
  --json > "${WORK_DIR}/keygen.json"

if [[ -n "${BASE_MODEL_BF16:-}" ]]; then
  if [[ ! -f "${BASE_MODEL_BF16}" ]]; then
    echo "ABORT: BASE_MODEL_BF16='${BASE_MODEL_BF16}' does not exist." >&2
    exit 1
  fi
  if [[ -z "${CALIBRATION_CORPUS:-}" || ! -f "${CALIBRATION_CORPUS}" ]]; then
    echo "ABORT: Set CALIBRATION_CORPUS to a clean calibration text file when BASE_MODEL_BF16 is set." >&2
    exit 1
  fi

  INSPECT_JSON="${WORK_DIR}/inspect.json"
  "${RGAMP_BIN}" inspect "${BASE_MODEL_BF16}" --json > "${INSPECT_JSON}"

  IMATRIX_OUT="${WORK_DIR}/phase0_imatrix.gguf"
  CAL_ARGS=(
    calibrate
    --model "${BASE_MODEL_BF16}"
    --corpus "${CALIBRATION_CORPUS}"
    --output "${IMATRIX_OUT}"
    --cache-ram 0
    --split-mode layer
    --json
  )
  if [[ -n "${EVAL_PROMPTS_FILE:-}" && -f "${EVAL_PROMPTS_FILE}" ]]; then
    CAL_ARGS+=(--eval-prompts "${EVAL_PROMPTS_FILE}")
  fi
  if [[ "${RGAMP_EXECUTE_REAL:-0}" != "1" ]]; then
    CAL_ARGS+=(--dry-run)
  fi
  "${RGAMP_BIN}" "${CAL_ARGS[@]}" > "${WORK_DIR}/calibrate.json"

  SENS_INPUT="${RGAMP_SENSITIVITY_FILE:-${IMATRIX_OUT}}"
  TENSOR_TYPES_OUT="${WORK_DIR}/rgamp_tensor_types.txt"
  SOLVE_JSON="${WORK_DIR}/solve.json"
  if [[ -f "${SENS_INPUT}" ]]; then
    "${RGAMP_BIN}" solve \
      --model "${BASE_MODEL_BF16}" \
      --sensitivity "${SENS_INPUT}" \
      --profile "${RGAMP_PROFILE}" \
      --target-bpw "${RGAMP_TARGET_BPW}" \
      --hardware "${HW_JSON}" \
      --out-tensor-types "${TENSOR_TYPES_OUT}" \
      --out-report "${SOLVE_JSON}" \
      --json > "${WORK_DIR}/solve_stdout.json"
  else
    touch "${TENSOR_TYPES_OUT}"
  fi

  PACK_OUT="${WORK_DIR}/rgamp_phase0_out.gguf"
  PACK_STATE="${WORK_DIR}/rgamp_phase0.quantize.state"
  PACK_ARGS=(
    pack
    --model "${BASE_MODEL_BF16}"
    --imatrix "${IMATRIX_OUT}"
    --tensor-types "${TENSOR_TYPES_OUT}"
    --output "${PACK_OUT}"
    --target-bpw "${RGAMP_TARGET_BPW}"
    --state-file "${PACK_STATE}"
    --json
  )
  if [[ "${RGAMP_EXECUTE_REAL:-0}" != "1" ]]; then
    PACK_ARGS+=(--dry-run)
  fi
  "${RGAMP_BIN}" "${PACK_ARGS[@]}" > "${WORK_DIR}/pack.json"
  echo "OK: Completed Phase 0 pack step (RGAMP_EXECUTE_REAL=${RGAMP_EXECUTE_REAL:-0})."
else
  echo "INFO: BASE_MODEL_BF16 not set; running offline dry-run contract verification only."
fi

# ---------------------------------------------------------------------------
# 7. Alternate-port (:18446) golden smoke check (live :18445 untouched)
# ---------------------------------------------------------------------------
if [[ "${RGAMP_RUN_SMOKE_SERVER:-0}" == "1" && -n "${RGAMP_SMOKE_MODEL:-}" ]]; then
  if ! command -v llama-server >/dev/null 2>&1; then
    echo "ABORT: llama-server not found for :${SMOKE_PORT} smoke check." >&2
    exit 1
  fi
  TENSOR_SPLIT_ARGS=()
  if [[ -n "${RGAMP_TENSOR_SPLIT:-}" ]]; then
    TENSOR_SPLIT_ARGS=(-ts "${RGAMP_TENSOR_SPLIT}")
  fi
  llama-server \
    -m "${RGAMP_SMOKE_MODEL}" \
    --host 127.0.0.1 \
    --port "${SMOKE_PORT}" \
    -sm layer \
    "${TENSOR_SPLIT_ARGS[@]}" \
    --cache-ram 0 \
    > "${WORK_DIR}/llama_server_18446.log" 2>&1 &
  SMOKE_PID=$!
  stop_smoke() {
    kill "${SMOKE_PID}" 2>/dev/null || true
    wait "${SMOKE_PID}" 2>/dev/null || true
    cleanup
  }
  trap stop_smoke EXIT

  for _ in $(seq 1 30); do
    if curl -sf "http://127.0.0.1:${SMOKE_PORT}/health" >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done

  curl -sf "http://127.0.0.1:${SMOKE_PORT}/completion" \
    -H "Content-Type: application/json" \
    -d '{"prompt":"Return valid JSON: {\"ok\":true}","n_predict":32,"temperature":0.0,"seed":42,"cache_prompt":false}' \
    > "${WORK_DIR}/smoke_completion.json"
  echo "OK: Golden smoke check succeeded on alternate port :${SMOKE_PORT} (cache_prompt=false)."
else
  echo "INFO: Skipping live :${SMOKE_PORT} llama-server smoke (set RGAMP_RUN_SMOKE_SERVER=1 and RGAMP_SMOKE_MODEL)."
fi

# ---------------------------------------------------------------------------
# 8. Optional receipt signing & Phase 0 Go/No-Go gate check
# ---------------------------------------------------------------------------
if [[ -n "${RGAMP_UNSIGNED_MANIFEST:-}" && -f "${RGAMP_UNSIGNED_MANIFEST}" ]]; then
  SIGNED_MANIFEST="${RGAMP_SIGNED_MANIFEST_OUT:-${WORK_DIR}/phase0.rgamp.json}"
  "${RGAMP_BIN}" receipt sign \
    --manifest "${RGAMP_UNSIGNED_MANIFEST}" \
    --private-key "${KEYS_DIR}/epyc_ephemeral.priv.pem" \
    --output "${SIGNED_MANIFEST}" \
    --json > "${WORK_DIR}/sign.json"
  "${RGAMP_BIN}" receipt verify \
    --manifest "${SIGNED_MANIFEST}" \
    --public-key "${KEYS_DIR}/epyc_ephemeral.pub.pem" \
    --json > "${WORK_DIR}/verify.json"
  echo "OK: Signed and verified ${SIGNED_MANIFEST}."
fi

if [[ -n "${RGAMP_EVAL_INPUT:-}" && -f "${RGAMP_EVAL_INPUT}" ]]; then
  "${RGAMP_BIN}" gate --input "${RGAMP_EVAL_INPUT}" --profile "${RGAMP_PROFILE}" --json \
    > "${WORK_DIR}/gate.json"
  echo "OK: Phase 0 Go/No-Go gate PASSED (exit 0)."
else
  echo "INFO: Set RGAMP_EVAL_INPUT=<3_baseline_eval.json> to run rgamp gate."
fi

echo "EPYC verification runbook finished cleanly (work dir cleaned on exit)."
