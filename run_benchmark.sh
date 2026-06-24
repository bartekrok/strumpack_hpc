#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOLVER="${SCRIPT_DIR}/build/solver"

MATRIX_A="${MATRIX_A:-${HOME}/Downloads/combline_Filter_6pole_coarse_L1_A.bin}"
MATRIX_B="${MATRIX_B:-${HOME}/Downloads/combline_Filter_6pole_coarse_L1_b.bin}"
TRIALS="${TRIALS:-5}"
WARMUP="${WARMUP:-1}"
OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

export OMP_NUM_THREADS

if [[ ! -x "${SOLVER}" ]]; then
  echo "Solver not found. Run ./build.sh first."
  exit 1
fi

if [[ ! -f "${MATRIX_A}" ]]; then
  echo "Matrix file not found: ${MATRIX_A}"
  exit 1
fi

OUT="${SCRIPT_DIR}/wynik_strumpack_$(date +%Y%m%d_%H%M%S).txt"

CMD=(
  "${SOLVER}"
  --matrix "${MATRIX_A}"
  --trials "${TRIALS}"
  --warmup "${WARMUP}"
)

if [[ -f "${MATRIX_B}" ]]; then
  CMD+=(--b-project "${MATRIX_B}")
fi

echo "Running: ${CMD[*]}"
echo "Output: ${OUT}"

"${CMD[@]}" | tee "${OUT}"