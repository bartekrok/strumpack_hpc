#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

STRUMPACK_ROOT="${STRUMPACK_ROOT:-/opt/strumpack}"
JOBS="${JOBS:-$(nproc)}"

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRUMPACK_ROOT="${STRUMPACK_ROOT}"

cmake --build . -j "${JOBS}"

echo "Build OK: ${BUILD_DIR}/solver"