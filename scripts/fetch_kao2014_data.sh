#!/usr/bin/env bash
set -euo pipefail

# Fetch Kao et al. (2014, PNAS) real Stanford human behavioral datasets
# archived in Tsvilodub et al. (2025) polina-tsvilodub/number_interpretation.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="${ROOT_DIR}/external/number_interpretation"

if [ -d "${TARGET_DIR}" ]; then
  echo "Already present: ${TARGET_DIR}"
  exit 0
fi

mkdir -p "${ROOT_DIR}/external"
git clone --depth 1 https://github.com/polina-tsvilodub/number_interpretation.git "${TARGET_DIR}"
echo "Downloaded Kao (2014) human datasets to ${TARGET_DIR}/human_data/"
