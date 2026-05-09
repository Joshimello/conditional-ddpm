#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${DATA_DIR:-data}"
GENEVA_URL="${GENEVA_URL:-https://download.microsoft.com/download/6/d/0/6d074c80-78c0-4976-ab33-880bfa571f3c/GeNeVA-v1.zip}"
GENEVA_ZIP="${DATA_DIR}/GeNeVA-v1.zip"

mkdir -p "${DATA_DIR}"

if [[ ! -f "${GENEVA_ZIP}" ]]; then
  echo "Downloading GeNeVA/i-CLEVR dataset archive from Microsoft Download Center..."
  if command -v curl >/dev/null 2>&1; then
    curl -L --fail --continue-at - --output "${GENEVA_ZIP}" "${GENEVA_URL}"
  elif command -v wget >/dev/null 2>&1; then
    wget -c -O "${GENEVA_ZIP}" "${GENEVA_URL}"
  else
    echo "error: curl or wget is required to download the dataset." >&2
    exit 1
  fi
else
  echo "Using existing ${GENEVA_ZIP}"
fi

echo "Extracting GeNeVA archive..."
unzip -n "${GENEVA_ZIP}" -d "${DATA_DIR}"

ICLEVR_RAR="$(find "${DATA_DIR}" -maxdepth 3 -type f -name 'i-CLEVR.rar' -print -quit)"
if [[ -z "${ICLEVR_RAR}" ]]; then
  echo "error: i-CLEVR.rar was not found after extracting ${GENEVA_ZIP}." >&2
  exit 1
fi

if find "${DATA_DIR}" -type f -name 'CLEVR_train_*.png' -print -quit | grep -q .; then
  echo "i-CLEVR images already extracted under ${DATA_DIR}"
  exit 0
fi

echo "Extracting i-CLEVR images..."
if command -v unar >/dev/null 2>&1; then
  unar -f -o "${DATA_DIR}" "${ICLEVR_RAR}"
elif command -v 7z >/dev/null 2>&1; then
  7z x -y "-o${DATA_DIR}" "${ICLEVR_RAR}"
elif command -v 7zz >/dev/null 2>&1; then
  7zz x -y "-o${DATA_DIR}" "${ICLEVR_RAR}"
elif command -v unrar >/dev/null 2>&1; then
  unrar x -o+ "${ICLEVR_RAR}" "${DATA_DIR}/"
elif command -v rar >/dev/null 2>&1; then
  rar x -o+ "${ICLEVR_RAR}" "${DATA_DIR}/"
elif command -v bsdtar >/dev/null 2>&1; then
  bsdtar -xf "${ICLEVR_RAR}" -C "${DATA_DIR}"
else
  echo "error: unar, 7z, 7zz, unrar, rar, or bsdtar is required to extract ${ICLEVR_RAR}." >&2
  exit 1
fi

if ! find "${DATA_DIR}" -type f -name 'CLEVR_train_*.png' -print -quit | grep -q .; then
  echo "warning: extraction finished, but no CLEVR_train_*.png files were found under ${DATA_DIR}." >&2
  echo "The training loader expects the image filenames listed in metadata/train.json." >&2
fi
