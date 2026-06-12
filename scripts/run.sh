#!/usr/bin/env bash
# Eksekusi seluruh sel master notebook & regenerasi output + plot ke outputs/.
# Gagal (exit != 0) bila ada sel yang error. Dipakai ulang tiap revisi: ./scripts/run.sh
set -euo pipefail

cd "$(dirname "$0")/.."
VENV="./.venv"
NB="uts_deep_learning.ipynb"

mkdir -p outputs

echo "==> Menjalankan $NB (semua sel)"
"$VENV/bin/jupyter" nbconvert \
  --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=600 \
  --ExecutePreprocessor.kernel_name=python3 \
  "$NB"

echo "==> Sukses: semua sel berjalan tanpa error."
echo "==> Plot tersimpan di: outputs/"
ls -1 outputs/ 2>/dev/null || true
