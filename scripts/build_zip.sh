#!/usr/bin/env bash
# Kemas HANYA source code inti untuk dikumpulkan ke e-learning.
# Slides, getdesign.md, outputs/, scripts/, PDF, dan artifact development TIDAK ikut.
# Dipakai ulang tiap revisi: ./scripts/build_zip.sh
set -euo pipefail

cd "$(dirname "$0")/.."

ZIP="UTS_DeepLearning_ArisKurniawan_2311510438.zip"

# File yang BOLEH dikumpulkan (source code inti + data asli yang dipakai program)
FILES=(
  "uts_deep_learning.ipynb"
  "requirements.txt"
  "README.md"
  "data/harga_beras.csv"
)

echo "==> Verifikasi file submission ada"
for f in "${FILES[@]}"; do
  if [ ! -f "$f" ]; then
    echo "ERROR: file wajib tidak ditemukan: $f" >&2
    exit 1
  fi
done

echo "==> Hapus zip lama (jika ada)"
rm -f "$ZIP"

echo "==> Membuat $ZIP"
zip -X "$ZIP" "${FILES[@]}"

echo
echo "==> Isi zip (harus PERSIS 3 file di atas):"
unzip -l "$ZIP"
echo
echo "==> Selesai: $ZIP siap diupload ke e-learning."
