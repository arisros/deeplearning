#!/usr/bin/env bash
# Buka deck presentasi reveal.js di browser untuk demo Sabtu.
# Butuh koneksi internet (reveal.js & font via CDN). Pakai: ./scripts/serve_slides.sh
set -euo pipefail

cd "$(dirname "$0")/.."

if command -v python3 >/dev/null 2>&1; then
  echo "==> Menyajikan slides di http://localhost:8000/slides/"
  echo "==> Tekan Ctrl+C untuk berhenti."
  ( sleep 1 && open "http://localhost:8000/slides/" ) >/dev/null 2>&1 &
  python3 -m http.server 8000
else
  open "slides/index.html"
fi
