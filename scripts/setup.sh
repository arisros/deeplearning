#!/usr/bin/env bash
# Setup environment untuk UTS Deep Learning.
# Membuat virtualenv Python 3.11 (lewat mise) + install semua dependency + register kernel Jupyter.
# Dipakai ulang kapan saja: ./scripts/setup.sh
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"
VENV="$ROOT/.venv"

echo "==> 1/5 Install Python 3.11 via mise"
mise install python@3.11

echo "==> 2/5 Buat virtualenv di .venv"
if [ ! -d "$VENV" ]; then
  mise exec python@3.11 -- python -m venv "$VENV"
fi

echo "==> 3/5 Upgrade pip"
"$VENV/bin/python" -m pip install -U pip

echo "==> 4/5 Install dependency (numpy, sklearn, matplotlib, tensorflow, jupyterlab, ...)"
"$VENV/bin/pip" install -r requirements.txt

echo "==> 5/5 Register Jupyter kernel 'uts-dl'"
"$VENV/bin/python" -m ipykernel install --user --name uts-dl --display-name "UTS Deep Learning (py3.11)"

echo "==> Smoke test import"
"$VENV/bin/python" - <<'PY'
import numpy, pandas, sklearn, matplotlib
print("numpy", numpy.__version__, "| sklearn", sklearn.__version__, "| matplotlib", matplotlib.__version__)
try:
    import tensorflow as tf
    print("tensorflow", tf.__version__, "OK")
except Exception as e:
    print("PERINGATAN: tensorflow gagal di-import:", e)
PY

echo "==> Selesai. Aktifkan dengan: source .venv/bin/activate"
