#!/bin/sh
# Project-local Python. HOME, TMPDIR and every cache stay inside task10/cache.  Usage: sh task10/run.sh -m task10.stage1.images
R=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$R" || exit 1
C="$R/task10/cache"; mkdir -p "$C/home" "$C/mpl" "$C/tmp" "$C/xdg" "$C/texmf"
exec env -i PATH=/usr/bin:/bin HOME="$C/home" TMPDIR="$C/tmp" MPLCONFIGDIR="$C/mpl" TORCH_HOME="$C/home" HF_HOME="$C/home" HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$C/xdg" TEXMFVAR="$C/texmf" LANG=en_US.UTF-8 \
  PYTHONPATH="$R:$R/.venv/lib/python3.12/site-packages" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SSL_CERT_FILE="$R/.venv/lib/python3.12/site-packages/certifi/cacert.pem" \
  "$R/.cache/python/cpython-3.12.14-macos-aarch64-none/bin/python3.12" "$@"
