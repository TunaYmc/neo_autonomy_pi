#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

ARCH="$(uname -m)"
IMGSZ="${NEO_INFERENCE_IMGSZ:-320}"
REQ_PKGS=(
  python3-venv
  python3-dev
  libevdev-dev
  gcc
  adb
  scrcpy
  ffmpeg
  libgl1
  libglib2.0-0
)

echo "[SETUP] Neo Autonomy Pi kurulumu baslatiliyor (arch=${ARCH}, imgsz=${IMGSZ})..."

MISSING_PKGS=()
if command -v dpkg >/dev/null 2>&1; then
  for pkg in "${REQ_PKGS[@]}"; do
    if ! dpkg -s "$pkg" >/dev/null 2>&1; then
      MISSING_PKGS+=("$pkg")
    fi
  done
fi

if [ "${#MISSING_PKGS[@]}" -gt 0 ]; then
  echo "[SETUP] Eksik sistem paketleri: ${MISSING_PKGS[*]}"
  if [ "${EUID:-$(id -u)}" -eq 0 ]; then
    apt-get update && apt-get install -y --no-install-recommends "${MISSING_PKGS[@]}"
  elif command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
    sudo apt-get update && sudo apt-get install -y --no-install-recommends "${MISSING_PKGS[@]}"
  elif command -v sudo >/dev/null 2>&1 && [ -t 0 ]; then
    sudo apt-get update && sudo apt-get install -y --no-install-recommends "${MISSING_PKGS[@]}"
  else
    echo "[UYARI] Sudo yetkisi olmadan sistem paketleri kurulamadi: ${MISSING_PKGS[*]}"
    echo "[UYARI] Gerekirse manuel kurun: sudo apt-get update && sudo apt-get install -y ${MISSING_PKGS[*]}"
  fi
else
  echo "[SETUP] Tum sistem paketleri zaten kurulu."
fi

if [ ! -d "${ROOT_DIR}/venv" ]; then
  echo "[SETUP] Python sanal ortami (venv) olusturuluyor..."
  python3 -m venv "${ROOT_DIR}/venv"
fi

echo "[SETUP] pip guncelleniyor ve requirements-pi.txt kuruluyor..."
"${ROOT_DIR}/venv/bin/python" -m pip install --no-cache-dir --upgrade pip
if [ "${ARCH}" = "x86_64" ]; then
  echo "[SETUP] x86_64 Debian ortaminda CUDA yerine hafif CPU-only PyTorch kuruluyor..."
  "${ROOT_DIR}/venv/bin/pip" install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision
fi
"${ROOT_DIR}/venv/bin/pip" install --no-cache-dir -r "${ROOT_DIR}/requirements-pi.txt"

echo "[SETUP] Opsiyonel evdev paketi deneniyor..."
if ! "${ROOT_DIR}/venv/bin/pip" install --no-cache-dir evdev >/dev/null 2>&1; then
  echo "[UYARI] evdev derlenemedi/kurulamadi; sistem kolsuz (graceful fallback) modda calisacak."
fi

mkdir -p "${ROOT_DIR}/models"

echo "[SETUP] YOLOv8n NCNN modeli (imgsz=${IMGSZ}) hazirlaniyor ve dogrulaniyor..."
"${ROOT_DIR}/venv/bin/python" - <<PY
from pathlib import Path
from engine.detector import configure_cpu_threads, ensure_ncnn_model, is_valid_ncnn_dir

configure_cpu_threads(4)
resolved = ensure_ncnn_model(
    "models/yolov8n.pt",
    use_ncnn=True,
    imgsz=int("${IMGSZ}"),
    models_dir="models",
    auto_export=True,
)
p = Path(resolved)
if not is_valid_ncnn_dir(p):
    raise SystemExit(f"[HATA] NCNN model dogrulanamadi: {resolved}")
print(f"[SETUP] NCNN modeli hazir ve dogrulandi: {resolved}")
PY

echo ""
echo "[TAMAM] Neo Autonomy Pi kurulumu tamamlandi!"
echo "  Baslatmak icin:"
echo "    ${ROOT_DIR}/venv/bin/python ${ROOT_DIR}/web_main.py --headless --service --host 0.0.0.0 --port 8000"
echo "  systemd servisi olarak kurmak icin README_PI.md dosyasina bakin."
