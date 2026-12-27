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
  g++
  adb
  ffmpeg
  libgl1
  libglib2.0-0
)

echo "[SETUP] Neo Autonomy Pi kurulumu baslatiliyor (arch=${ARCH}, imgsz=${IMGSZ})..."

MISSING_PKGS=()
if ! command -v dpkg >/dev/null 2>&1; then
  echo "[HATA] Debian paket yoneticisi dpkg bulunamadi." >&2
  exit 1
fi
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
    echo "[HATA] Eksik sistem paketleri icin sudo gerekli: ${MISSING_PKGS[*]}" >&2
    exit 1
  fi
else
  echo "[SETUP] Tum sistem paketleri zaten kurulu."
fi

# Direct video/control parameters require scrcpy >= 2.1 (scrcpy 3.1+ required for Android 15).
SCRCPY_VER_LINE="$(scrcpy --version 2>/dev/null | head -n 1 || true)"
SCRCPY_MAJOR_MINOR="$(echo "${SCRCPY_VER_LINE}" | sed -nE 's/^scrcpy ([0-9]+)\.([0-9]+).*/\1 \2/p')"
if [ -z "${SCRCPY_MAJOR_MINOR}" ]; then
  echo "[HATA] scrcpy 2.1+ (Android 15+ icin scrcpy 3.1+) gerekli; README_PI.md dosyasina bakin." >&2
  exit 1
fi
read -r SCRCPY_MAJOR SCRCPY_MINOR <<<"${SCRCPY_MAJOR_MINOR}"
if [ "${SCRCPY_MAJOR}" -lt 2 ] || { [ "${SCRCPY_MAJOR}" -eq 2 ] && [ "${SCRCPY_MINOR}" -lt 1 ]; }; then
  echo "[HATA] scrcpy ${SCRCPY_MAJOR}.${SCRCPY_MINOR} desteklenmiyor; scrcpy 2.1+ (Android 15+ icin 3.1+) gerekli." >&2
  exit 1
fi
if [ "${SCRCPY_MAJOR}" -lt 3 ] || { [ "${SCRCPY_MAJOR}" -eq 3 ] && [ "${SCRCPY_MINOR}" -lt 1 ]; }; then
  echo "[UYARI] scrcpy ${SCRCPY_MAJOR}.${SCRCPY_MINOR} algilandi; Android 15+ cihazlarda ekran yakalamak icin scrcpy 3.1+ kurun."
fi
if [ -d "${ROOT_DIR}/venv" ] && [ ! -x "${ROOT_DIR}/venv/bin/python" ]; then
  echo "[HATA] venv eksik veya bozuk; venv dizinini kaldirip kurulumu tekrar calistirin." >&2
  exit 1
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
if "${ROOT_DIR}/venv/bin/pip" show opencv-python >/dev/null 2>&1; then
  echo "[SETUP] GUI opencv-python algilandi; headless kurulum icin kaldiriliyor..."
  "${ROOT_DIR}/venv/bin/pip" uninstall -y opencv-python
  "${ROOT_DIR}/venv/bin/pip" install --no-cache-dir --force-reinstall --no-deps "opencv-python-headless>=4.9.0,<5"
fi

if ! "${ROOT_DIR}/venv/bin/python" -c 'from core.adb_bridge import ADBBridge; import sys; sys.exit(0 if ADBBridge._find_scrcpy_server_and_version() else 1)' ; then
  echo "[HATA] scrcpy-server bulunamadi; SCRCPY_SERVER_PATH ayarini kontrol edin." >&2
  exit 1
fi

echo "[SETUP] Opsiyonel evdev paketi deneniyor..."
if ! "${ROOT_DIR}/venv/bin/pip" install --no-cache-dir evdev >/dev/null 2>&1; then
  echo "[UYARI] evdev derlenemedi/kurulamadi; sistem kolsuz (graceful fallback) modda calisacak."
fi

mkdir -p "${ROOT_DIR}/models"

if [ ! -f "${ROOT_DIR}/models/yolov8n.pt" ] && [ ! -d "${ROOT_DIR}/models/yolov8n_ncnn_model" ]; then
  echo "[HATA] Model bulunamadi: models/yolov8n.pt veya hazir NCNN modeli gerekli." >&2
  exit 1
fi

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
