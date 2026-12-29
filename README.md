# Neo Autonomy Pi (`neo_autonomy_pi`)

![Platform](https://img.shields.io/badge/Platform-Raspberry%20Pi%204B%20ARM64-C51A4A?logo=raspberrypi&logoColor=white)
![OS](https://img.shields.io/badge/OS-Raspberry%20Pi%20OS%20Lite%2064--bit-333333)
![Inference](https://img.shields.io/badge/Vision-YOLOv8n%20NCNN-0A84FF)
![scrcpy](https://img.shields.io/badge/scrcpy-3.1%2B-30D158)
![Tests](https://img.shields.io/badge/Tests-181%20Passing-30D158)

Headless autonomous tracking web server for **DJI Neo** on **Raspberry Pi 4 Model B (4 GB RAM / Raspberry Pi OS Lite 64-bit `aarch64`)**.  
It connects to an **Android phone** running **DJI Fly** over USB, runs **YOLOv8n NCNN** tracking on CPU, injects virtual joystick touch commands via `scrcpy` / ADB, and exposes a mobile-friendly web dashboard on your local network (`http://<pi-ip>:8000`).

> **Scope note:** This repository is built exclusively for headless Raspberry Pi 4B. Desktop GUI (`PySide6`/`pygame` display), **RTH**, and **`yolov8n-pose`** are intentionally excluded.

---

## Quick Start (3 Steps)

**What you need:**
- Raspberry Pi 4B (4 GB) running **Raspberry Pi OS Lite 64-bit** (`aarch64`) with internet access for setup.
- Android phone with **DJI Fly** installed and **Developer Options → USB Debugging** enabled.
- *(Optional)* DualSense controller connected via USB or Bluetooth (`evdev`).

### 1. Clone the Repo & Install `scrcpy 3.1+`
> Android 15 removed `SurfaceControl.createDisplay`, so **`scrcpy 3.1+`** is recommended (it also works on Android 11–14). Older distro packages like `1.25` are rejected by `setup_pi.sh`.

```bash
sudo apt update && sudo apt install -y git wget adb meson ninja-build pkg-config libsdl2-dev \
  libavcodec-dev libavdevice-dev libavformat-dev libavutil-dev libswresample-dev libusb-1.0-0-dev

git clone --branch staging https://github.com/TunaYmc/neo_autonomy_pi.git ~/neo_autonomy_pi

git clone --branch v3.1 --depth 1 https://github.com/Genymobile/scrcpy.git /tmp/scrcpy-3.1
cd /tmp/scrcpy-3.1 && ./install_release.sh
scrcpy --version
```

### 2. Add the Model & Run `./setup_pi.sh`
Copy your `yolov8n.pt` file (or a pre-exported `yolov8n_ncnn_model/` folder) into `~/neo_autonomy_pi/models/` — model weights are not stored in Git. Then run the single setup script:

```bash
cd ~/neo_autonomy_pi
chmod +x setup_pi.sh
./setup_pi.sh
```

`setup_pi.sh` installs required apt packages (`python3-venv`, `python3-dev`, `libevdev-dev`, `gcc`, `g++`, `adb`, `ffmpeg`, `libgl1`, `libglib2.0-0`), checks `scrcpy >= 2.1` (warns if `< 3.1`), creates `venv`, installs [requirements-pi.txt](requirements-pi.txt) (keeping `opencv-python-headless` without GUI `opencv-python`), tries optional `evdev`, and exports/validates `models/yolov8n_ncnn_model` (`imgsz=320`).

### 3. Check & Start
Plug in your Android phone, tap **Allow** for USB debugging, and open **DJI Fly**:

```bash
cd ~/neo_autonomy_pi
./venv/bin/python scripts/pi_preflight.py
./venv/bin/python web_main.py --headless --service --host 0.0.0.0 --port 8000
```

For security, the token-protected URL is written to `.neo_access_url` (`0600`) instead of being printed to systemd logs. Read it from a separate shell and open it on your phone or laptop browser:

```bash
cat ~/neo_autonomy_pi/.neo_access_url
```

> **Tip:** To use a fixed token, pass `NEO_WEB_TOKEN="your-strong-token"` (or `--token`).

---

## Run as a Background Service (`systemd`)

[deploy/neo-autonomy-pi.service](deploy/neo-autonomy-pi.service) defaults to user `pi` and `/home/pi/neo_autonomy_pi`. If yours differ, edit `User`, `WorkingDirectory`, and `ExecStart`.

```bash
sudo cp deploy/neo-autonomy-pi.service /etc/systemd/system/neo-autonomy-pi.service
sudo nano /etc/systemd/system/neo-autonomy-pi.service   # only if user/path != pi
sudo systemctl daemon-reload
sudo systemctl enable --now neo-autonomy-pi.service
sudo journalctl -u neo-autonomy-pi.service -f
```

The service configures `SupplementaryGroups=input plugdev`, optional overrides via `/etc/neo-autonomy-pi.env`, `StartLimitIntervalSec=60` / `StartLimitBurst=5`, `KillMode=mixed`, and `TimeoutStopSec=10`. In `--service` mode, closing your browser tab immediately stops tracking and sends a joystick release (`HOVER`), while keeping the server ready to reconnect.

---

## How It Works

```mermaid
flowchart LR
  Phone["Android Phone (DJI Fly)"] -->|"H.264 (scrcpy 3.1+)"| Stream["DirectStreamSource (PyAV)"]
  Stream -->|"Latest frame only"| Infer["InferenceWorker (YOLOv8n NCNN + ByteTrack)"]
  Infer --> Engine["FlightEngine (60 Hz)"]
  Pad["DualSense (optional evdev)"] --> Engine
  Web["Phone / PC Browser (LAN :8000)"] <-->|"WS + MJPEG (Token / CSRF)"| Server["FastAPI Server"]
  Server <--> Engine
  Engine -->|"PD + Expo + Slew/Jerk"| ADB["ADBBridge (scrcpy / sendevent)"]
  ADB -->|"Virtual Sticks"| Phone
  Engine --> Logs["BlackBox (logs/) & AI-Log (diagnostics.jsonl)"]
```

---

## Key Features & Safety

- **Flight Modes:** `FOLLOW`, `CIRCLE` (orbit), `MANUAL`, and emergency `HOVER`.
- **Headless Pi 4B Performance:** `YOLOv8n` NCNN with `NEO_NCNN_THREADS=3` by default in headless/`systemd` mode (leaving 1 Cortex-A72 core free for H.264 decode, ADB, and WebSockets), single-slot stale frame drop, non-blocking async profile saving, and bounded `BlackBoxRecorder` memory (`deque(maxlen=2000)`, max `30` incidents per session, `OSError`-safe).
- **Flight Safety:** Independent 2-finger (`dual-touch`) release on `2→1` transitions and `release_touch()` failures, UI watchdog & DualSense disconnect protection during both autonomous and `MANUAL` flight, circular stick vector clamping (`hypot <= max_lim`), slewed/expo `throttle_pd`, `NaN`/`Inf` input guards, and `VISUAL_FALLBACK` EMA → `KALMAN_COAST` → `LOST` failover.
- **Controller & UI:** Linux `evdev` prioritized for DualSense (with Axis 2/L2 protection and graceful gamepad-less fallback). Responsive mobile/tablet Web UI with Pointer Events, fixed bottom E-Stop bar, reconnect video refresh, and a **"Temizle / Onayla"** button (`clear_critical_overlay`) to acknowledge cleared critical alerts.
- **Server Security:** High-entropy session token with `HttpOnly`/`SameSite=lax` cookie, single-controller WebSocket lock with `2500 ms` pong timeout and `16 ms`/send timeout guard, LAN same-origin CSRF checks (`403`) on state-changing POST endpoints, `/video` cap (`4` clients, `429`), `40 MP` decompression-bomb upload limit with automatic pruning (`5` files / `500 MB`), and POSIX `fcntl.flock` single-instance lock.

---

## Configuration

### CLI Flags (`web_main.py`)

| Flag | Default | Description |
|---|---|---|
| `--headless` | Auto if no `DISPLAY` | Headless mode; disables browser launch and window-capture fallback |
| `--service` / `--persistent` | `False` | Stops tracking & sends `HOVER` on tab disconnect, keeps server running |
| `--host` | `0.0.0.0` | Bind address (`0.0.0.0` enables LAN access) |
| `--port` | `8000` | HTTP/WebSocket port (`0` picks a free port) |
| `--source` | `direct` | Video source: `direct` (PyAV H.264) or `window` |
| `--token` | Random | Fixed session token (or use `NEO_WEB_TOKEN`) |
| `--no-browser` | `False` | Print URL only without opening a browser |
| `--browser` | `default` | Browser mode when not headless: `default` or `app` |

### Environment Variables

| Variable | Headless Default | Description |
|---|---|---|
| `NEO_NCNN_THREADS` | `3` | CPU threads for NCNN inference (`AppConfig` fallback is `4`) |
| `NEO_INFERENCE_IMGSZ` | `320` | Target YOLO/NCNN inference image size |
| `NEO_SCRCPY_MAX_SIZE` | `960` | Maximum video stream width/height (`>= 160`) |
| `NEO_SCRCPY_MAX_FPS` | `30` | Maximum `scrcpy` capture FPS (`>= 1`) |
| `NEO_WEB_TOKEN` | *(auto)* | Optional fixed session token for web UI login |

---

## Pre-Flight Check, Testing & Updates

### Pre-Flight CLI ([scripts/pi_preflight.py](scripts/pi_preflight.py))
Checks user groups (`input`, `plugdev`), `adb` & device state/battery/screen lock, numeric `scrcpy` version, `models/` NCNN `imgsz`, DualSense `evdev`, CPU temp/RAM/`vcgencmd` throttling, and `systemd` service + `.neo_access_url`. Exits `0` if ready (no `FAIL`), `1` otherwise.

```bash
./venv/bin/python scripts/pi_preflight.py
./venv/bin/python scripts/pi_preflight.py --interactive-pad   # 5s live stick/button test
```

### Run Tests & Syntax Checks
```bash
PYTHONDONTWRITEBYTECODE=1 ./venv/bin/python -m unittest discover -s tests -v
bash -n setup_pi.sh
node --check web/app.js web/selftest.js web/modules/*.js web/modules/panels/*.js web/modules/util/*.js
```
Automated CI runs these same checks via [.github/workflows/ci.yml](.github/workflows/ci.yml) (`181` unit & integration tests).

### Update an Existing Pi Install
```bash
cd ~/neo_autonomy_pi
sudo systemctl stop neo-autonomy-pi.service
git switch staging
git pull --ff-only origin staging
./setup_pi.sh
sudo systemctl start neo-autonomy-pi.service
```

---

## Troubleshooting & Logs

| Symptom | Cause / Fix |
|---|---|
| `SurfaceControl.createDisplay` error | Android 15+ requires **`scrcpy 3.1+`**; rebuild from Step 1. |
| ADB shows `unauthorized` | Unlock the phone and tap **Allow USB debugging**. |
| DualSense not detected / permission denied | Ensure user is in `input` group (`sudo usermod -aG input,plugdev $USER`), then re-login. App works fine without a controller. |
| NCNN `imgsz` mismatch warning | Re-export `models/yolov8n_ncnn_model` to match `NEO_INFERENCE_IMGSZ` (`320`). |
| `throttled=0x1` / under-voltage | Use an official 5V/3A+ Raspberry Pi 4 power supply. |
| Browser asks for token | Open the full URL from `cat .neo_access_url` (never commit or share it). |

### Diagnostic Logs (`ai-log/`)
Runtime health summaries (no images, no tokens) rotate in `ai-log/diagnostics.jsonl` (max `5 × 2 MB`). To export them from the Pi:

```bash
tar -czf /tmp/neo-ai-log.tar.gz ~/neo_autonomy_pi/ai-log/
# From your PC:
scp pi@<PI_IP>:/tmp/neo-ai-log.tar.gz .
```

Flight telemetry and incident snapshots are stored separately under `logs/` (BlackBox). See [README_PI.md](README_PI.md) for the detailed field-test checklist.

---

## Safety Disclaimer

Always perform your first stream, joystick calibration, disconnect, and `HOVER` release checks **with propellers removed** or in a controlled open area. Keep your hands on the physical controller (DualSense Circle / DJI RC) as the primary emergency stop.
