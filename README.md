# Neo Autonomy Pi (`neo_autonomy_pi`)

**DJI Neo** dronunu **Raspberry Pi 4 Model B (4 GB RAM / Raspberry Pi OS Lite 64-bit `aarch64`)** üzerinden, **DJI Fly** uygulaması kurulu ve **USB Hata Ayıklama** açık bir **Android telefon** aracılığıyla otonom takibe (`FOLLOW`, `CIRCLE`, `MANUAL`, `HOVER`) geçiren ekransız (*headless*) web komuta merkezidir.

> Bu depo yalnızca **Raspberry Pi OS Lite 64-bit** (ve test amaçlı Debian/Ubuntu Linux) için hazırlanmıştır. Masaüstü `PySide6` arayüzü (`main.py`, `ui/`) ve `RTH` / `yolov8n-pose` bu sürümde yer almaz.

---

## Özellikler ve Mimari

| Bileşen | Modül | Sorumluluk |
|---|---|---|
| **Headless Web Sunucusu** | [web_main.py](web_main.py), [server/app.py](server/app.py), [server/security.py](server/security.py) | `0.0.0.0:8000` LAN erişimi, token + `HttpOnly` çerez koruması, tek kontrolcü kilidi, `--service` kalıcı servis modu |
| **Görüntü Takibi (NCNN)** | [engine/detector.py](engine/detector.py), [core/vision_tracker.py](core/vision_tracker.py) | `YOLOv8n` NCNN (`imgsz=320`, `4` CPU thread) + `ByteTrack`, 2D Kalman *Target Coasting*, HSV + CSRT Re-ID, `gc.collect()` bellek temizliği |
| **Bayat Kare Atma** | [core/desktop_workers.py](core/desktop_workers.py) | Tek slotlu `InferenceWorker` + `inference_stale_timeout_sec` ile gecikme birikmesini önleme |
| **Doğrudan Video Akışı** | [engine/frame_source.py](engine/frame_source.py), [core/scrcpy_manager.py](core/scrcpy_manager.py) | `scrcpy 2.1` ham H.264 + `PyAV` (`--source direct`) ve telefonsuz test için Demo Video/Görsel modu |
| **Uçuş & Dokunma Kontrolü** | [engine/flight_engine.py](engine/flight_engine.py), [core/pd_controller.py](core/pd_controller.py), [core/adb_bridge.py](core/adb_bridge.py) | `dt` tabanlı PD kontrol, *Cubic Expo*, *Slew-Rate/Jerk* limiti, `scrcpy` kontrol soketi / ADB dokunma enjeksiyonu |
| **Opsiyonel Gamepad** | [core/dualsense_guard.py](core/dualsense_guard.py) | `evdev` / `pygame` varsa DualSense/gamepad override; yoksa uyarı verip kolsuz modda devam eder |
| **Kara Kutu & AI Tanı** | [core/blackbox.py](core/blackbox.py), [engine/ai_log.py](engine/ai_log.py) | `logs/` telemetri/olay kaydı ve döndürmeli `ai-log/diagnostics.jsonl` tanı günlüğü |

---

## Raspberry Pi OS Lite 64-bit Kurulumu

### 1. Depoyu İndirme
```bash
sudo apt update && sudo apt install -y git wget
cd ~
git clone --branch staging https://github.com/TunaYmc/neo_autonomy_pi.git
cd neo_autonomy_pi
```

### 2. `scrcpy 2.1` Kurulumu
Doğrudan H.264 akışı ve dokunma enjeksiyonu **scrcpy 2.1** protokolünü hedefler. Dağıtım depolarındaki eski sürümler (ör. `1.25`) desteklenmez ve `setup_pi.sh` tarafından reddedilir.

```bash
sudo apt install -y git wget adb meson ninja-build pkg-config libsdl2-dev \
  libavcodec-dev libavdevice-dev libavformat-dev libavutil-dev libswresample-dev libusb-1.0-0-dev
cd /tmp
git clone --branch v2.1 --depth 1 https://github.com/Genymobile/scrcpy.git scrcpy-2.1
cd scrcpy-2.1
wget -O scrcpy-server https://github.com/Genymobile/scrcpy/releases/download/v2.1/scrcpy-server-v2.1
echo '5b8bf1940264b930c71a1c614c57da2247f52b2d4240bca865cc6d366dff6688  scrcpy-server' | sha256sum -c -
meson setup build --buildtype=release -Dprebuilt_server="$PWD/scrcpy-server"
ninja -C build
sudo ninja -C build install
scrcpy --version
```

### 3. Model ve Bağımlılık Kurulumu
`models/yolov8n.pt` (veya hazır `models/yolov8n_ncnn_model/`) dosyasını `~/neo_autonomy_pi/models/` altına kopyaladıktan sonra kurulum betiğini çalıştırın:

```bash
cd ~/neo_autonomy_pi
chmod +x setup_pi.sh
./setup_pi.sh
```

`setup_pi.sh`:
1. Gerekli sistem paketlerini (`python3-venv`, `python3-dev`, `libevdev-dev`, `gcc`, `adb`, `ffmpeg`, `libgl1`, `libglib2.0-0`) kontrol edip kurar.
2. `scrcpy 2.1` ve `scrcpy-server` varlığını doğrular.
3. `venv` oluşturur, [requirements-pi.txt](requirements-pi.txt) ve opsiyonel `evdev` paketini kurar.
4. `models/yolov8n.pt` -> `models/yolov8n_ncnn_model` (`imgsz=320`) dönüşümünü yapıp `.param`/`.bin` dosyalarını doğrular.

---

## Çalıştırma

Android telefonunuzda **USB Hata Ayıklama**'yı açıp Pi'ye bağlayın, `adb devices` çıktısında `device` göründüğünü doğrulayın ve **DJI Fly** uygulamasını açın.

### Manuel Başlatma
```bash
cd ~/neo_autonomy_pi
./venv/bin/python web_main.py --headless --service --host 0.0.0.0 --port 8000
```

Güvenlik nedeniyle token içeren tam erişim URL'si terminal/systemd loglarına basılmaz; yalnızca şu korumalı dosyaya (`0600`) yazılır:
```bash
cat .neo_access_url
```
Telefon veya bilgisayar tarayıcınızdan bu adresi açarak bağlanabilirsiniz. Sabit token kullanmak isterseniz:
```bash
NEO_WEB_TOKEN="guclu-token" ./venv/bin/python web_main.py --headless --service --host 0.0.0.0 --port 8000
```

### `systemd` Kalıcı Servis Kurulumu
[deploy/neo-autonomy-pi.service](deploy/neo-autonomy-pi.service) varsayılan olarak `pi` kullanıcısı ve `/home/pi/neo_autonomy_pi` yolunu kullanır; farklıysa `User`, `WorkingDirectory` ve `ExecStart` satırlarını güncelleyin.

```bash
sudo cp deploy/neo-autonomy-pi.service /etc/systemd/system/neo-autonomy-pi.service
sudo nano /etc/systemd/system/neo-autonomy-pi.service
sudo systemctl daemon-reload
sudo systemctl enable --now neo-autonomy-pi.service
sudo journalctl -u neo-autonomy-pi.service -f
```

`--service` modunda tarayıcı sekmesi kapandığında takip **anında durdurulur** ve joystick bırakma (`HOVER`) komutu gönderilir; ancak sunucu yeniden bağlanmaya hazır şekilde çalışmaya devam eder.

---

## Güncelleme, Testler ve Tanı

### Güncelleme
```bash
cd ~/neo_autonomy_pi
sudo systemctl stop neo-autonomy-pi.service
git switch staging
git pull --ff-only origin staging
./setup_pi.sh
sudo systemctl start neo-autonomy-pi.service
```

### Birim Testleri
```bash
cd ~/neo_autonomy_pi
./venv/bin/python -m unittest discover -s tests -v
```

### AI Tanı Kayıtları (`ai-log/`)
Çalışma sırasında `ai-log/diagnostics.jsonl` (en fazla 5 × 2 MB döndürmeli) dosyasına FPS, akış ve hata özetleri yazılır; gizli token (`.neo_access_url`) veya görüntü içermez. Ayrıntılı saha kontrol listesi için [README_PI.md](README_PI.md) dosyasına bakabilirsiniz.
