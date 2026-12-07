# DJI Neo — Otonom Takip Komuta Merkezi (`neo_autonomy`)

**DJI Neo** dronunu **macOS**, **Windows** veya **Linux** üzerinden, **DJI Fly** uygulaması kurulu ve **USB Hata Ayıklama (USB Debugging)** açık **herhangi bir Android telefon** ile otonom takibe (`FOLLOW`, `CIRCLE`, `MANUAL` modları) geçiren 60 FPS masaüstü komuta merkezidir. Kontrol ve acil müdahale için **Sony DualSense**, standart gamepad veya **klavye/fare** kullanılabilir.

> **Not:** İlk çalıştırmada `ultralytics` kütüphanesi `yolov8n.pt` model ağırlığını (~6 MB) otomatik indirir. İlk açılışı internet bağlantısı varken yapmanız yeterlidir; sonrasında tamamen çevrimdışı çalışır.

---

## Teknoloji Yığını ve Mimari

| Bileşen | Dosya / Modül | Sorumluluk |
|---|---|---|
| **Arayüz & 60 Hz Döngü** | `PySide6` ([main_window.py](ui/main_window.py), [video_canvas.py](ui/video_canvas.py)) | `16 ms` `PreciseTimer`, `Format_BGR888` zero-copy video çizimi, Bento kontrol paneli ve HUD |
| **Asenkron Ekran Yakalama** | `scrcpy` + `CaptureWorker` ([scrcpy_manager.py](core/scrcpy_manager.py)) | 60 FPS canlı `scrcpy` akışını arka plan thread'inde yakalar (UI thread'ini bloklamaz) |
| **Görüntü Takibi** | `YOLOv8n` + `ByteTrack` + `PyTorch` (`MPS`/`CUDA`/`CPU`) ([vision_tracker.py](core/vision_tracker.py)) | `InferenceWorker` üzerinde nesne tespiti, 2D Kalman + üstel hız tahminli *Target Coasting*, HSV + CSRT görsel Re-ID |
| **Uçuş Kontrolcüsü** | `PDController` ([pd_controller.py](core/pd_controller.py)) | `dt` tabanlı PD kontrol, *Cubic Expo*, *Slew-Rate Limiter*, *Yaw-Pitch Decoupling* ve `CIRCLE` yörünge rampası |
| **Dokunmatik Enjeksiyon** | `ADBBridge` ([adb_bridge.py](core/adb_bridge.py)) | `scrcpy-server` kontrol soketi üzerinden 2 parmak (Sol + Sağ sanal joystick) dokunma iletimi |
| **Gamepad & Güvenlik** | `DualSenseGuard`, `HealthGuard` ([dualsense_guard.py](core/dualsense_guard.py), [health_guard.py](core/health_guard.py)) | Sağ çubuk anlık override, Üçgen tuşu ile olay kaydı, kare donması ve yönelim denetimi |
| **Adli Kara Kutu** | `BlackBoxRecorder` ([blackbox.py](core/blackbox.py)) | Lock-free `SimpleQueue`, 2 sn toplu `telemetry.csv`, 10 sn RAM ring-buffer (`incidents/`), `session_meta.json` ve `flight_report.md` |

---

## İlk Kurulum

### 1. Sistem Bağımlılıkları (`scrcpy` ve `adb`)
- **macOS (Homebrew):**
  ```bash
  brew install scrcpy android-platform-tools
  ```
- **Windows (PowerShell):**
  ```powershell
  winget install Genymobile.scrcpy
  ```
- **Linux (Ubuntu / Debian):**
  ```bash
  sudo apt install scrcpy android-tools-adb
  ```

### 2. Python Ortamı
```bash
git clone https://github.com/TunaYmc/neo_autonomy.git
cd neo_autonomy
python3 -m venv venv
```

- **macOS / Linux:**
  ```bash
  source venv/bin/activate
  pip install --upgrade pip && pip install -r requirements.txt
  ```
- **Windows (PowerShell):**
  ```powershell
  .\venv\Scripts\Activate.ps1
  python -m pip install --upgrade pip
  pip install -r requirements.txt
  ```

*(NVIDIA GPU'lu Windows/Linux sistemlerde CUDA hızlandırması için `torch`'un CUDA uyumlu sürümünü kurabilirsiniz; Apple Silicon'da `MPS` otomatik seçilir.)*

---

## Günlük Çalıştırma Rehberi

Kurulumu tamamladıktan sonra her kullanımda yalnızca şu adımları izleyin:

1. Android telefonunuzda **USB Hata Ayıklama**'yı açık tutun, USB kablosuyla bilgisayara bağlayın ve **DJI Fly** uygulamasını açın. *(Telefon olmadan test için arayüzdeki **Demo Video** butonunu kullanabilirsiniz.)*
2. Sanal ortamı aktif edip uygulamayı başlatın:
   - **macOS / Linux:**
     ```bash
     cd neo_autonomy && source venv/bin/activate && python main.py
     ```
   - **Windows (PowerShell):**
     ```powershell
     cd neo_autonomy; .\venv\Scripts\Activate.ps1; python main.py
     ```

### Kısayollar ve Kontroller
- **Kalibrasyon:** Ekrandaki Sol/Sağ sanal joystick merkezlerine tıklayın ve çapı DJI Fly joystickleriyle eşleyin (`calibration_profile.json` otomatik kaydedilir).
- **Hedef Seçimi:** Görüntüde takip edilecek nesneye tıklayın veya kutu çizin.
- **`SPACE`:** Otonom takibi başlatır / durdurur.
- **`ESC`:** Acil hover (tüm sanal dokunmaları bırakır).
- **Gamepad / DualSense:** Sağ çubuğa dokunduğunuz anda kontrol `MANUAL` moda geçer; **Üçgen** tuşu son 10 sn + sonraki 2 sn HUD görüntüsünü `logs/flight_*/incidents/` altına kaydeder.

---

## Testleri Çalıştırma

```bash
python3 -m unittest discover -s tests -v
```

---

## Web Arayüzü (`web_main.py`)

PySide6 masaüstü arayüzünün yanında, sistemin **varsayılan tarayıcısında** açılan saf HTML/CSS/ES modüllü yerel kontrol arayüzüdür. Tüm görüntü işleme, YOLOv8, PD, ADB dokunma, DualSense ve kara kutu mantığı Python ana thread'inde çalışır; tarayıcı yalnızca ekran ve kumanda panelidir.

> **UYARI: ESKİ MASAÜSTÜ ARAYÜZÜNÜ (`main.py`) VE WEB ARAYÜZÜNÜ (`web_main.py`) AYNI ANDA ÇALIŞTIRMAYIN!**
> İki süreç aynı anda çalıştırılırsa aynı telefona dokunma komutu göndermeye çalışır. Ortak `.neo_autonomy.lock` kilit dosyası aynı anda ikinci sürecin açılmasını engeller.

### Kurulum ve Çalıştırma
1. Temel bağımlılıklara ek olarak web bağımlılıklarını kurun:
   ```bash
   pip install -r requirements-web.txt
   ```
   *(Paketler: `fastapi`, `uvicorn`, `websockets`, `av` / PyAV)*
2. Başlatın:
   ```bash
   python web_main.py
   ```
   - Varsayılan olarak yerel kontrol URL'si sistem varsayılan tarayıcınızda yeni sekmede (`webbrowser.open(..., new=2)`) açılır (`--browser default`).
   - İsteğe bağlı Chrome/Edge uygulama penceresi modu: `python web_main.py --browser app`.
   - Tarayıcı açmadan yalnızca sunucuyu başlatmak için: `python web_main.py --no-browser`.
   - Varsayılan video kaynağı `--source direct` (pencere açmadan `scrcpy-server` ham H.264 + PyAV ile doğrudan akış; başarısız olursa otomatik olarak `WindowCaptureSource` yedeğine düşer).
   - İsteğe bağlı pencere yakalama modu: `python web_main.py --source window`.

### Güvenlik Modeli ve Kısayollar
- Sunucu **yalnızca `127.0.0.1`** üzerinde rastgele boş bir porta bağlanır (LAN/telefon erişimi kapalıdır).
- Her açılışta tek seferlik `secrets.token_urlsafe(32)` token üretilir, doğrulandıktan sonra `HttpOnly; SameSite=strict` çereze alınır ve adres çubuğundan temizlenir (`302`).
- WebSocket (`/ws`) `Origin` ve `Host` doğrulaması, sıkı CSP (`default-src 'self'`, inline script yok) ve **tek kontrolcü** kuralı uygulanır (ikinci sekme salt-okunurdur).
- **1,5 sn kopma kuralı:** Kontrolcü sekmeden 1,5 sn mesaj (`ping` dahil) gelmezse (veya sekme kapatılırsa) otonom takip otomatik durdurulur ve dron `HOVER`'a geçer.
- **Kısayollar:** `Space` (Takip Başlat/Durdur), `Escape` (her koşulda anında Acil Durdur / Hover), `G` (Kara Kutu yer imi), `R` (Hibrit RTH Başlat/İptal). **Gerçek acil durdurma her zaman DualSense Daire tuşudur** (tarayıcı odak kaybederse klavye çalışmaz).

### Bilinen Kısıtlar
- Tarayıcı sekmesi `Ctrl+W` / `Cmd+W` ile kapatılırsa ~1,5 sn kopma→hover kuralı devreye girer; süreç **Kapat** butonu veya terminalden `Ctrl+C` ile kapatılır.
- Çevrimdışı öz-test sayfası: uygulama açıkken `/static/selftest.html`.

### Sorun Giderme
- **Port / başlangıç hatası:** `web_main.py` otomatik boş port seçer; 15 sn içinde `/health` yanıt vermezse net hata verip kapanır.
- **Token / 401 hatası:** Tarayıcıyı ilk açılan URL dışından manuel açtıysanız eski çerez geçersizdir; `web_main.py`'yi yeniden başlatın.
- **Kilit dosyası (`.neo_autonomy.lock`):** Ölü sürece ait eski kilit otomatik temizlenir; çalışan bir `main.py` veya `web_main.py` varsa onu kapatmadan yenisi açılmaz.
- **Doğrudan akışta kare gelmiyor:** `--source direct` başarısız olursa otomatik pencere yakalamaya düşer; elle zorlamak için `python web_main.py --source window` kullanın.
- **Modeller hazırlanıyor uyarısı:** İlk açılışta `yolov8n.pt` / `yolov8n-pose.pt` indirilirken/yüklenirken **Takibi Başlat** kilitlidir; yükleme bitince otomatik açılır.

