# Neo Autonomy Pi (`neo_autonomy_pi`)

**Raspberry Pi 4 Model B (4 GB RAM / Raspberry Pi OS Lite 64-bit `aarch64`)** ve Debian/Ubuntu Linux için optimize edilmiş ekransız (*headless*) DJI Neo otonom takip sunucusudur.

## PC Sürümünden Farkları
- **YOLOv8n NCNN (4 CPU Thread, `imgsz=320`):** CUDA/MPS olmadan Cortex-A72 üzerinde düşük gecikmeli çıkarım; `.pt` dosyası varsa ilk açılışta/kurulumda NCNN'e otomatik dönüştürülüp `gc.collect()` ile bellek temizlenir.
- **Stale Frame Drop:** Çıkarım süresi döngüyü aşarsa eski kareler biriktirilmez, yalnızca en güncel kare işlenir.
- **Hafif Bağımlılıklar (`requirements-pi.txt`):** Masaüstü `PySide6` (`main.py`, `ui/`) ve `pygame` GUI zorunluluğu kaldırıldı. `evdev`/`pygame` yoksa sistem uyarı verip kolsuz modda çalışmaya devam eder.
- **RTH / Pose Devre Dışı:** `enable_pose_model=False` ve `rth_enabled=False` ile `yolov8n-pose` yüklenmez; RAM kullanımı 1.5 GB altında tutulur.
- **Headless + Kalıcı Servis (`--headless --service`):** `0.0.0.0:8000` üzerinden LAN'daki telefon/PC tarayıcısından erişilir. Tarayıcı sekmesi kapandığında drone **anında güvenli `HOVER` moduna geçer**, ancak sunucu yeniden bağlanmaya hazır şekilde çalışmaya devam eder.

---

## Tek Komutluk Kurulum (Raspberry Pi 4B / Debian)

```bash
git clone -b staging https://github.com/TunaYmc/neo_autonomy_pi.git && cd neo_autonomy_pi && chmod +x setup_pi.sh && ./setup_pi.sh
```

`setup_pi.sh` şunları otomatik yapar:
1. Sistem paketlerini (`python3-venv`, `python3-dev`, `libevdev-dev`, `gcc`, `adb`, `scrcpy`, `ffmpeg`, `libgl1`, `libglib2.0-0`) kontrol edip kurar.
2. `venv` sanal ortamını oluşturur ve `requirements-pi.txt` bağımlılıklarını kurar.
3. `models/yolov8n.pt` -> `models/yolov8n_ncnn_model` (`imgsz=320`) dönüşümünü yapıp doğrular.

---

## Çalıştırma

### Manuel Başlatma
```bash
./venv/bin/python web_main.py --headless --service --host 0.0.0.0 --port 8000
```
Açılışta terminalde LAN erişim adresi yazdırılır:
```text
[WEB] Arayüz hazır (LAN): http://192.168.1.42:8000/?token=...
```
İsteğe bağlı sabit token için `--token` veya `NEO_WEB_TOKEN` kullanabilirsiniz:
```bash
NEO_WEB_TOKEN="gizli-token" ./venv/bin/python web_main.py --headless --service
```

### `systemd` Kalıcı Servis Kurulumu
```bash
sudo cp deploy/neo-autonomy-pi.service /etc/systemd/system/neo-autonomy-pi.service
# Kullanıcı adı veya dizin /home/pi/neo_autonomy_pi'den farklıysa düzenleyin:
sudo nano /etc/systemd/system/neo-autonomy-pi.service
sudo systemctl daemon-reload
sudo systemctl enable --now neo-autonomy-pi.service
sudo journalctl -u neo-autonomy-pi.service -f
```
