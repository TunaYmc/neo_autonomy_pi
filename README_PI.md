# Neo Autonomy Pi (`neo_autonomy_pi`)

**Raspberry Pi 4 Model B (4 GB RAM / Raspberry Pi OS Lite 64-bit `aarch64`)** ve Debian/Ubuntu Linux için optimize edilmiş ekransız (*headless*) DJI Neo otonom takip sunucusudur.

## PC Sürümünden Farkları
- **YOLOv8n NCNN (4 CPU Thread, `imgsz=320`):** CUDA/MPS olmadan CPU üzerinde çıkarım; performans gerçek Pi'de ölçülmelidir; `.pt` dosyası varsa ilk açılışta/kurulumda NCNN'e otomatik dönüştürülüp `gc.collect()` ile bellek temizlenir.
- **Stale Frame Drop:** Çıkarım süresi döngüyü aşarsa eski kareler biriktirilmez, yalnızca en güncel kare işlenir.
- **Hafif Bağımlılıklar (`requirements-pi.txt`):** Masaüstü `PySide6` (`main.py`, `ui/`) ve `pygame` GUI zorunluluğu kaldırıldı. `evdev`/`pygame` yoksa sistem uyarı verip kolsuz modda çalışmaya devam eder.
- **RTH / Pose Devre Dışı:** `enable_pose_model=False` ve `rth_enabled=False` ile `yolov8n-pose` yüklenmez; RAM kullanımı gerçek Pi üzerinde ölçülmelidir.
- **Headless + Kalıcı Servis (`--headless --service`):** `0.0.0.0:8000` üzerinden LAN'daki telefon/PC tarayıcısından erişilir. Tarayıcı sekmesi kapandığında drone takip durdurulur ve joystick bırakma komutu denenir, ancak sunucu yeniden bağlanmaya hazır şekilde çalışmaya devam eder.

---

## İlk kurulum (Raspberry Pi OS Lite 64-bit)

Bu adımların tamamı Pi üzerinde uygulanır. Proje `staging` dalından alınır; yalnızca uzak repoya gönderilmiş commit'ler Pi'ye gelir. Önceki yerel değişiklikler push edilmediyse bu özellikler klonda bulunmaz.

1. Git ve temel sistem araçlarını kurun, projeyi indirin:

```bash
sudo apt update
sudo apt install -y git wget
cd ~
git clone --branch staging https://github.com/TunaYmc/neo_autonomy_pi.git
cd neo_autonomy_pi
```

2. Aşağıdaki **scrcpy sürümü** bölümündeki 2.1 kurulumunu tamamlayın. Dağıtım paketindeki farklı bir sürüm betik tarafından reddedilir.
3. `models/yolov8n.pt` veya geçerli `models/yolov8n_ncnn_model/` klasörünü güvenilir kaynağınızdan Pi'ye kopyalayın. Model dosyaları Git'te bulunmaz; `git clone` bunları indirmez. Modeli kopyaladıktan sonra:

```bash
cd ~/neo_autonomy_pi
chmod +x setup_pi.sh
./setup_pi.sh
```

Betik eksik sistem paketlerini kurmayı dener, sanal ortam bağımlılıklarını yükler ve NCNN modelini doğrular. Eksik sudo yetkisi, desteklenmeyen scrcpy veya bulunamayan model durumunda durur. Kurulum başarısızsa hata düzeltilmeden servisi başlatmayın. Bağımlılıklar için internet erişimi gerekir.

---

## Çalıştırma

Telefonda geliştirici seçenekleri ve USB hata ayıklamayı açın, kabloyu bağlayın ve telefondaki yetkilendirme isteğini onaylayın. Pi'de `adb devices` çıktısında cihazın `device` durumunda göründüğünü doğrulayın. Birden fazla ADB cihazı bağlıysa önce yalnızca kullanılacak telefonu bağlı bırakın.

### Manuel Başlatma
```bash
./venv/bin/python web_main.py --headless --service --host 0.0.0.0 --port 8000
```
Erişim adresi token içerdiği için uygulamanın terminal veya systemd günlüğüne yazılmaz. Uygulamayı çalıştıran kullanıcıyla ayrı bir terminalde aşağıdaki korumalı dosyayı okuyun; adresi yalnızca güvendiğiniz kişilerle paylaşın:
```bash
cat .neo_access_url
```
İsteğe bağlı sabit token için `--token` veya `NEO_WEB_TOKEN` kullanabilirsiniz:
```bash
NEO_WEB_TOKEN="gizli-token" ./venv/bin/python web_main.py --headless --service
```

### `systemd` Kalıcı Servis Kurulumu
Servis dosyası varsayılan olarak `pi` kullanıcısını ve `/home/pi/neo_autonomy_pi` yolunu kullanır; farklı kullanıcı veya konum için `User`, `WorkingDirectory` ve `ExecStart` alanlarının üçünü de düzeltin. `ai-log/` ve erişim dosyası için çalışma dizini servis kullanıcısına yazılabilir olmalıdır.

```bash
sudo cp deploy/neo-autonomy-pi.service /etc/systemd/system/neo-autonomy-pi.service
# Kullanıcı adı veya dizin /home/pi/neo_autonomy_pi'den farklıysa düzenleyin:
sudo nano /etc/systemd/system/neo-autonomy-pi.service
sudo systemctl daemon-reload
sudo systemctl enable --now neo-autonomy-pi.service
sudo systemctl status neo-autonomy-pi.service
sudo journalctl -u neo-autonomy-pi.service -f
```


## scrcpy sürümü

Doğrudan video ve kontrol yolu scrcpy **2.1** sunucu protokolünü hedefler. Debian Bookworm paketindeki 1.25 bu seçeneklerle uyumlu değildir. `setup_pi.sh` farklı veya tespit edilemeyen bir sürümde durur. Pi/telefon uyumu henüz doğrulanmamıştır; bu bir performans iddiası değildir.

2.1 istemcisi ve aynı sürüm sunucusunu resmi kaynaktan kurun. [Resmi derleme yönergeleri](https://github.com/Genymobile/scrcpy/blob/v2.1/doc/build.md) paket bağımlılıklarını listeler. Önceden derlenmiş sunucu ile örnek:

```bash
sudo apt install git wget adb meson ninja-build pkg-config libsdl2-dev libavcodec-dev libavdevice-dev libavformat-dev libavutil-dev libswresample-dev libusb-1.0-0-dev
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

Tekrar kurarken `/tmp/scrcpy-2.1` varsa önce o dizini kullanın veya kaldırın. `SCRCPY_SERVER_PATH` verilirse tam olarak 2.1 sunucusuna işaret etmelidir; yanlış sunucu sürümü telefonda bağlantıyı reddeder.

## Mevcut kurulumu güncelleme

```bash
cd ~/neo_autonomy_pi
sudo systemctl stop neo-autonomy-pi.service  # servis kullanılıyorsa
git switch staging
git pull --ff-only origin staging
./setup_pi.sh
sudo systemctl start neo-autonomy-pi.service # servis kullanılıyorsa
```

Kurulum bağımlılıkları yeniden denetler ve mevcut modeli kullanır. Model yoksa `models/yolov8n.pt` veya geçerli NCNN modeli sağlanmalıdır; kurulum hata verirse servisi başlatmadan hatayı çözün. Python paketleri alt sınırlarla tanımlıdır, sürümler tamamen kilitli değildir; güncelleme sırasında değişebilir.

## Gerçek cihaz kontrol listesi

Pervaneler sökülüyken veya güvenli test ortamında: OS/çekirdek, Python, ADB, scrcpy ve telefon Android sürümlerini kaydedin. Görüntüyü ve manuel joystick bırakmayı kontrol edin. Görüntüyü, ADB'yi ve tarayıcıyı ayrı ayrı keserek takibin durduğunu, bağlantı gelince kendiliğinden başlamadığını doğrulayın. Bırakma komutu başarısızsa fiziksel sonucu varsaymayın. FPS, kare yaşı, çıkarım süresi, işlemci/RAM ve Pi sıcaklığını kısa ve uzun çalışma boyunca kaydedin; performans hedeflerini bu ölçümlerden sonra belirleyin. RTH ve pose kapalı kalır.


## AI tanı kayıtlarını alma

Uygulama çalışırken `ai-log/diagnostics.jsonl` içine hata ve durum özetleri yazar. Kayıtlar 5 dosyada, dosya başına en fazla 2 MB tutulur; eski kayıtlar döndürülür. Kaydedici disk hatasında uçuş kontrolünü bekletmez. `decoded_fps` çözümlenen video hızıdır; `control_loop_fps` kontrol döngüsü hızıdır. `null`, ölçümün alınamadığı veya güvenilir biçimde ayırt edilemediği anlamına gelir.

Sorunu yeniden oluşturduktan sonra, proje dizininde:

```bash
cd ~/neo_autonomy_pi
ls -lh ai-log
tar -czf /tmp/neo-ai-log.tar.gz ai-log/
```

`/tmp/neo-ai-log.tar.gz` dosyasını bilgisayarınıza alıp AI sohbetine manuel yükleyin. Başka bir bilgisayardan SSH ile örnek (kendi Pi kullanıcı adınızı ve adresinizi kullanın):

```bash
scp pi@PI_ADRESI:/tmp/neo-ai-log.tar.gz .
```

AI-log görüntü içermez ve otomatik gönderilmez. Erişim dosyasını `.neo_access_url`, servis ortam değişkenlerini veya tam systemd günlüğünü paylaşmayın: token içerebilirler. Mevcut `logs/` blackbox kayıtları ve olay kareleri görüntü ve koordinat içerebilir; ancak tanı için özellikle gerekirse inceleyip ayrıca paylaşın. Paylaşmadan önce oluşturulan arşivi ve içeriğini kontrol edin.
