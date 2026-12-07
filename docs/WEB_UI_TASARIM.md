# Neo Autonomy — Web Kontrol Arayüzü Tasarım Dokümanı (Faz 0)

## 1. Depo Doğrulama Özeti ve Ortam
- **Dal ve çalışma ağacı:** `staging` (`nothing to commit, working tree clean`).
- **Python sürümü:** `Python 3.14.4`.
- **Mevcut testler:** `.venv-test/bin/python3 -m unittest tests.test_core` → **102 test geçti** (`1.307s`).
- **Bağımlılık durumu (`.venv-test`):** `cv2` ve `numpy` kurulu; `fastapi`, `uvicorn`, `av`, `playwright`, `PySide6`, `pygame` kurulu değil (kurulum için kullanıcı onayı beklenir, onaylananlar `requirements-web.txt` dosyasına yazılır).
- **Koddaki doğrulanan iddialar ve bulgular:**
  1. `core/desktop_workers.py` tamamen Qt'siz (`CaptureWorker`, `InferenceWorker`, `HealthPollWorker`). `InferenceWorker._run_loop` içinde `self._tracker.update(...)` çevresinde `try/except` yok (sağlamlaştırma kapsam içi).
  2. `main.py` PySide6'yı tembel import ediyor; `sys.excepthook`, `threading.excepthook`, `SIGINT`/`SIGTERM` ile `adb.release_touch(emergency=True)` ve `_enable_windows_dpi_awareness()` içeriyor.
  3. `ui/main_window.py` içinde `_on_frame_tick` (`config.ui_timer_interval_ms = 16` ms), `_on_status_tick` (1000 ms), `_load_calibration_profile`, `_save_calibration_profile`, `_collect_settings_dict`, `_apply_settings_dict`, `_ui_watchdog_loop` mevcut.
  4. **Sadece raporlanan mevcut hatalar (taşırken çoğaltılmayacak):**
     - `ui/main_window.py:1237` (`_on_canvas_clicked` içinde `if self._pilot_capture_mode:` dalı): `x1, x2, y1, y2` tanımsız (`NameError` riski; RTH/pilot kapsam dışı olduğu için yalnızca raporlanır).
     - `ui/main_window.py:1417` (`_apply_settings_dict`): Değer aralığı/tip doğrulaması yapmıyor (web tarafında `settings_schema` ile atomik doğrulanacak).
     - `ui/main_window.py:1062` (`_on_status_tick`): Windows'ta her saniye `USER` handle sayısını yazdırıyor (web tarafında yalnızca `> 200` eşiği aşılınca yazılacak).
     - `ui/main_window.py:187` (`get_win_user_handle_count`): `GetGuiResources` sonucu `> 200` uyarısı var, normal durumda da log basıyor.
  5. **Çelişki / dikkat:** `ui/main_window.py` yorumu `# 33ms (~30 FPS)` diyor ancak `config.ui_timer_interval_ms = 16` (~60 Hz). Web motoru `config.ui_timer_interval_ms` değerini kullanacak.

---

## 2. `ui/main_window.py` İşleyici Envanteri (`_on_*`, `_set_*`, `_toggle_*`)

| Ad | Tetikleyici | Yan Etkiler | Değiştirdiği Durum | Çağırdığı Core Fonksiyonları |
|---|---|---|---|---|
| `_on_frame_tick` | 16 ms ana zamanlayıcı | DualSense poll, kare alma, inference gönderme, PD/ADB dokunuş, kara kutu örneği, HUD/canvas/wizard güncelleme | `_ui_heartbeat_ts`, `_last_tick_ts`, `_last_frame_w/h`, `_fps_smooth`, `_yaw_search_*`, `_was_coasting`, `_last_track_seq`, `_last_inf_frame_ts`, `_ego_motion_ema_px`, `_last_err_x_sign` | `dualsense.poll`, `dualsense.consume_*`, `scrcpy.read_frame`, `capture_worker.get_latest_frame_with_ts`, `health.mark_frame_received`, `health.check_frame_freeze`, `inference_worker.submit_frame`, `inference_worker.get_latest_result`, `pd.compute`, `pd.compute_yaw_search`, `pd.step_slew_only`, `pd.begin_reacquire_ramp`, `pd.sync_slew_to_zero`, `adb.send_dual_touch`, `adb.send_touch_move`, `tracker.set_*`, `blackbox.record_frame` |
| `_on_status_tick` | 1000 ms durum zamanlayıcı | Win handle logu, DualSense telemetri, health context, kritik uyarıda takip durdurma, scrcpy başlat/durdur, adım 1→2/3 geçişi | `_scrcpy_started`, `_step` | `dualsense.get_latest_sticks`, `health_worker.set_context`, `health_worker.get_latest`, `scrcpy.start_live_scrcpy`, `scrcpy.stop_live_scrcpy` |
| `_on_joystick_radius_changed` | Yarıçap stepper / tuval sürükleme / tekerlek | Yarıçapları config `[10, 500]` aralığına sıkıştırır, profil kaydeder | `_has_custom_radii`, `_left_radius_px`, `_right_radius_px`, `_left_radius_ratio`, `_right_radius_ratio` | `pd.set_joystick_radius`, `pd.set_left_joystick_radius` (via `_apply_radii`) |
| `_set_step` | Adım geçişleri | Canvas ve wizard adımını günceller | `_step` | — |
| `_on_open_demo_video` | Demo Video / Görsel butonu | Demo modunu açar/kapatır, aktifse takibi durdurur | `_scrcpy_started`, `_last_frame_w/h`, `_fps_smooth`, `_step` | `scrcpy.start_demo_video`, `scrcpy.stop_demo_video` |
| `_on_calibrate_side_requested` | Sol/Sağ Joystick Merkezi Seç butonu | Kalibrasyon hedef tarafını ayarlar (sol yalnızca demo veya çift dokunuş varsa) | `_calibrating_side` | — |
| `_on_canvas_clicked` | Video tuvaline tıklama | Oryantasyon ve joystick sınırı doğrular, merkez seçer, profil kaydeder, hedef kilitler | `_left_joystick_center`, `_joystick_center`, `_left_center_ratio`, `_right_center_ratio`, `_calibrating_side`, `_follow_distance_pct`, `_step` | `health.check_orientation`, `health.validate_left_joystick_click`, `health.validate_joystick_click`, `tracker.select_target_at` |
| `_on_canvas_roi_selected` | Video tuvalinde ROI dikdörtgeni çizme | Oryantasyon kontrolü sonrası ROI hedef kilitler | `_follow_distance_pct`, `_step` | `health.check_orientation`, `tracker.select_roi` |
| `_on_recalibrate` | Kalibrasyonu Sıfırla butonu | Takibi durdurur, merkez/oran/hedef sıfırlar, profil kaydeder, adım 2'ye döner | `_joystick_center`, `_left_joystick_center`, `*_ratio`, `_follow_distance_pct`, `_step` | `tracker.clear_target` |
| `_on_flight_mode_changed` | Follow/Circle/Manual seçimi | Takibi durdurur, DualSense yoksa uyarı verir, sol merkez eksikse adım 2'ye döner | `_flight_mode`, `_step` | `pd.set_mode`, `dualsense.is_connected` |
| `_on_orbit_params_changed` | Yörünge yönü / hız kaydırıcısı | PD yörünge parametrelerini günceller | — | `pd.set_orbit_direction`, `pd.set_orbit_speed` |
| `_on_flight_profile_changed` | Sinematik/Dengeli/Dinamik seçimi | Preset tablosundan PD ve EMA kazançlarını uygular, profil kaydeder | `_flight_profile` | `pd.set_expo_factor`, `pd.set_slew_rate`, `pd.set_jerk_scale`, `tracker.set_ema_alphas` |
| `_on_follow_distance_changed` | Takip Mesafesi kaydırıcısı (`-50..+50`) | Göreli takip mesafe oranını günceller | `_follow_distance_pct` | `tracker.set_relative_distance_offset` |
| `_on_max_speed_changed` | Maksimum Hız kaydırıcısı (`20..100`) | Safe mode tavanına sıkıştırır, PD hız limitini günceller, profil kaydeder | `_max_speed_pct` | `pd.set_speed_limit` |
| `_on_rth_enabled_changed` | (Kapsam dışı / RTH) | Config ve profili günceller | `_rth_enabled` | — |
| `_on_pilot_capture_mode_changed` | (Kapsam dışı / Pilot) | Pilot yakalama modunu açar/kapatır | `_pilot_capture_mode` | `tracker.set_pilot_capture_mode` |
| `_on_pilot_save_requested` | (Kapsam dışı / Pilot) | Pilot profilini kilitler | `_pilot_capture_mode` | `tracker.capture_pilot_profile`, `tracker.set_pilot_capture_mode` |
| `_on_pilot_reset_requested` | (Kapsam dışı / Pilot) | Pilot profilini temizler | — | `tracker.clear_pilot_profile` |
| `_toggle_tracking` | Takibi Başlat/Durdur butonu veya Space | Adım 4, mod != MANUAL ve hedef varsa `_set_tracking` çağırır | `_is_tracking` | — |
| `_set_tracking` | `_toggle_tracking` / güvenlik olayları | Başlatırken estop kilidini açar, PD sıfırlar, kara kutu oturumu başlatır; durdururken ADB dokunuşu bırakır, kara kutuyu asenkron kapatır | `_is_tracking`, `_yaw_search_active`, `_was_coasting`, `_last_track_seq`, `_last_inf_frame_ts`, `_ego_motion_ema_px`, `_prev_cmd_tuple` | `adb.clear_estop_latch`, `adb.release_touch`, `dualsense.set_autonomous_active`, `health.mark_frame_received`, `pd.reset`, `tracker.set_yaw_search_active`, `tracker.set_ego_motion_px`, `blackbox.start_session`, `blackbox.stop_session` |
| `_on_watchdog_triggered` | Watchdog sinyali | Acil takibi durdurur ve kritik katman gösterir | `_is_tracking` | `adb.release_touch` |
| `_toggle_rth` | (Kapsam dışı / RTH) | RTH başlatır/durdurur | `_rth_active` | `rth_controller.*` |
| `_on_rth_stick_override` | (Kapsam dışı / RTH) | RTH durdurup MANUAL moda geçer | `_rth_active`, `_flight_mode` | — |
| `_on_dualsense_disconnected` | DualSense kopma olayı | Acil takibi durdurur, kritik uyarı verir | `_is_tracking` | `adb.release_touch` |
| `_on_dualsense_manual_sticks` | DualSense manuel çubuk aktifken | Demo değilse kare sınırına sıkıştırıp tek/çift dokunuş gönderir | — | `adb.send_dual_touch`, `adb.send_touch_move`, `adb.release_touch` |
| `_on_dualsense_override` | Sağ çubuk müdahalesi | Kara kutuya `PILOT_OVERRIDE` yazar, takibi durdurup `MANUAL` moda geçer | `_is_tracking`, `_flight_mode` | `blackbox.trigger_incident`, `adb.release_touch` |
| `_on_target_lost` | 1.2 sn hedef kaybı (yaw search yoksa/biterse) | Takibi durdurur, hedefi temizler, adım 3'e döner | `_is_tracking`, `_yaw_search_active`, `_follow_distance_pct`, `_step` | `adb.release_touch`, `pd.reset`, `tracker.clear_target` |
| `_on_freeze_alert` | Kare donma uyarısı | Takibi durdurur ve kritik katman gösterir | `_is_tracking` | `adb.release_touch` |
| `_on_thread_error` | Arka plan thread istisnası | Takibi durdurur ve kritik uyarı gösterir | `_is_tracking` | `adb.release_touch` |

---

## 3. Mimari ve Thread Modeli

```
[Ana Thread: FlightEngine] <--- (komut kuyruğu + acil bayrak) --- [Arka Plan Thread: uvicorn + FastAPI]
   |   (DualSense/SDL2 ana thread zorunluluğu)                        |   ├── HTTP: /, /static, /api/*
   |-- CaptureWorkerThread                                            |   ├── WS: /ws (20 Hz state + anlık event/ack)
   |-- InferenceWorkerThread (sağlamlaştırılmış try/except)           |   └── MJPEG: /video (en yeni kare)
   |-- HealthPollThread                                               v
   |-- WatchdogThread (0.30 sn nabız kontrolü)                [Chrome --app=http://127.0.0.1:PORT/?token=...]
   +-- PreviewEncoderThread (~640px, 15-20 FPS, q=70)
```

- **Tek Yazar İlkesi:** Sunucu thread'i motor alanlarını asla doğrudan yazmaz. Tüm komutlar `queue.Queue` (veya kilitli deque) ile gönderilir; `FlightEngine` her tick başında boşaltır. `emergency_stop` kuyruğu beklemez: `threading.Event` acil bayrağını set eder, motor bir sonraki tick'in en başında diğer tüm işlemlerden önce `adb.release_touch(emergency=True)` çalıştırır.
- **Zamanlama:** Sabit periyot (`config.ui_timer_interval_ms = 16` ms), gerçek `dt` ölçümü, Windows'ta `timeBeginPeriod(1)` + `sleep` + kısa spin (p50/p99 `dt` jitter `/api/diag` üzerinden raporlanır).

---

## 4. Komut Tablosu ve `ack` Reason Kodları

Her komut `{"t":"cmd","id":N,"name":"...","args":{...}}` biçimindedir. Aynı `id` ikinci kez gelirse tekrar işlenmez (`reason: "duplicate_id"`).

| Komut | Argümanlar | Motor Ön Koşulları | Başarılı / Red `ack` Reason Kodları |
|---|---|---|---|
| `toggle_tracking` | `{}` | Başlatmada: `step == 4`, `mode != "MANUAL"`, `models_ready`, taze kare (`not last_frame_is_stale`), kritik uyarı yok (`critical_overlay == ""`), `locked_track_id is not None`. Başlarken `adb.clear_estop_latch()` çağrılır. | `ok`, `invalid_step`, `manual_mode_blocked`, `models_not_ready`, `stale_frame`, `critical_alert_active`, `no_locked_target` |
| `set_flight_mode` | `{"mode": "FOLLOW\|CIRCLE\|MANUAL"}` | Geçerli mod adı | `ok`, `invalid_args` |
| `set_flight_profile` | `{"profile": "CINEMATIC\|BALANCED\|DYNAMIC"}` | Geçerli profil adı | `ok`, `invalid_args` |
| `set_follow_distance` | `{"offset": int}` | `[-50, 50]` aralığı | `ok`, `invalid_args` |
| `set_max_speed` | `{"pct": int}` | `[20, 100]` aralığı (`safe_mode` açıkken tavan uygulanır) | `ok`, `clamped_to_safe_mode`, `invalid_args` |
| `set_orbit_params` | `{"direction": -1\|1, "speed_pct": float}` | `direction in (-1, 1)`, `speed_pct` `[orbit_min_speed_pct, orbit_max_speed_pct]` aralığında | `ok`, `invalid_args` |
| `set_joystick_radius` | `{"side": "LEFT\|RIGHT", "radius_px": int}` | `LEFT` için `demo_mode or supports_dual_touch`; değer `[min_joystick_radius_px, max_joystick_radius_px_limit]` aralığına sıkıştırılır | `ok`, `clamped`, `left_joystick_disabled`, `invalid_args` |
| `calibrate_side` | `{"side": "LEFT\|RIGHT\|"}` | `LEFT` için `demo_mode or supports_dual_touch` | `ok`, `left_joystick_disabled`, `invalid_args` |
| `canvas_click` | `{"fx": float, "fy": float, "fw": int, "fh": int}` | `fw > 0, fh > 0`, yatay kare, sınır içi | `ok`, `portrait_rejected`, `invalid_joystick_zone`, `invalid_args` |
| `roi_select` | `{"x1": float, "y1": float, "x2": float, "y2": float, "fw": int, "fh": int}` | `fw > 0, fh > 0`, yatay kare, kare uzayında `abs(x2-x1) >= 20` ve `abs(y2-y1) >= 20` | `ok`, `roi_too_small`, `portrait_rejected`, `invalid_args` |
| `recalibrate` | `{}` | Her zaman geçerli | `ok` |
| `emergency_stop` | `{}` | Acil bayrağı anında set edilir (hız sınırından muaf) | `ok` |
| `apply_settings` | `{"values": {...}}` | Şema ile atomik doğrulama (biri geçersizse hiçbiri uygulanmaz, alan bazında hata döner; `key_emergency_stop` boş bırakılamaz) | `ok`, `validation_failed` |
| `reset_settings_defaults` | `{}` | `AppConfig` varsayılanlarına döner | `ok` |
| `demo_start` | `{"filename": str}` | Yalnızca `.web_uploads/` içindeki doğrulanmış dosya | `ok`, `invalid_file`, `path_rejected` |
| `demo_stop` | `{}` | Demo modu açıksa kapatır | `ok` |
| `blackbox_bookmark` | `{}` | `blackbox.is_active` | `ok`, `blackbox_inactive` |
| `shutdown` | `{}` | Güvenli kapanış sırasını başlatır | `ok` |

Diğer genel ack reason kodları: `read_only`, `rate_limited`, `unknown_command`, `duplicate_id`, `invalid_json`.

---

## 5. State Snapshot Alanları ve WebSocket Protokolü

- **Zorunlu zarf:** `schema_version: 1`, `seq: int`, `ts: float`.
- **Snapshot alanları:** `step`, `step_text`, `flight_mode`, `flight_profile`, `flight_profile_desc`, `tracking_active`, `yaw_search_active`, `estop_latched`, `follow_distance`, `max_speed`, `safe_mode`, `orbit` (`direction`, `speed_pct`, `min_pct`, `max_pct`), `calibrating_side`, `joystick` (`right`, `left`, `ghost_right`, `ghost_left`, `min_radius_px`, `max_radius_px`), `frame_w`, `frame_h`, `frame_seq`, `frame_age_ms`, `demo_mode`, `status` (`phone_ok`, `ds_ok`, `landscape_ok`, `compute_device`, `dual_touch`), `alert` (`severity`, `title`, `instruction`), `critical_overlay`, `models_ready`, `model_load_error`, `fps`, `inference_ms`, `dropped_frames`, `track_state`, `detections` (`track_id`, `cls_id`, `label`, `conf`, `bbox`), `locked_target_id`, `coasting_point`, `blur_score`, `pd` (`right_xy`, `left_xy`, `err_x`, `saturated_axes`), `dualsense` (`lx`, `ly`, `rx`, `ry`, `active`, `connected`), `manual_active`, `adb` (`packet_sent`, `write_ms`), `blackbox` (`active`, `bookmark_count`), `link` (`controller_connected`, `controller_active`), `rth` (`{}`).

**WS Mesaj Örnekleri:**
- Sunucu → İstemci (20 Hz): `{"t":"state","schema_version":1,"seq":42,"d":{...}}`
- Sunucu → İstemci (anlık ≤50 ms): `{"t":"event","schema_version":1,"seq":43,"kind":"critical","d":{"title":"HOVER","instruction":"..."}}`
- Sunucu → İstemci: `{"t":"ack","schema_version":1,"id":7,"ok":true,"reason":"ok","d":{}}`
- İstemci → Sunucu (500 ms'de bir): `{"t":"ping","n":12}` → Sunucu: `{"t":"pong","n":12}`

---

## 6. Güvenlik Modeli ve Kopma Durum Makinesi
- **Bağlantı:** Yalnızca `127.0.0.1` (random boş port). Açılışta `secrets.token_urlsafe(32)` üretilir, Chrome `--app=http://127.0.0.1:PORT/?token=...` ile açılır. Sunucu token'ı doğrulayıp `HttpOnly; SameSite=Strict` çerez set eder ve `/` adresine `302` yönlendirir. Token loglanmaz.
- **Başlık ve yetki kontrolleri:** `/ws`, `/video`, `/api`, `/static` çerezsiz reddedilir (`401`/`403`). WS el sıkışmasında `Origin` ve `Host` yalnızca `http://127.0.0.1:PORT` veya `http://localhost:PORT`. CORS kapalı. Sıkı CSP (`default-src 'self'; img-src 'self' data: blob:; connect-src 'self' ws://127.0.0.1:PORT ws://localhost:PORT`), `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`.
- **Tek kontrolcü ve sınırlar:** İlk geçerli WS kontrolcüdür; sonraki sekmeler salt-okunur (`read_only`), kontrolcü düşünce otomatik devredilmez. Komut hız sınırı `50/sn` (`emergency_stop` muaf), WS mesaj boyutu `64 KB`.
- **Kopma Durum Makinesi:** Sunucu sabiti `CONTROLLER_DISCONNECT_TIMEOUT_SEC = 1.5`. Kontrolcüden `1.5 sn` hiç mesaj (`ping` dahil) gelmezse:
  - Otonomi (`tracking_active`) aktifse → motor `_set_tracking(False, emergency=True)` çalıştırır + `critical` olayı: `"Arayüz bağlantısı koptu. Dron sabitlendi (HOVER)."`
  - Otonomi aktif değilse → yalnızca `link.controller_connected = False` olur.
  - DualSense `MANUAL` uçuş bundan etkilenmez.
  - Kontrolcü yeniden bağlanınca güncel snapshot + `"Bağlantı yeniden kuruldu. Takip kapalı."` olayı gönderilir; takip kendiliğinden başlamaz.

---

## 7. Test Planı, Riskler ve Açık Sorular
- **Test planı:**
  - Mevcut **102 test** (`tests/test_core.py`) her fazda korunur ve geçer.
  - Faz 1: `tests/test_engine.py` (adım makinesi, presetler, safe mode, yarıçap sıkıştırma, ROI <20 px, hedef kaybı, kare donması, watchdog 0.3s, estop kilidi, çift dokunuş düşmesi, id tekilleştirme, şema anahtar eşitliği, profil okuma/yazma).
  - Faz 2: `tests/test_server.py` (token/çerez/Origin/Host/CSP, tek kontrolcü, hız/boyut sınırı, 1.5 sn kopma→hover süre ölçümü, yavaş istemci state düşürme, upload doğrulama, `/health`).
  - Faz 3: `DirectStreamSource` / `WgcSource` birim testleri + gerçek cihazla canlı akış testi.
  - Faz 6: `web/selftest.html` (Chrome öz-test: `geom.js`, `keymap.js`, klavye yöneticisi), Playwright (onaylanırsa), CPU/dt/inference karşılaştırma ölçümü.
- **Riskler:**
  - Chrome `--app` modunda `Ctrl+W` / `Alt+F4` tarayıcıyı kapatabilir; 1.5 sn kopma→hover kuralı ile karşılanır.
  - Tek ekranda Chrome penceresi `scrcpy` penceresini örtebilir (Faz 3'te doğrudan akış / WGC ile çözülecek).
  - Geliştirme ortamı Linux olduğu için Windows (`PrintWindow`, `timeBeginPeriod(1)`, `GetGuiResources`) ve macOS (`Quartz`, `.app` Chrome yolu) yolları kodlanıp birim testlerle sınanacak, gerçek donanım doğrulaması kullanıcı tarafından yapılacaktır.
- **Açık sorular ve Son Durum (Faz 0–7 Tamamlandı):**
  1. `requirements-web.txt`: `fastapi>=0.110.0`, `uvicorn>=0.27.0`, `av>=12.0.0` (Seçenek A1 onaylandı; Playwright yerine `web/selftest.html` + manuel kontrol listesi kullanıldı).
  2. `.gitignore`: `.web_profile/`, `.web_uploads/` ve ortak tek kilit dosyası `.neo_autonomy.lock` eklendi.
  3. Gerçek donanım doğrulaması (Windows + Nothing Phone 3, `scrcpy 5.0.1`, `adb 37.0.1`):
     - `DirectStreamSource` (PyAV) doğrudan açıldı: **61.1 FPS**, **Kare Yaşı 5 ms**, **WS 6 ms**, **YOLOv8 Algılama 13 ms**, 2-parmak dokunma köprüsü aktif.
     - Eski arayüz (`ui/`, `main.py`) yerinde ve çalışır durumda korundu.
