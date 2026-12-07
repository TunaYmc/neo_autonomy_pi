"""Settings schema extracted from ui/settings_dialog.py without importing Qt."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple

from config import AppConfig

# Field definitions matching ui/settings_dialog.py and MainWindow._collect_settings_dict.
# RTH/pilot fields are marked hidden=True so they stay out of the Web UI while
# preserving full calibration_profile.json compatibility.
SETTINGS_SCHEMA: List[Dict[str, Any]] = [
    # --- Tab: Uçuş & Kontrol ---
    {
        "key": "safe_mode_enabled",
        "tab": "Uçuş & Kontrol",
        "type": "bool",
        "title": "Safe Mode (Güvenli Mod)",
        "desc": "Açıkken hız tavanını %50'de tutar; tırmanış, yaklaşma ve agresif modları kilitler.",
        "hidden": False,
    },
    {
        "key": "safe_mode_speed_limit",
        "tab": "Uçuş & Kontrol",
        "type": "double",
        "title": "Safe Mode Hız Limiti",
        "desc": "Safe Mode açıkken uygulanacak maksimum hız oranı (0.20 = %20, 1.00 = %100).",
        "min": 0.2,
        "max": 1.0,
        "step": 0.05,
        "decimals": 2,
        "hidden": False,
    },
    {
        "key": "ego_comp_enabled",
        "tab": "Uçuş & Kontrol",
        "type": "bool",
        "title": "Ego-Motion Ön Beslemesi",
        "desc": "Drone kendi etrafında dönerken kamera kaymasını Kalman arama penceresine önceden ekler.",
        "hidden": False,
    },
    {
        "key": "ego_yaw_px_per_unit",
        "tab": "Uçuş & Kontrol",
        "type": "double",
        "title": "Ego Yaw Piksel Kazancı",
        "desc": "Yaw dönüş hızına karşılık beklenen yatay piksel kayması (saha testinde kalibre edilir).",
        "min": 50.0,
        "max": 600.0,
        "step": 10.0,
        "decimals": 1,
        "hidden": False,
    },
    {
        "key": "coast_soft_taper_enabled",
        "tab": "Uçuş & Kontrol",
        "type": "bool",
        "title": "Yumuşak Coast Sönümleme",
        "desc": "Hedef kaybolunca aniden durmak yerine 0.5 sn içinde yavaşlayarak durur (Safe Mode kapalıysa).",
        "hidden": False,
    },
    {
        "key": "yaw_search_enabled",
        "tab": "Uçuş & Kontrol",
        "type": "bool",
        "title": "Yerinde Kamera Taraması (Yaw Search)",
        "desc": "Hedef 1.2 sn bulunamazsa olduğu yerde dönerek hedefi arar (Safe Mode kapalı + Çift Joy.).",
        "hidden": False,
    },
    {
        "key": "yaw_search_duration_sec",
        "tab": "Uçuş & Kontrol",
        "type": "double",
        "title": "Yaw Arama Süresi (sn)",
        "desc": "Yerinde kamera aramasının maksimum süreceği süre.",
        "min": 0.4,
        "max": 5.0,
        "step": 0.1,
        "decimals": 2,
        "hidden": False,
    },
    {
        "key": "yaw_search_speed_pct",
        "tab": "Uçuş & Kontrol",
        "type": "double",
        "title": "Yaw Arama Hızı",
        "desc": "Yerinde arama yaparken sol çubuğun dönüş hızı oranı.",
        "min": 0.05,
        "max": 0.5,
        "step": 0.02,
        "decimals": 2,
        "hidden": False,
    },
    {
        "key": "orbit_auto_lead_framing",
        "tab": "Uçuş & Kontrol",
        "type": "bool",
        "title": "Yörünge 1/3 Kadraj Boşluğu",
        "desc": "Circle modunda hedefi ortalamak yerine hareket yönünün önüne sinematik boşluk bırakır.",
        "hidden": False,
    },
    {
        "key": "circle_feedforward_yaw_gain",
        "tab": "Uçuş & Kontrol",
        "type": "double",
        "title": "Circle Yaw İleri Besleme Kazancı",
        "desc": "Yörünge dönüşünde roll hızına bağlı yaw ileri besleme çarpanı (varsayılan: 0.22).",
        "min": 0.1,
        "max": 2.0,
        "step": 0.02,
        "decimals": 2,
        "hidden": False,
    },
    {
        "key": "min_effective_stick",
        "tab": "Uçuş & Kontrol",
        "type": "double",
        "title": "DJI Fly Deadzone Telafisi",
        "desc": "Gürültü bandı (0.035) üzerindeki komutlarda yumuşak deadzone telafisi tabanı (0.15 = %15).",
        "min": 0.0,
        "max": 0.45,
        "step": 0.01,
        "decimals": 2,
        "hidden": False,
    },
    {
        "key": "framing_offset_x_ratio",
        "tab": "Uçuş & Kontrol",
        "type": "double",
        "title": "Yatay Kadraj Ofseti",
        "desc": "Hedefi ekran merkezinden yatay olarak kaydırma oranı (-0.30 sol .. +0.30 sağ).",
        "min": -0.3,
        "max": 0.3,
        "step": 0.02,
        "decimals": 2,
        "hidden": False,
    },
    {
        "key": "framing_offset_y_ratio",
        "tab": "Uçuş & Kontrol",
        "type": "double",
        "title": "Dikey Kadraj Ofseti",
        "desc": "Hedefi ekran merkezinden dikey olarak kaydırma oranı (-0.30 yukarı .. +0.30 aşağı).",
        "min": -0.3,
        "max": 0.3,
        "step": 0.02,
        "decimals": 2,
        "hidden": False,
    },
    {
        "key": "target_lost_timeout_sec",
        "tab": "Uçuş & Kontrol",
        "type": "double",
        "title": "Hedef Kayıp Süresi (sn)",
        "desc": "Hedef kayboldu sayılmadan önce Kalman/görsel takip bekleme süresi.",
        "min": 0.4,
        "max": 3.0,
        "step": 0.1,
        "decimals": 2,
        "hidden": False,
    },
    {
        "key": "deadzone_x_px",
        "tab": "Uçuş & Kontrol",
        "type": "double",
        "title": "Yatay Ölü Bant (px)",
        "desc": "Merkezdeki küçük piksel titremelerini yok sayan yatay tolerans.",
        "min": 0.0,
        "max": 60.0,
        "step": 2.0,
        "decimals": 1,
        "hidden": False,
    },
    {
        "key": "deadzone_area_ratio",
        "tab": "Uçuş & Kontrol",
        "type": "double",
        "title": "Mesafe Ölü Bandı Oranı",
        "desc": "Takip mesafesindeki küçük boyut değişimlerini yok sayma oranı.",
        "min": 0.02,
        "max": 0.4,
        "step": 0.01,
        "decimals": 2,
        "hidden": False,
    },
    {
        "key": "blackbox_enabled",
        "tab": "Uçuş & Kontrol",
        "type": "bool",
        "title": "Kara Kutu Kaydı (BlackBox)",
        "desc": "Uçuş telemetrisini, olay karelerini ve raporu logs/ klasörüne kaydeder.",
        "hidden": False,
    },
    # --- Tab: Hibrit RTH ---
    {"key": "rth_enabled", "tab": "Hibrit RTH", "type": "bool", "title": "Hibrit RTH Aktif", "desc": "Pilotu görsel olarak bulup yanında durma (RTH) özelliğini etkinleştirir.", "hidden": False},
    {"key": "rth_climb_enabled", "tab": "Hibrit RTH", "type": "bool", "title": "Güvenli Tırmanış (CLIMB_SAFE)", "desc": "RTH başlarken engellerden uzaklaşmak için kısa süre yükselir (Safe Mode kapalıysa).", "hidden": False},
    {"key": "rth_climb_duration_sec", "tab": "Hibrit RTH", "type": "double", "title": "Tırmanış Süresi (sn)", "desc": "RTH başında yukarı yükselme süresi.", "min": 0.3, "max": 3.0, "step": 0.1, "decimals": 2, "hidden": False},
    {"key": "rth_climb_throttle_pct", "tab": "Hibrit RTH", "type": "double", "title": "Tırmanış Gaz Gücü", "desc": "RTH tırmanışında uygulanacak yukarı gaz oranı.", "min": 0.1, "max": 0.5, "step": 0.02, "decimals": 2, "hidden": False},
    {"key": "rth_approach_enabled", "tab": "Hibrit RTH", "type": "bool", "title": "Görsel Yaklaşma (VISUAL_APPROACH)", "desc": "Pilot el kaldırmayla onaylanınca düşük hızda yanına doğru yaklaşır (Safe Mode kapalıysa).", "hidden": False},
    {"key": "rth_approach_speed_pct", "tab": "Hibrit RTH", "type": "double", "title": "Yaklaşma İleri Hızı", "desc": "Pilota doğru yaklaşırken uygulanacak düşük ileri uçuş hızı oranı.", "min": 0.05, "max": 0.35, "step": 0.02, "decimals": 2, "hidden": False},
    {"key": "rth_stop_height_ratio", "tab": "Hibrit RTH", "type": "double", "title": "Durma Boy Oranı", "desc": "Kayıtlı pilot boyunun kaç katına ulaşınca duracağını belirler.", "min": 0.4, "max": 1.2, "step": 0.05, "decimals": 2, "hidden": False},
    {"key": "rth_max_person_height_frame_ratio", "tab": "Hibrit RTH", "type": "double", "title": "Maksimum Ekran Boy Oranı", "desc": "Pilot ekran yüksekliğinin bu oranını geçerse güvenlik için yaklaşmayı durdurur.", "min": 0.25, "max": 0.85, "step": 0.05, "decimals": 2, "hidden": False},
    {"key": "rth_approach_lost_max_frames", "tab": "Hibrit RTH", "type": "int", "title": "Yaklaşma Kayıp Kare Eşiği", "desc": "Yaklaşırken kaç ardışık kare pilot görülmezse anında duracağını belirler.", "min": 1, "max": 20, "hidden": False},
    {"key": "rth_step_scan_steps", "tab": "Hibrit RTH", "type": "int", "title": "Tarama Adım Sayısı", "desc": "Yerinde 360° taramanın kaç dön-dur adımında yapılacağı.", "min": 1, "max": 24, "hidden": False},
    {"key": "rth_step_scan_turn_sec", "tab": "Hibrit RTH", "type": "double", "title": "Adım Dönüş Süresi (sn)", "desc": "Her tarama adımında kameranın dönme süresi.", "min": 0.2, "max": 2.0, "step": 0.05, "decimals": 2, "hidden": False},
    {"key": "rth_step_scan_dwell_sec", "tab": "Hibrit RTH", "type": "double", "title": "Adım Bekleme Süresi (sn)", "desc": "Her dönüşten sonra sabit durup pilotu arama süresi.", "min": 0.3, "max": 3.0, "step": 0.05, "decimals": 2, "hidden": False},
    {"key": "rth_step_scan_yaw_pct", "tab": "Hibrit RTH", "type": "double", "title": "Tarama Dönüş Hızı", "desc": "Adımlı tarama sırasındaki yaw dönüş hızı oranı.", "min": 0.1, "max": 0.5, "step": 0.02, "decimals": 2, "hidden": False},
    {"key": "rth_scan_direction", "tab": "Hibrit RTH", "type": "combo", "title": "Tarama Yönü", "desc": "RTH taramasında kameranın döneceği yön.", "options": [{"label": "Sağa (+1)", "value": 1}, {"label": "Sola (-1)", "value": -1}], "hidden": False},
    {"key": "rth_wrist_hold_sec", "tab": "Hibrit RTH", "type": "double", "title": "El Kaldırma Onay Süresi (sn)", "desc": "Pilotun iki elini omuz üstünde tutması gereken kesintisiz onay süresi.", "min": 0.2, "max": 2.0, "step": 0.05, "decimals": 2, "hidden": False},
    {"key": "rth_max_total_duration_sec", "tab": "Hibrit RTH", "type": "double", "title": "RTH Maksimum Süre (sn)", "desc": "RTH toplam süresi bu sınırı aşarsa güvenlik için havada durur.", "min": 10.0, "max": 90.0, "step": 2.0, "decimals": 1, "hidden": False},
    {"key": "pilot_home_hsv_min_corr", "tab": "Hibrit RTH", "type": "double", "title": "Pilot Renk Eşleşme Eşiği", "desc": "Kayıtlı pilot kıyafet rengi benzerlik eşiği (yüksek = daha katı).", "min": 0.2, "max": 0.9, "step": 0.05, "decimals": 2, "hidden": False},
    {"key": "pilot_aspect_tolerance", "tab": "Hibrit RTH", "type": "double", "title": "Pilot En-Boy Oranı Toleransı", "desc": "Aday kutusunun en-boy oranı farkı için izin verilen tolerans.", "min": 0.1, "max": 0.8, "step": 0.05, "decimals": 2, "hidden": False},
    {"key": "pilot_max_capture_height_ratio", "tab": "Hibrit RTH", "type": "combo", "title": "Pilot Tanıma Uzaklığı", "desc": "Dronun seni kaydedebilmesi için ne kadar uzakta durman gerektiğini belirler.", "options": [{"label": "Dış Mekan — Normal Mesafe (Önerilen)", "value": 0.65}, {"label": "Ev İçi — Yakın Mesafe Testi", "value": 0.85}], "hidden": False},
    # --- Tab: Güvenlik & Tuşlar ---
    {
        "key": "ui_watchdog_timeout_sec",
        "tab": "Güvenlik & Tuşlar",
        "type": "double",
        "title": "UI Watchdog Süresi (sn)",
        "desc": "Arayüz bu süreden uzun donarsa sanal joystick'leri otomatik bırakır.",
        "min": 0.15,
        "max": 1.0,
        "step": 0.05,
        "decimals": 2,
        "hidden": False,
    },
    {
        "key": "frame_freeze_timeout_sec",
        "tab": "Güvenlik & Tuşlar",
        "type": "double",
        "title": "Görüntü Donma Süresi (sn)",
        "desc": "Video akışı bu süre boyunca donarsa otonomiyi durdurur.",
        "min": 0.2,
        "max": 2.0,
        "step": 0.05,
        "decimals": 2,
        "hidden": False,
    },
    {
        "key": "phone_battery_critical_pct",
        "tab": "Güvenlik & Tuşlar",
        "type": "int",
        "title": "Kritik Telefon Bataryası (%)",
        "desc": "Uçuşta telefon şarjı bu değerin altına inerse acil durdurma yapar.",
        "min": 5,
        "max": 30,
        "hidden": False,
    },
    {
        "key": "low_battery_pct",
        "tab": "Güvenlik & Tuşlar",
        "type": "int",
        "title": "Düşük Telefon Bataryası Uyarısı (%)",
        "desc": "Telefon şarjı bu değerin altına inerse uyarı gösterir.",
        "min": 10,
        "max": 50,
        "hidden": False,
    },
    {
        "key": "dualsense_deadzone",
        "tab": "Güvenlik & Tuşlar",
        "type": "double",
        "title": "DualSense Sağ Çubuk Ölü Bandı",
        "desc": "Sağ çubuğa bu eşiğin üzerinde dokununca otonomi iptal edilip kontrol size geçer.",
        "min": 0.02,
        "max": 0.35,
        "step": 0.02,
        "decimals": 2,
        "hidden": False,
    },
    {
        "key": "dualsense_rth_hold_sec",
        "tab": "Güvenlik & Tuşlar",
        "type": "double",
        "title": "DualSense RTH Basılı Tutma (sn)",
        "desc": "DualSense RTH tuşuna basılı tutmanız gereken süre.",
        "min": 0.2,
        "max": 2.0,
        "step": 0.05,
        "decimals": 2,
        "hidden": False,
    },
    {
        "key": "dualsense_bookmark_debounce_sec",
        "tab": "Güvenlik & Tuşlar",
        "type": "double",
        "title": "Kara Kutu Yer İmi Beklemesi (sn)",
        "desc": "Kara kutu tuşuna art arda basılmasını engelleyen bekleme süresi.",
        "min": 0.1,
        "max": 2.0,
        "step": 0.1,
        "decimals": 2,
        "hidden": False,
    },
    {
        "key": "key_toggle_tracking",
        "tab": "Güvenlik & Tuşlar",
        "type": "key",
        "title": "Klavye: Takip Başlat / Durdur",
        "desc": "Otonom takibi başlatmak veya durdurmak için klavye tuşu.",
        "hidden": False,
    },
    {
        "key": "key_emergency_stop",
        "tab": "Güvenlik & Tuşlar",
        "type": "key",
        "title": "Klavye: Acil Durdur / Hover",
        "desc": "Her yerden anında acil durdurma (HOVER) tetikleyen klavye tuşu.",
        "hidden": False,
    },
    {
        "key": "key_blackbox_bookmark",
        "tab": "Güvenlik & Tuşlar",
        "type": "key",
        "title": "Klavye: Kara Kutu Yer İmi",
        "desc": "Son 10 sn + sonraki 2 sn'yi incidents/ klasörüne işaretleyen klavye tuşu.",
        "hidden": False,
    },
    {
        "key": "key_rth_toggle",
        "tab": "Güvenlik & Tuşlar",
        "type": "key",
        "title": "Klavye: Hibrit RTH Başlat / İptal",
        "desc": "DualSense olmadan bilgisayardan Hibrit RTH başlatıp iptal eden klavye tuşu.",
        "hidden": False,
    },
    {
        "key": "dualsense_estop_button",
        "tab": "Güvenlik & Tuşlar",
        "type": "int",
        "title": "DualSense: Acil Durdur / RTH İptal (İndeks)",
        "desc": "SDL2 tuş indeksi (varsayılan 1 = Circle/B). RTH'de kilitsiz iptal, takipte acil durdur.",
        "min": 0,
        "max": 15,
        "hidden": False,
    },
    {
        "key": "dualsense_pilot_save_button",
        "tab": "Güvenlik & Tuşlar",
        "type": "int",
        "title": "DualSense: Pilot Kaydet (İndeks)",
        "desc": "SDL2 tuş indeksi (varsayılan 2 = Square/X). Seçili pilot adayını HOME LOCKED yapar.",
        "min": 0,
        "max": 15,
        "hidden": False,
    },
    {
        "key": "dualsense_triangle_button",
        "tab": "Güvenlik & Tuşlar",
        "type": "int",
        "title": "DualSense: Kara Kutu Yer İmi (İndeks)",
        "desc": "SDL2 tuş indeksi (varsayılan 3 = Triangle/Y). Olay kaydı (bookmark) işaretler.",
        "min": 0,
        "max": 15,
        "hidden": False,
    },
    {
        "key": "dualsense_rth_button",
        "tab": "Güvenlik & Tuşlar",
        "type": "int",
        "title": "DualSense: Hibrit RTH Başlat / İptal (İndeks)",
        "desc": "SDL2 tuş indeksi (varsayılan 9 = L1). Basılı tutarak RTH başlatır veya iptal eder.",
        "min": 0,
        "max": 15,
        "hidden": False,
    },
]

SCHEMA_BY_KEY: Dict[str, Dict[str, Any]] = {item["key"]: item for item in SETTINGS_SCHEMA}
SETTINGS_KEYS: Tuple[str, ...] = tuple(item["key"] for item in SETTINGS_SCHEMA)


def get_default_settings_dict(config: Optional[AppConfig] = None) -> Dict[str, Any]:
    """Return default settings values matching MainWindow._collect_settings_dict keys."""
    cfg = config or AppConfig()
    raw = asdict(cfg)
    out: Dict[str, Any] = {}
    for key in SETTINGS_KEYS:
        if key == "safe_mode_enabled":
            out[key] = bool(cfg.safe_mode_enabled_default)
        else:
            out[key] = raw[key]
    return out


def validate_settings_dict(
    vals: Dict[str, Any],
) -> Tuple[bool, Dict[str, Any], Dict[str, str]]:
    """Atomically validate a partial or full settings dict against SETTINGS_SCHEMA."""
    if not isinstance(vals, dict):
        return (False, {}, {"_root": "Ayarlar nesne (dict) olmalıdır."})

    cleaned: Dict[str, Any] = {}
    errors: Dict[str, str] = {}

    for key, val in vals.items():
        spec = SCHEMA_BY_KEY.get(key)
        if spec is None:
            errors[key] = "Bilinmeyen ayar anahtarı."
            continue
        ftype = spec["type"]
        if ftype == "bool":
            if isinstance(val, bool):
                cleaned[key] = val
            else:
                errors[key] = "Boolean (true/false) değer bekleniyor."
        elif ftype == "int":
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                errors[key] = "Tam sayı bekleniyor."
                continue
            iv = int(val)
            if float(val) != float(iv):
                errors[key] = "Tam sayı bekleniyor."
                continue
            lo, hi = int(spec["min"]), int(spec["max"])
            if iv < lo or iv > hi:
                errors[key] = f"Değer {lo}..{hi} aralığında olmalıdır."
                continue
            cleaned[key] = iv
        elif ftype == "double":
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                errors[key] = "Sayısal değer bekleniyor."
                continue
            fv = float(val)
            lo, hi = float(spec["min"]), float(spec["max"])
            if fv < lo or fv > hi:
                errors[key] = f"Değer {lo}..{hi} aralığında olmalıdır."
                continue
            cleaned[key] = fv
        elif ftype == "combo":
            allowed = [opt["value"] for opt in spec["options"]]
            matched = None
            for opt_val in allowed:
                if val == opt_val:
                    matched = opt_val
                    break
            if matched is None:
                errors[key] = f"Geçersiz seçenek: {val}"
                continue
            cleaned[key] = matched
        elif ftype == "key":
            s = str(val).strip() if val is not None else ""
            if key == "key_emergency_stop" and not s:
                errors[key] = "Acil durdurma tuşu boş bırakılamaz."
                continue
            if not s:
                errors[key] = "Tuş adı boş olamaz."
                continue
            cleaned[key] = s

    if errors:
        return (False, {}, errors)
    return (True, cleaned, {})
