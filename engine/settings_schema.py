"""Settings schema extracted from ui/settings_dialog.py without importing Qt."""

from __future__ import annotations

from dataclasses import asdict
import math
from typing import Any, Dict, List, Optional, Tuple

from config import AppConfig

# Field definitions matching ui/settings_dialog.py and MainWindow._collect_settings_dict.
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
        "key": "dualsense_estop_button",
        "tab": "Güvenlik & Tuşlar",
        "type": "int",
        "title": "DualSense: Acil Durdur (İndeks)",
        "desc": "SDL2 tuş indeksi (varsayılan 1 = Circle/B). Takipte acil durdurur.",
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
            if not math.isfinite(float(val)):
                errors[key] = "Sonlu bir sayı bekleniyor."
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
            if not math.isfinite(fv):
                errors[key] = "Sonlu bir sayı bekleniyor."
                continue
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
