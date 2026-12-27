"""Live hardware, orientation, battery, and flight-safety health monitor."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from config import AppConfig


def _win_no_window_flags() -> int:
    if sys.platform == "win32":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return 0


@dataclass(frozen=True)
class Alert:
    """Structured diagnostic alert surfaced to the UI status bar."""

    severity: str  # "critical", "warning", "info", "ok"
    title: str
    instruction: str


class HealthGuard:
    """Monitors phone orientation, ADB auth, screen lock, battery, and freeze/clicks."""

    _BATTERY_LEVEL_RE = re.compile(r"level:\s*(\d+)")
    _SURFACE_ORIENT_RE = re.compile(r"SurfaceOrientation:\s*(\d+)")
    _battery_cache: Dict[str, Tuple[int, float]] = {}

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        device_serial: Optional[str] = None,
    ) -> None:
        self.config = config or AppConfig()
        serial = device_serial if device_serial is not None else self.config.adb_device_serial
        self.device_serial: Optional[str] = serial.strip() if serial else None
        self._last_frame_ts: float = time.monotonic()
        self._screen_lock_fail_count: int = 0

    @staticmethod
    def _adb_cmd(device_serial: Optional[str], *args: str) -> List[str]:
        if device_serial:
            return ["adb", "-s", device_serial, *args]
        return ["adb", *args]

    def mark_frame_received(self, now: Optional[float] = None) -> None:
        """Record timestamp of the latest valid video frame."""
        self._last_frame_ts = time.monotonic() if now is None else now

    def check_frame_freeze(
        self, is_flying: bool, now: Optional[float] = None
    ) -> Optional[Alert]:
        """Return a critical alert if frames freeze >= 0.5s during autonomous flight."""
        if not is_flying:
            return None
        current = time.monotonic() if now is None else now
        if (current - self._last_frame_ts) >= self.config.frame_freeze_timeout_sec:
            return Alert(
                severity="critical",
                title="Bağlantı / Görüntü Dondu!",
                instruction=(
                    "Görüntü akışı 0.5 saniyeden uzun süredir dondu. "
                    "Otonom takip durduruldu, lütfen kontrolü devralın!"
                ),
            )
        return None

    @staticmethod
    def check_orientation(frame_w: int, frame_h: int) -> Optional[Alert]:
        """Block calibration & tracking if phone feed is in portrait orientation."""
        if frame_w > 0 and frame_h > 0 and frame_h >= frame_w:
            return Alert(
                severity="critical",
                title="Telefon Dikey Konumda!",
                instruction=(
                    "Uyarı: Telefon dikey konumda, DJI Fly için yatay çevirin."
                ),
            )
        return None

    @classmethod
    def get_adb_surface_orientation(
        cls, device_serial: Optional[str] = None
    ) -> Optional[int]:
        """Query `adb shell dumpsys input` for SurfaceOrientation (0/2=Portrait, 1/3=Landscape)."""
        try:
            res = subprocess.run(
                cls._adb_cmd(device_serial, "shell", "dumpsys", "input"),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=2.0,
                check=False,
                creationflags=_win_no_window_flags(),
            )
        except (FileNotFoundError, subprocess.SubprocessError):
            return None

        m = cls._SURFACE_ORIENT_RE.search(res.stdout)
        return int(m.group(1)) if m else None

    @classmethod
    def is_landscape(
        cls, frame_w: int, frame_h: int, device_serial: Optional[str] = None
    ) -> bool:
        """Return True only if live frame is landscape (w > h) or ADB SurfaceOrientation is 1/3."""
        if frame_w > 0 and frame_h > 0:
            return frame_w > frame_h
        orient = cls.get_adb_surface_orientation(device_serial)
        if orient in (1, 3):
            return True
        return False

    def validate_joystick_click(
        self, x: float, y: float, frame_w: int, frame_h: int
    ) -> Optional[Alert]:
        """Reject calibration clicks on the left half or too close to frame edges."""
        if frame_w <= 0 or frame_h <= 0:
            return None

        margin = self.config.joystick_edge_margin_px
        on_left_half = x < (frame_w * self.config.joystick_min_x_ratio)
        near_edge = (
            x < margin
            or x > (frame_w - margin)
            or y < margin
            or y > (frame_h - margin)
        )
        if on_left_half or near_edge:
            return Alert(
                severity="warning",
                title="Yanlış Sağ Joystick Bölgesi!",
                instruction=(
                    "Yanlış bölge! Sağ joystick ekranın sağ alt tarafında "
                    "olmalıdır, lütfen tekrar tıklayın."
                ),
            )
        return None

    def validate_left_joystick_click(
        self, x: float, y: float, frame_w: int, frame_h: int
    ) -> Optional[Alert]:
        """Reject left-joystick calibration clicks on the right half or edges."""
        if frame_w <= 0 or frame_h <= 0:
            return None

        margin = self.config.joystick_edge_margin_px
        on_right_half = x >= (frame_w * self.config.joystick_min_x_ratio)
        near_edge = (
            x < margin
            or x > (frame_w - margin)
            or y < margin
            or y > (frame_h - margin)
        )
        if on_right_half or near_edge:
            return Alert(
                severity="warning",
                title="Yanlış Sol Joystick Bölgesi!",
                instruction=(
                    "Yanlış bölge! Sol joystick ekranın sol alt tarafında "
                    "olmalıdır, lütfen tekrar tıklayın."
                ),
            )
        return None

    @staticmethod
    def check_adb_auth(device_state: str) -> Optional[Alert]:
        """Return alert when USB debugging permission is pending on the phone."""
        if device_state == "unauthorized":
            return Alert(
                severity="critical",
                title="USB Hata Ayıklama Onayı Bekleniyor",
                instruction=(
                    "Telefon ekranınıza gelen 'USB Hata Ayıklamaya İzin Ver' "
                    "penceresinde İzin Ver'e dokunun."
                ),
            )
        return None

    @staticmethod
    def check_cli_tools() -> Optional[Alert]:
        """Verify `adb` and `scrcpy` exist on PATH and show OS-specific install help."""
        missing = [t for t in ("adb", "scrcpy") if shutil.which(t) is None]
        if not missing:
            return None
        if sys.platform.startswith("linux"):
            cmd = "sudo apt install adb; scrcpy 3.1+ kurulumu için README_PI.md dosyasına bakın"
        elif sys.platform == "darwin":
            cmd = "brew install scrcpy android-platform-tools"
        else:
            cmd = "winget install Genymobile.scrcpy"
        return Alert(
            severity="critical",
            title=f"Eksik Sistem Aracı ({', '.join(missing)})",
            instruction=f"Lütfen kurulum yapın: {cmd}",
        )

    @staticmethod
    def is_screen_locked(device_serial: Optional[str] = None) -> Optional[bool]:
        """Query `adb shell dumpsys power`; return None (fail-closed) on ADB failure."""
        try:
            res = subprocess.run(
                HealthGuard._adb_cmd(device_serial, "shell", "dumpsys", "power"),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=2.0,
                check=False,
                creationflags=_win_no_window_flags(),
            )
        except (FileNotFoundError, subprocess.SubprocessError):
            return None

        if getattr(res, "returncode", 0) != 0:
            return None
        out = res.stdout or ""
        if not out.strip():
            return None
        if "mWakefulness=Asleep" in out or "mWakefulness=Dozing" in out:
            return True
        if "Display Power: state=OFF" in out:
            return True
        if "isInteractive=false" in out:
            return True
        return False

    @classmethod
    def get_battery_level(cls, device_serial: Optional[str] = None) -> Optional[int]:
        """Query `adb shell dumpsys battery` (per-serial cache 15s, stale expiry 60s)."""
        now = time.monotonic()
        key = device_serial.strip() if device_serial and device_serial.strip() else "__default__"
        cached = cls._battery_cache.get(key)
        if cached is not None and (now - cached[1]) < 15.0:
            return cached[0]
        try:
            res = subprocess.run(
                cls._adb_cmd(device_serial, "shell", "dumpsys", "battery"),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=2.0,
                check=False,
                creationflags=_win_no_window_flags(),
            )
        except (FileNotFoundError, subprocess.SubprocessError):
            if cached is not None and (now - cached[1]) < 60.0:
                return cached[0]
            return None

        match = cls._BATTERY_LEVEL_RE.search(res.stdout or "")
        if not match:
            if cached is not None and (now - cached[1]) < 60.0:
                return cached[0]
            return None
        level = int(match.group(1))
        cls._battery_cache[key] = (level, now)
        return level

    def evaluate_device_health(
        self,
        device_state: str,
        is_demo_mode: bool,
        is_flying: bool,
        frame_w: int = 0,
        frame_h: int = 0,
        is_streaming: bool = True,
    ) -> Alert:
        """Run prioritized health checks; 'Sistem Sağlıklı' only when ADB + FPS>0 + Landscape."""
        if is_demo_mode:
            orient_alert = self.check_orientation(frame_w, frame_h)
            if orient_alert:
                return orient_alert
            return Alert(
                severity="ok",
                title="Demo Modu Aktif",
                instruction="Sistem sağlıklı. Demo medya üzerinden test edebilirsiniz.",
            )

        tools_alert = self.check_cli_tools()
        if tools_alert:
            return tools_alert

        if device_state == "none":
            if is_flying:
                return Alert(
                    severity="critical",
                    title="USB Bağlantısı Koptu!",
                    instruction=(
                        "Uçuş sırasında telefon bağlantısı kesildi! "
                        "Kontrolü DualSense üzerinden devralın."
                    ),
                )
            return Alert(
                severity="warning",
                title="Telefon Bağlı Değil",
                instruction="Nothing Phone 3'ü USB-C kablosuyla bilgisayara bağlayın.",
            )

        auth_alert = self.check_adb_auth(device_state)
        if auth_alert:
            return auth_alert

        freeze_alert = self.check_frame_freeze(is_flying=is_flying)
        if freeze_alert:
            return freeze_alert

        screen_locked = (
            self.is_screen_locked(self.device_serial)
            if self.device_serial
            else self.is_screen_locked()
        )
        if screen_locked is None:
            self._screen_lock_fail_count += 1
            limit = max(1, int(self.config.health_screen_lock_fail_limit))
            if self._screen_lock_fail_count >= limit:
                return Alert(
                    severity="critical",
                    title="Ekran Kilidi Doğrulanamadı!",
                    instruction=(
                        "ADB ekran kilidi sorgusu art arda başarısız oldu (belirsiz = kilitli sayılır). "
                        "USB bağlantısını ve telefon ekranını kontrol edin."
                    ),
                )
            return Alert(
                severity="warning",
                title="Ekran Kilidi Kontrolü Gecikti",
                instruction="ADB ekran kilidi sorgusu geçici olarak yanıt vermedi.",
            )
        self._screen_lock_fail_count = 0
        if screen_locked:
            return Alert(
                severity="critical",
                title="Telefon Ekranı Kilitli!",
                instruction=(
                    "Telefon ekranı kilitlendi! Lütfen Nothing Phone 3 "
                    "ekran kilidini açın."
                ),
            )

        orient_alert = self.check_orientation(frame_w, frame_h)
        if orient_alert:
            return orient_alert

        if frame_w <= 0 or frame_h <= 0:
            surf = (
                self.get_adb_surface_orientation(self.device_serial)
                if self.device_serial
                else self.get_adb_surface_orientation()
            )
            if surf in (0, 2):
                return Alert(
                    severity="critical",
                    title="Telefon Dikey Konumda!",
                    instruction="Uyarı: Telefon dikey konumda, DJI Fly için yatay çevirin.",
                )

        if not is_streaming:
            return Alert(
                severity="warning",
                title="Görüntü Bekleniyor",
                instruction="scrcpy akışı henüz başlamadı.",
            )

        battery = (
            self.get_battery_level(self.device_serial)
            if self.device_serial
            else self.get_battery_level()
        )
        if (
            is_flying
            and battery is not None
            and battery <= self.config.phone_battery_critical_pct
        ):
            return Alert(
                severity="critical",
                title=f"Telefon Bataryası Kritik (%{battery})",
                instruction=(
                    f"Telefon bataryası %{battery} seviyesine düştü! "
                    "Otonomi durduruldu, kontrolü devralın."
                ),
            )
        if battery is not None and battery < self.config.low_battery_pct:
            return Alert(
                severity="warning",
                title=f"Düşük Telefon Bataryası (%{battery})",
                instruction=(
                    f"Nothing Phone 3 şarjı %{battery} seviyesinde. "
                    "Güvenli iniş planlayın."
                ),
            )

        return Alert(
            severity="ok",
            title="Sistem Sağlıklı",
            instruction="Tüm donanım ve görüntü bağlantıları normal.",
        )
