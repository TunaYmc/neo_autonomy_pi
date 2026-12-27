"""Persistent ADB shell bridge with single-touch and ABS_MT_SLOT multi-touch."""

from __future__ import annotations

import atexit
import os
import random
import re
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Deque, List, Optional, Tuple


def _win_no_window_flags() -> int:
    """Return CREATE_NO_WINDOW on Windows to suppress CMD flash, 0 elsewhere."""
    if sys.platform == "win32":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return 0


class ADBBridge:
    """Low-latency Android touch controller over a persistent `adb shell` pipe."""

    _WM_SIZE_RE = re.compile(r"(\d+)\s*x\s*(\d+)")
    _DEVICE_HEADER_RE = re.compile(r"add device \d+:\s*(/dev/input/event\d+)")
    _MT_X_RE = re.compile(r"(?:ABS_MT_POSITION_X|0035)\s*:.*?max\s+(\d+)")
    _MT_Y_RE = re.compile(r"(?:ABS_MT_POSITION_Y|0036)\s*:.*?max\s+(\d+)")
    _ROTATION_RE = re.compile(r"mCurrentRotation\s*=\s*(?:ROTATION_)?(\d+)")

    # Linux input event constants for sendevent multi-touch (Type A/B Protocol B)
    _EV_SYN = 0
    _SYN_REPORT = 0
    _EV_KEY = 1
    _BTN_TOUCH = 330
    _EV_ABS = 3
    _ABS_MT_SLOT = 47
    _ABS_MT_POSITION_X = 53
    _ABS_MT_POSITION_Y = 54
    _ABS_MT_TRACKING_ID = 57

    def __init__(self, device_serial: Optional[str] = None) -> None:
        self._lock = threading.RLock()
        self.device_serial: Optional[str] = device_serial.strip() if device_serial else None
        self._proc: Optional[subprocess.Popen[str]] = None

        # Single-touch state (FOLLOW mode via `input touchscreen motionevent`)
        self._touch_active: bool = False
        self._last_x: int = 0
        self._last_y: int = 0
        self._last_motionevent_ts: float = 0.0
        self._single_touch_queue: Deque[str] = deque(maxlen=4)
        self._logged_first_touch: bool = False
        self._logged_no_sendevent: bool = False

        # Multi-touch state (CIRCLE mode via `sendevent` or `scrcpy-server` control socket)
        self._dual_touch_active: bool = False
        self._touch_device: Optional[str] = None
        self._abs_max_x: Optional[int] = None
        self._abs_max_y: Optional[int] = None
        self._scrcpy_ctrl_proc: Optional[subprocess.Popen[str]] = None
        self._scrcpy_ctrl_sock: Optional[socket.socket] = None
        self._scrcpy_ctrl_port: Optional[int] = None
        self._scrcpy_ctrl_next_retry_ts: float = 0.0
        self._scrcpy_ctrl_starting: bool = False
        self._scrcpy_last_left: Tuple[int, int] = (0, 0)
        self._scrcpy_last_right: Tuple[int, int] = (0, 0)
        self._scrcpy_single_active: bool = False
        self._scrcpy_last_single: Tuple[int, int] = (0, 0)
        self._scrcpy_last_dims: Tuple[int, int] = (2800, 1260)

        # Physical device dimensions normalized into long/short edges.
        self._phys_long: Optional[int] = None
        self._phys_short: Optional[int] = None
        # Android display rotation: 1 = ROTATION_90, 3 = ROTATION_270 (or degrees 90/270)
        self._screen_rotation: int = 1
        self._estop_latched: bool = False

        atexit.register(self.close)

    # ------------------------------------------------------------------
    # Connection & Device Inspection
    # ------------------------------------------------------------------
    @staticmethod
    def is_adb_installed() -> bool:
        return shutil.which("adb") is not None

    def _adb_cmd(self, *args: str) -> List[str]:
        """Build an `adb` command list, prepending `-s <serial>` when configured."""
        if self.device_serial:
            return ["adb", "-s", self.device_serial, *args]
        return ["adb", *args]

    @staticmethod
    def get_device_state(device_serial: Optional[str] = None) -> str:
        """Return 'device', 'unauthorized', or 'none' from `adb devices`."""
        try:
            res = subprocess.run(
                ["adb", "devices"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5.0,
                check=False,
                creationflags=_win_no_window_flags(),
            )
        except FileNotFoundError:
            return "none"
        except subprocess.SubprocessError as exc:
            print(f"[ADB-ERR] `adb devices` hatasi: {exc}")
            return "none"

        lines = res.stdout.strip().splitlines()[1:]
        found_unauthorized = False
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 2:
                if device_serial and parts[0] != device_serial:
                    continue
                if parts[1] == "device":
                    return "device"
                if parts[1] == "unauthorized":
                    found_unauthorized = True
        return "unauthorized" if found_unauthorized else "none"

    def is_device_connected(self) -> bool:
        """Return True if an authorized Android device is in 'device' state."""
        return self.get_device_state(self.device_serial) == "device"

    def query_screen_size(self) -> Optional[Tuple[int, int]]:
        """Query `adb shell wm size` and store (phys_long, phys_short)."""
        try:
            res = subprocess.run(
                self._adb_cmd("shell", "wm", "size"),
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

        matches = self._WM_SIZE_RE.findall(res.stdout)
        if not matches:
            return None

        w_str, h_str = matches[-1]
        w, h = int(w_str), int(h_str)
        if w <= 0 or h <= 0:
            return None

        self._phys_long = max(w, h)
        self._phys_short = min(w, h)
        return (self._phys_long, self._phys_short)

    def set_physical_screen_size(self, width: int, height: int) -> None:
        """Explicitly set physical screen size (useful for tests or overrides)."""
        if width > 0 and height > 0:
            self._phys_long = max(width, height)
            self._phys_short = min(width, height)

    @classmethod
    def parse_getevent_output(cls, output: str) -> Optional[Tuple[str, int, int]]:
        """Parse `adb shell getevent -pl` to locate touchscreen node & ABS_MT max."""
        current_dev: Optional[str] = None
        max_x: Optional[int] = None
        max_y: Optional[int] = None

        for line in output.splitlines():
            dev_match = cls._DEVICE_HEADER_RE.search(line)
            if dev_match:
                if current_dev and max_x is not None and max_y is not None:
                    return (current_dev, max_x, max_y)
                current_dev = dev_match.group(1)
                max_x = None
                max_y = None
                continue

            if current_dev is None:
                continue

            xm = cls._MT_X_RE.search(line)
            if xm:
                max_x = int(xm.group(1))
            ym = cls._MT_Y_RE.search(line)
            if ym:
                max_y = int(ym.group(1))

        if current_dev and max_x is not None and max_y is not None:
            return (current_dev, max_x, max_y)
        return None

    def _is_touch_device_writable(self, device_path: str) -> bool:
        """Check whether `adb shell` (non-root shell UID) has write access to device_path."""
        try:
            res = subprocess.run(
                self._adb_cmd("shell", f"test -w {shlex.quote(device_path)} && echo OK"),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=2.0,
                check=False,
                creationflags=_win_no_window_flags(),
            )
            return "OK" in (res.stdout or "")
        except (FileNotFoundError, subprocess.SubprocessError):
            return False

    def query_touch_device(self) -> Optional[Tuple[str, int, int]]:
        """Detect `/dev/input/eventX` and (abs_max_x, abs_max_y) via `getevent -pl`."""
        try:
            res = subprocess.run(
                self._adb_cmd("shell", "getevent", "-pl"),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=3.0,
                check=False,
                creationflags=_win_no_window_flags(),
            )
        except (FileNotFoundError, subprocess.SubprocessError):
            return None

        parsed = self.parse_getevent_output(res.stdout)
        if parsed is not None:
            dev_path, max_x, max_y = parsed
            if not self._is_touch_device_writable(dev_path):
                if not self._logged_no_sendevent:
                    self._logged_no_sendevent = True
                    print(
                        f"[ADB-TOUCH] {dev_path} yazma izni yok (root gerekli); "
                        "`input touchscreen motionevent` modu kullanilacak."
                    )
                return None
            self._touch_device, self._abs_max_x, self._abs_max_y = dev_path, max_x, max_y
        return parsed

    def set_touch_device(self, device_path: str, abs_max_x: int, abs_max_y: int) -> None:
        """Explicitly configure multi-touch device node and axis bounds."""
        if not re.fullmatch(r"/dev/input/event\d+", device_path):
            raise ValueError(f"Invalid touch device path: {device_path!r}")
        if abs_max_x <= 0 or abs_max_y <= 0:
            raise ValueError("Touch axis bounds must be positive")
        self._touch_device = device_path
        self._abs_max_x = abs_max_x
        self._abs_max_y = abs_max_y

    def set_screen_rotation(self, rotation: int) -> None:
        """Set Android landscape rotation (1/90 for ROTATION_90, 3/270 for ROTATION_270)."""
        if rotation in (3, 270):
            self._screen_rotation = 3
        else:
            self._screen_rotation = 1

    def query_screen_rotation(self) -> int:
        """Query `adb shell dumpsys display` to detect ROTATION_90 vs ROTATION_270."""
        try:
            res = subprocess.run(
                self._adb_cmd("shell", "dumpsys", "display"),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=2.0,
                check=False,
                creationflags=_win_no_window_flags(),
            )
        except (FileNotFoundError, subprocess.SubprocessError):
            return self._screen_rotation

        m = self._ROTATION_RE.search(res.stdout)
        if m:
            self.set_screen_rotation(int(m.group(1)))
        return self._screen_rotation

    @property
    def touch_device(self) -> Optional[str]:
        return self._touch_device

    @property
    def supports_dual_touch(self) -> bool:
        with self._lock:
            return self._touch_device is not None or self._scrcpy_ctrl_sock is not None

    @staticmethod
    def get_normalized_joystick_centers(
        frame_w: int, frame_h: int
    ) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Return Nothing Phone 3 DJI Fly (left_center, right_center) in frame pixels."""
        return (
            (frame_w * 0.264, frame_h * 0.750),
            (frame_w * 0.786, frame_h * 0.750),
        )

    def get_default_device_joystick_centers(
        self,
    ) -> Optional[Tuple[Tuple[int, int], Tuple[int, int]]]:
        """Return (left_xy, right_xy) in physical landscape Android pixels from `wm size`."""
        if self._phys_long is None or self._phys_short is None:
            return None
        return (
            (int(round(self._phys_long * 0.264)), int(round(self._phys_short * 0.750))),
            (int(round(self._phys_long * 0.786)), int(round(self._phys_short * 0.750))),
        )

    def map_frame_to_device(
        self, frame_x: float, frame_y: float, frame_w: int, frame_h: int
    ) -> Tuple[int, int]:
        """Scale scrcpy frame coordinates to physical Android touchscreen pixels."""
        if frame_w <= 0 or frame_h <= 0:
            return (int(round(frame_x)), int(round(frame_y)))

        if self._phys_long is None or self._phys_short is None:
            return (
                max(0, min(frame_w - 1, int(round(frame_x)))),
                max(0, min(frame_h - 1, int(round(frame_y)))),
            )

        if frame_w >= frame_h:
            dev_w = self._phys_long
            dev_h = self._phys_short
        else:
            dev_w = self._phys_short
            dev_h = self._phys_long

        dev_x = int(round(frame_x * (dev_w / float(frame_w))))
        dev_y = int(round(frame_y * (dev_h / float(frame_h))))
        margin = 10 if (dev_w > 20 and dev_h > 20) else 0
        return (
            max(margin, min(dev_w - 1 - margin, dev_x)),
            max(margin, min(dev_h - 1 - margin, dev_y)),
        )

    def map_frame_to_mt_raw(
        self, frame_x: float, frame_y: float, frame_w: int, frame_h: int
    ) -> Tuple[int, int]:
        """Scale scrcpy frame coords to raw portrait digitizer (ABS_MT_POSITION_X/Y)."""
        if (
            self._abs_max_x is None
            or self._abs_max_y is None
            or frame_w <= 0
            or frame_h <= 0
        ):
            return (int(round(frame_x)), int(round(frame_y)))

        if frame_w > 20 and frame_h > 20:
            safe_x = max(10.0, min(float(frame_w - 1) - 10.0, float(frame_x)))
            safe_y = max(10.0, min(float(frame_h - 1) - 10.0, float(frame_y)))
        else:
            safe_x = float(frame_x)
            safe_y = float(frame_y)
        nx = max(0.0, min(1.0, safe_x / float(frame_w)))
        ny = max(0.0, min(1.0, safe_y / float(frame_h)))

        # Digitizer axes stay portrait while DJI Fly runs in landscape (ROTATION_90 or ROTATION_270).
        if frame_w >= frame_h and self._abs_max_y >= self._abs_max_x:
            if self._screen_rotation == 3:
                raw_x = int(round(ny * self._abs_max_x))
                raw_y = int(round((1.0 - nx) * self._abs_max_y))
            else:
                raw_x = int(round((1.0 - ny) * self._abs_max_x))
                raw_y = int(round(nx * self._abs_max_y))
        else:
            raw_x = int(round(nx * self._abs_max_x))
            raw_y = int(round(ny * self._abs_max_y))

        raw_x = max(0, min(self._abs_max_x, raw_x))
        raw_y = max(0, min(self._abs_max_y, raw_y))
        return (raw_x, raw_y)

    # ------------------------------------------------------------------
    # Persistent Shell Pipe & Motion Events
    # ------------------------------------------------------------------
    @staticmethod
    def _drain_stderr(pipe) -> None:
        if pipe is None:
            return
        try:
            for line in iter(pipe.readline, ""):
                msg = line.strip()
                if msg:
                    print(f"[ADB-ERR] {msg}")
        except Exception:
            pass

    def _ensure_shell_locked(self) -> bool:
        if self._proc is not None and self._proc.poll() is None:
            return True
        try:
            self._proc = subprocess.Popen(
                self._adb_cmd("shell"),
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=_win_no_window_flags(),
            )
            threading.Thread(
                target=self._drain_stderr,
                args=(self._proc.stderr,),
                daemon=True,
            ).start()
            return True
        except (FileNotFoundError, subprocess.SubprocessError):
            self._proc = None
            return False

    def _write_cmd_locked(self, cmd: str, reset_touch_flags: bool = True) -> bool:
        if not self._ensure_shell_locked():
            return False
        assert self._proc is not None and self._proc.stdin is not None
        try:
            self._proc.stdin.write(cmd)
            self._proc.stdin.flush()
            return True
        except (BrokenPipeError, OSError):
            self._proc = None
            if reset_touch_flags:
                # Reset touch flags so reconnection always starts with DOWN / TRACKING_ID
                self._touch_active = False
                self._dual_touch_active = False
            return False

    def _enqueue_and_flush_single_touch_locked(self, cmd: str) -> bool:
        """Keep pending single-touch commands bounded (drop oldest MOVE on backlog)."""
        self._single_touch_queue.append(cmd)
        ok = True
        while self._single_touch_queue:
            next_cmd = self._single_touch_queue.popleft()
            if not self._write_cmd_locked(next_cmd):
                self._single_touch_queue.clear()
                ok = False
                break
        return ok

    def send_touch_down(self, x: int, y: int, autonomous: bool = True) -> bool:
        """Send Android 11+ `motionevent DOWN` at physical (x, y)."""
        with self._lock:
            if autonomous and self._estop_latched:
                return False
            ok = self._enqueue_and_flush_single_touch_locked(
                f"input touchscreen motionevent DOWN {x} {y}\n"
            )
            if ok:
                self._touch_active = True
                self._last_x = x
                self._last_y = y
            return ok

    def send_touch_move(
        self,
        frame_x: float,
        frame_y: float,
        frame_w: int = 0,
        frame_h: int = 0,
        autonomous: bool = True,
    ) -> Tuple[bool, int, int]:
        """Scale frame coords (if frame_w/h > 0) and send DOWN or MOVE."""
        if frame_w > 0 and frame_h > 0:
            dev_x, dev_y = self.map_frame_to_device(frame_x, frame_y, frame_w, frame_h)
        else:
            dev_x, dev_y = int(round(frame_x)), int(round(frame_y))

        with self._lock:
            if autonomous and self._estop_latched:
                return (False, self._last_x, self._last_y)

            # Release any active 2-finger dual-touch before switching to 1-finger mode
            # so pointer 1 (Right Stick) is never left stuck DOWN on Android.
            if self._dual_touch_active:
                if self._touch_device is not None:
                    self._write_cmd_locked(
                        self.build_dual_release_commands(), reset_touch_flags=False
                    )
                elif self._scrcpy_ctrl_sock is not None:
                    lx, ly = self._scrcpy_last_left
                    rx, ry = self._scrcpy_last_right
                    last_dw, last_dh = self._scrcpy_last_dims
                    u0 = self.build_scrcpy_touch_packet(1, 0, lx, ly, last_dw, last_dh, 0)
                    u1 = self.build_scrcpy_touch_packet(1, 1, rx, ry, last_dw, last_dh, 0)
                    try:
                        self._scrcpy_ctrl_sock.sendall(u0 + u1)
                    except OSError as exc:
                        self._on_scrcpy_ctrl_disconnected_locked(str(exc))
                        return (False, self._last_x, self._last_y)
                self._dual_touch_active = False
                self._scrcpy_single_active = False

            if self._touch_device is None and self._scrcpy_ctrl_sock is not None:
                if self._phys_long is not None and self._phys_short is not None:
                    if frame_w > 0 and frame_h > 0 and frame_w < frame_h:
                        dw, dh = self._phys_short, self._phys_long
                    else:
                        dw, dh = self._phys_long, self._phys_short
                elif frame_w > 0 and frame_h > 0:
                    dw, dh = frame_w, frame_h
                else:
                    dw, dh = self._scrcpy_last_dims
                scrcpy_action = 2 if self._scrcpy_single_active else 0
                if scrcpy_action == 2 and (dev_x, dev_y) == self._scrcpy_last_single:
                    return (True, dev_x, dev_y)
                pkt = self.build_scrcpy_touch_packet(
                    scrcpy_action, 0, dev_x, dev_y, dw, dh, 0xFFFF
                )
                try:
                    self._scrcpy_ctrl_sock.sendall(pkt)
                    self._scrcpy_single_active = True
                    self._scrcpy_last_single = (dev_x, dev_y)
                    self._scrcpy_last_dims = (dw, dh)
                    self._touch_active = True
                    self._last_x = dev_x
                    self._last_y = dev_y
                    if not self._logged_first_touch:
                        self._logged_first_touch = True
                        print(f"[ADB-TOUCH] Ilk scrcpy tek-parmak dokunma: ({dev_x}, {dev_y})")
                    return (True, dev_x, dev_y)
                except OSError as exc:
                    self._on_scrcpy_ctrl_disconnected_locked(str(exc))
                    return (False, self._last_x, self._last_y)

            action = "MOVE" if self._touch_active else "DOWN"
            now = time.monotonic()
            if action == "MOVE":
                if dev_x == self._last_x and dev_y == self._last_y:
                    return (True, dev_x, dev_y)
                if (now - self._last_motionevent_ts) < 0.065:
                    return (True, self._last_x, self._last_y)

            ok = self._enqueue_and_flush_single_touch_locked(
                f"input touchscreen motionevent {action} {dev_x} {dev_y}\n"
            )
            if ok:
                self._touch_active = True
                self._last_x = dev_x
                self._last_y = dev_y
                self._last_motionevent_ts = now
                if not self._logged_first_touch:
                    self._logged_first_touch = True
                    print(f"[ADB-TOUCH] Ilk dokunma gonderildi: {action} ({dev_x}, {dev_y})")
            return (ok, dev_x, dev_y)

    def build_dual_touch_commands(
        self,
        left_raw: Tuple[int, int],
        right_raw: Tuple[int, int],
        is_initial: bool,
    ) -> str:
        """Build batched `sendevent` commands for ABS_MT_SLOT 0 and SLOT 1."""
        dev = self._touch_device
        assert dev is not None
        lx, ly = left_raw
        rx, ry = right_raw
        cmds = []

        # Slot 0: Left Virtual Joystick (Yaw)
        cmds.append(f"sendevent {dev} {self._EV_ABS} {self._ABS_MT_SLOT} 0")
        if is_initial:
            cmds.append(
                f"sendevent {dev} {self._EV_ABS} {self._ABS_MT_TRACKING_ID} 100"
            )
        cmds.append(f"sendevent {dev} {self._EV_ABS} {self._ABS_MT_POSITION_X} {lx}")
        cmds.append(f"sendevent {dev} {self._EV_ABS} {self._ABS_MT_POSITION_Y} {ly}")

        # Slot 1: Right Virtual Joystick (Roll + Pitch)
        cmds.append(f"sendevent {dev} {self._EV_ABS} {self._ABS_MT_SLOT} 1")
        if is_initial:
            cmds.append(
                f"sendevent {dev} {self._EV_ABS} {self._ABS_MT_TRACKING_ID} 101"
            )
        cmds.append(f"sendevent {dev} {self._EV_ABS} {self._ABS_MT_POSITION_X} {rx}")
        cmds.append(f"sendevent {dev} {self._EV_ABS} {self._ABS_MT_POSITION_Y} {ry}")

        if is_initial:
            cmds.append(f"sendevent {dev} {self._EV_KEY} {self._BTN_TOUCH} 1")

        cmds.append(f"sendevent {dev} {self._EV_SYN} {self._SYN_REPORT} 0")
        return "\n".join(cmds) + "\n"

    def build_dual_release_commands(self) -> str:
        """Build `sendevent` commands to release both SLOT 0 and SLOT 1."""
        dev = self._touch_device
        assert dev is not None
        cmds = [
            f"sendevent {dev} {self._EV_ABS} {self._ABS_MT_SLOT} 0",
            f"sendevent {dev} {self._EV_ABS} {self._ABS_MT_TRACKING_ID} -1",
            f"sendevent {dev} {self._EV_ABS} {self._ABS_MT_SLOT} 1",
            f"sendevent {dev} {self._EV_ABS} {self._ABS_MT_TRACKING_ID} -1",
            f"sendevent {dev} {self._EV_KEY} {self._BTN_TOUCH} 0",
            f"sendevent {dev} {self._EV_SYN} {self._SYN_REPORT} 0",
        ]
        return "\n".join(cmds) + "\n"

    # ------------------------------------------------------------------
    # scrcpy-server Control Socket (Non-Root 2-Finger Multi-Touch)
    # ------------------------------------------------------------------
    @staticmethod
    def build_scrcpy_touch_packet(
        action: int,
        pointer_id: int,
        x: int,
        y: int,
        screen_w: int,
        screen_h: int,
        pressure: int,
    ) -> bytes:
        """Pack 32-byte scrcpy INJECT_TOUCH_EVENT (type=2) binary message."""
        return struct.pack(
            ">BBqiiHHHii",
            2,
            action & 0xFF,
            int(pointer_id),
            int(x),
            int(y),
            max(1, min(0xFFFF, int(screen_w))),
            max(1, min(0xFFFF, int(screen_h))),
            max(0, min(0xFFFF, int(pressure))),
            0,
            0,
        )

    @staticmethod
    def _find_scrcpy_server_and_version() -> Optional[Tuple[str, str]]:
        """Locate local `scrcpy-server` binary and query `scrcpy --version`."""
        scrcpy_bin = shutil.which("scrcpy")
        if not scrcpy_bin:
            return None

        candidates = []
        env_srv = os.environ.get("SCRCPY_SERVER_PATH")
        if env_srv:
            candidates.append(Path(env_srv))
        bin_path = Path(scrcpy_bin).resolve()
        candidates.append(bin_path.parent / "scrcpy-server")
        candidates.append(bin_path.parent.parent / "share" / "scrcpy" / "scrcpy-server")
        candidates.append(bin_path.parent.parent / "Cellar" / "scrcpy")
        # WinGet / Scoop symlink fallback: check original shutil.which path parent too
        orig_parent = Path(scrcpy_bin).parent
        candidates.append(orig_parent / "scrcpy-server")

        server_path: Optional[Path] = None
        for cand in candidates:
            if cand.is_file():
                server_path = cand
                break
        if server_path is None:
            return None

        version = None
        try:
            ver_res = subprocess.run(
                [scrcpy_bin, "--version"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=2.0,
                check=False,
                creationflags=_win_no_window_flags(),
            )
            m = re.search(r"scrcpy\s+([0-9]+\.[0-9]+(?:\.[0-9]+)?)", ver_res.stdout or "")
            if m:
                version = m.group(1)
        except (FileNotFoundError, subprocess.SubprocessError):
            pass
        if version is None:
            return None
        return (str(server_path), version)

    def _on_scrcpy_ctrl_disconnected_locked(self, reason: str = "") -> None:
        """Single cleanup + notification path when scrcpy control socket disconnects."""
        had_sock = self._scrcpy_ctrl_sock is not None
        sock, port, proc = self._detach_scrcpy_control_locked()
        self._dual_touch_active = False
        self._scrcpy_single_active = False
        self._touch_active = False
        if sock is not None or port is not None or proc is not None:
            threading.Thread(
                target=self._finalize_scrcpy_control,
                args=(sock, port, proc),
                name="ScrcpyCtrlCleanup",
                daemon=True,
            ).start()
        if had_sock:
            suffix = f" ({reason})" if reason else ""
            print(f"[ADB-TOUCH] scrcpy kontrol soketi koptu{suffix}")

    def _drain_ctrl_sock(self, sock: socket.socket) -> None:
        while True:
            try:
                data = sock.recv(1024)
                if not data:
                    with self._lock:
                        if self._scrcpy_ctrl_sock is sock:
                            self._on_scrcpy_ctrl_disconnected_locked("EOF")
                    return
            except (TimeoutError, socket.timeout):
                continue
            except OSError as exc:
                with self._lock:
                    if self._scrcpy_ctrl_sock is sock:
                        self._on_scrcpy_ctrl_disconnected_locked(str(exc))
                return

    def _detach_scrcpy_control_locked(
        self,
    ) -> Tuple[Optional[socket.socket], Optional[int], Optional[subprocess.Popen]]:
        """Detach socket/port/process references under self._lock with zero blocking I/O."""
        sock = self._scrcpy_ctrl_sock
        port = self._scrcpy_ctrl_port
        proc = self._scrcpy_ctrl_proc
        self._scrcpy_ctrl_sock = None
        self._scrcpy_ctrl_port = None
        self._scrcpy_ctrl_proc = None
        return (sock, port, proc)

    def _finalize_scrcpy_control(
        self,
        sock: Optional[socket.socket],
        port: Optional[int],
        proc: Optional[subprocess.Popen],
    ) -> None:
        """Close socket, remove adb forward, and stop scrcpy-server outside self._lock."""
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        if port is not None:
            try:
                subprocess.run(
                    self._adb_cmd("forward", "--remove", f"tcp:{port}"),
                    capture_output=True,
                    timeout=1.5,
                    check=False,
                    creationflags=_win_no_window_flags(),
                )
            except (FileNotFoundError, subprocess.SubprocessError):
                pass
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except (OSError, subprocess.SubprocessError):
                try:
                    proc.kill()
                except OSError:
                    pass

    def _cleanup_scrcpy_control_locked(self) -> None:
        sock, port, proc = self._detach_scrcpy_control_locked()
        if sock is not None or port is not None or proc is not None:
            threading.Thread(
                target=self._finalize_scrcpy_control,
                args=(sock, port, proc),
                name="ScrcpyCtrlCleanup",
                daemon=True,
            ).start()

    def reset_control_bridge_retry(self) -> None:
        with self._lock:
            self._scrcpy_ctrl_next_retry_ts = 0.0

    def start_scrcpy_control_bridge(self) -> bool:
        """Start lightweight control-only `scrcpy-server` for non-root 2-finger touch."""
        with self._lock:
            if self._scrcpy_ctrl_sock is not None:
                return True
            if time.monotonic() < self._scrcpy_ctrl_next_retry_ts or self._scrcpy_ctrl_starting:
                return False
            self._scrcpy_ctrl_starting = True

        try:
            return self._start_scrcpy_control_bridge_impl()
        finally:
            with self._lock:
                self._scrcpy_ctrl_starting = False

    def _start_scrcpy_control_bridge_impl(self) -> bool:

        found = self._find_scrcpy_server_and_version()
        if found is None:
            with self._lock:
                self._scrcpy_ctrl_next_retry_ts = time.monotonic() + 3.0
            return False

        server_path, version = found
        try:
            push_res = subprocess.run(
                self._adb_cmd("push", server_path, "/data/local/tmp/scrcpy-ctrl-server.jar"),
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
                creationflags=_win_no_window_flags(),
            )
            if push_res.returncode != 0:
                with self._lock:
                    self._scrcpy_ctrl_next_retry_ts = time.monotonic() + 3.0
                return False

            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as tmp_s:
                tmp_s.bind(("127.0.0.1", 0))
                port = int(tmp_s.getsockname()[1])

            scid = f"{random.randint(1, 0x7FFFFFFF):08x}"
            fwd_res = subprocess.run(
                self._adb_cmd("forward", f"tcp:{port}", f"localabstract:scrcpy_{scid}"),
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
                creationflags=_win_no_window_flags(),
            )
            if fwd_res.returncode != 0:
                with self._lock:
                    self._scrcpy_ctrl_next_retry_ts = time.monotonic() + 3.0
                return False

            cmd = self._adb_cmd(
                "shell",
                "CLASSPATH=/data/local/tmp/scrcpy-ctrl-server.jar",
                "app_process",
                "/",
                "com.genymobile.scrcpy.Server",
                version,
                f"scid={scid}",
                "log_level=error",
                "video=false",
                "audio=false",
                "control=true",
                "tunnel_forward=true",
                "send_device_meta=false",
                "send_frame_meta=false",
                "send_dummy_byte=true",
                "cleanup=true",
            )
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=_win_no_window_flags(),
            )
            threading.Thread(
                target=self._drain_stderr,
                args=(proc.stderr,),
                daemon=True,
            ).start()

            sock: Optional[socket.socket] = None
            deadline = time.monotonic() + 2.5
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    break
                try:
                    cand_sock = socket.create_connection(("127.0.0.1", port), timeout=0.4)
                    dummy = cand_sock.recv(1)
                    if len(dummy) == 1:
                        cand_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        # Keep bounded 0.4s socket timeout so sendall() never blocks release_touch()
                        cand_sock.settimeout(0.4)
                        sock = cand_sock
                        break
                    cand_sock.close()
                except OSError:
                    time.sleep(0.08)

            if sock is None:
                with self._lock:
                    self._scrcpy_ctrl_proc = proc
                    self._scrcpy_ctrl_port = port
                    self._cleanup_scrcpy_control_locked()
                    self._scrcpy_ctrl_next_retry_ts = time.monotonic() + 3.0
                return False

            threading.Thread(
                target=self._drain_ctrl_sock,
                args=(sock,),
                daemon=True,
            ).start()
            with self._lock:
                self._scrcpy_ctrl_proc = proc
                self._scrcpy_ctrl_port = port
                self._scrcpy_ctrl_sock = sock
            print(f"[ADB-TOUCH] scrcpy kontrol koprusu hazir (v{version}, 2-parmak multi-touch aktif)")
            return True
        except Exception as exc:
            print(f"[ADB-ERR] scrcpy kontrol koprusu baslatilamadi: {exc}")
            with self._lock:
                self._cleanup_scrcpy_control_locked()
                self._scrcpy_ctrl_next_retry_ts = time.monotonic() + 3.0
            return False

    def send_dual_touch(
        self,
        left_xy: Tuple[float, float],
        right_xy: Tuple[float, float],
        frame_w: int = 0,
        frame_h: int = 0,
        autonomous: bool = True,
    ) -> bool:
        """Simultaneously update Slot 0 (Left Stick) and Slot 1 (Right Stick)."""
        with self._lock:
            if autonomous and self._estop_latched:
                return False
        if self._touch_device is None and self._scrcpy_ctrl_sock is None:
            return False

        if self._touch_device is None:
            if frame_w > 0 and frame_h > 0:
                lx, ly = self.map_frame_to_device(left_xy[0], left_xy[1], frame_w, frame_h)
                rx, ry = self.map_frame_to_device(right_xy[0], right_xy[1], frame_w, frame_h)
                if self._phys_long is not None and self._phys_short is not None:
                    dev_w, dev_h = (
                        (self._phys_long, self._phys_short)
                        if frame_w >= frame_h
                        else (self._phys_short, self._phys_long)
                    )
                else:
                    dev_w, dev_h = frame_w, frame_h
            else:
                lx, ly = int(round(left_xy[0])), int(round(left_xy[1]))
                rx, ry = int(round(right_xy[0])), int(round(right_xy[1]))
                dev_w, dev_h = self._scrcpy_last_dims

            with self._lock:
                if autonomous and self._estop_latched:
                    return False
                sock = self._scrcpy_ctrl_sock
                if sock is None:
                    return False
                if self._scrcpy_single_active:
                    sx, sy = self._scrcpy_last_single
                    sw, sh = self._scrcpy_last_dims
                    up = self.build_scrcpy_touch_packet(1, 0, sx, sy, sw, sh, 0)
                    try:
                        sock.sendall(up)
                    except OSError as exc:
                        self._on_scrcpy_ctrl_disconnected_locked(str(exc))
                        return False
                    self._scrcpy_single_active = False
                    self._touch_active = False
                elif self._touch_active:
                    self._write_cmd_locked(
                        f"input touchscreen motionevent UP {self._last_x} {self._last_y}\n"
                    )
                    self._touch_active = False

                if (
                    self._dual_touch_active
                    and (lx, ly) == self._scrcpy_last_left
                    and (rx, ry) == self._scrcpy_last_right
                    and (dev_w, dev_h) == self._scrcpy_last_dims
                ):
                    return True

                action = 2 if self._dual_touch_active else 0  # MOVE=2, DOWN=0
                p0 = self.build_scrcpy_touch_packet(action, 0, lx, ly, dev_w, dev_h, 0xFFFF)
                p1 = self.build_scrcpy_touch_packet(action, 1, rx, ry, dev_w, dev_h, 0xFFFF)
                try:
                    sock.sendall(p0 + p1)
                    self._dual_touch_active = True
                    self._scrcpy_last_left = (lx, ly)
                    self._scrcpy_last_right = (rx, ry)
                    self._scrcpy_last_dims = (dev_w, dev_h)
                    if not self._logged_first_touch:
                        self._logged_first_touch = True
                        print(f"[ADB-TOUCH] Ilk 2-parmak dokunma gonderildi: L({lx},{ly}) R({rx},{ry})")
                    return True
                except OSError as exc:
                    self._on_scrcpy_ctrl_disconnected_locked(str(exc))
                    return False

        if frame_w > 0 and frame_h > 0:
            left_raw = self.map_frame_to_mt_raw(left_xy[0], left_xy[1], frame_w, frame_h)
            right_raw = self.map_frame_to_mt_raw(
                right_xy[0], right_xy[1], frame_w, frame_h
            )
        else:
            left_raw = (int(round(left_xy[0])), int(round(left_xy[1])))
            right_raw = (int(round(right_xy[0])), int(round(right_xy[1])))

        with self._lock:
            if autonomous and self._estop_latched:
                return False
            if self._touch_active:
                self._write_cmd_locked(
                    f"input touchscreen motionevent UP {self._last_x} {self._last_y}\n"
                )
                self._touch_active = False

            is_initial = not self._dual_touch_active
            batch = self.build_dual_touch_commands(left_raw, right_raw, is_initial)
            ok = self._write_cmd_locked(batch)
            if ok:
                self._dual_touch_active = True
            return ok

    @property
    def is_estop_latched(self) -> bool:
        with self._lock:
            return self._estop_latched

    def clear_estop_latch(self) -> None:
        """Clear emergency-stop latch before intentionally starting a new tracking session."""
        with self._lock:
            self._estop_latched = False

    def release_touch(self, emergency: bool = False) -> bool:
        """Release single-touch and both multi-touch slots so the drone hovers (with retries)."""
        with self._lock:
            if emergency:
                self._estop_latched = True
            # Drop any queued DOWN/MOVE commands so UP is always sent with highest priority
            self._single_touch_queue.clear()
            ok = True
            max_attempts = 4  # initial attempt + 3 retries at 15 ms intervals

            if self._touch_active:
                single_ok = False
                if self._scrcpy_single_active and self._scrcpy_ctrl_sock is not None:
                    sx, sy = self._scrcpy_last_single
                    dw, dh = self._scrcpy_last_dims
                    up_pkt = self.build_scrcpy_touch_packet(1, 0, sx, sy, dw, dh, 0)
                    for attempt in range(max_attempts):
                        sock = self._scrcpy_ctrl_sock
                        if sock is None:
                            break
                        try:
                            sock.sendall(up_pkt)
                            single_ok = True
                            break
                        except OSError as exc:
                            if attempt == max_attempts - 1:
                                self._on_scrcpy_ctrl_disconnected_locked(str(exc))
                            else:
                                time.sleep(0.015)
                    self._scrcpy_single_active = False
                else:
                    for attempt in range(max_attempts):
                        if self._write_cmd_locked(
                            f"input touchscreen motionevent UP {self._last_x} {self._last_y}\n",
                            reset_touch_flags=False,
                        ):
                            single_ok = True
                            break
                        if attempt < max_attempts - 1:
                            time.sleep(0.015)
                self._touch_active = False
                self._scrcpy_single_active = False
                if not single_ok:
                    ok = False

            if self._dual_touch_active:
                dual_ok = False
                if self._touch_device is not None:
                    release_cmds = self.build_dual_release_commands()
                    for attempt in range(max_attempts):
                        if self._write_cmd_locked(release_cmds, reset_touch_flags=False):
                            dual_ok = True
                            break
                        if attempt < max_attempts - 1:
                            time.sleep(0.015)
                    self._dual_touch_active = False
                    ok = ok and dual_ok
                elif self._scrcpy_ctrl_sock is not None:
                    lx, ly = self._scrcpy_last_left
                    rx, ry = self._scrcpy_last_right
                    dw, dh = self._scrcpy_last_dims
                    u0 = self.build_scrcpy_touch_packet(1, 0, lx, ly, dw, dh, 0)
                    u1 = self.build_scrcpy_touch_packet(1, 1, rx, ry, dw, dh, 0)
                    payload = u0 + u1
                    for attempt in range(max_attempts):
                        sock = self._scrcpy_ctrl_sock
                        if sock is None:
                            break
                        try:
                            sock.sendall(payload)
                            dual_ok = True
                            break
                        except OSError as exc:
                            if attempt == max_attempts - 1:
                                self._on_scrcpy_ctrl_disconnected_locked(str(exc))
                            else:
                                time.sleep(0.015)
                    self._dual_touch_active = False
                    ok = ok and dual_ok
            return ok

    @property
    def is_touch_active(self) -> bool:
        with self._lock:
            return self._touch_active or self._dual_touch_active

    def close(self) -> None:
        """Release any active touch and terminate the persistent ADB shell."""
        self.release_touch()
        with self._lock:
            ctrl_sock, ctrl_port, ctrl_proc = self._detach_scrcpy_control_locked()
            proc = self._proc
            self._proc = None
        self._finalize_scrcpy_control(ctrl_sock, ctrl_port, ctrl_proc)
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.write("exit\n")
                    proc.stdin.flush()
                if hasattr(proc, "terminate"):
                    proc.terminate()
                if hasattr(proc, "wait"):
                    proc.wait(timeout=1.0)
            except (OSError, subprocess.SubprocessError):
                if hasattr(proc, "kill"):
                    proc.kill()
            finally:
                self._proc = None
