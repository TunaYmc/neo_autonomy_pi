"""Main-thread DualSense listener & Mode-2 passthrough via pygame (33 ms ui_timer)."""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Callable, Optional, Tuple

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

try:
    import pygame  # noqa: E402
except ImportError:
    pygame = None  # type: ignore[assignment]

try:
    import evdev  # type: ignore # noqa: E402
except ImportError:
    evdev = None  # type: ignore[assignment]


class DualSenseGuard:
    """Polls DualSense on the Main Thread via `poll()` (no background pygame thread)."""

    # Left stick (0, 1) and Right stick (2, 3) on DualSense / SDL2 mapping.
    _ANALOG_AXES = (0, 1, 2, 3)

    def __init__(
        self,
        on_override_triggered: Optional[Callable[[], None]] = None,
        on_manual_sticks: Optional[Callable[[float, float, float, float, bool], None]] = None,
        deadzone: float = 0.12,
        manual_deadzone: float = 0.10,
        poll_hz: int = 100,  # kept for signature compatibility
        triangle_button_index: int = 3,
        bookmark_debounce_sec: float = 0.5,
        estop_button_index: int = 1,
    ) -> None:
        self._on_override = on_override_triggered
        self._on_manual_sticks = on_manual_sticks
        self.deadzone = deadzone
        self.manual_deadzone = manual_deadzone
        self.triangle_button_index = triangle_button_index
        self.bookmark_debounce_sec = bookmark_debounce_sec
        # SDL2 DualSense mapping: 0=Cross/A, 1=Circle/B, 2=Square/X, 3=Triangle/Y
        self.estop_button_index = estop_button_index

        self.joystick: Optional[Any] = None
        self._evdev_device: Optional[Any] = None
        self._evdev_absinfo: dict[int, Any] = {}
        self._evdev_axes = [0.0, 0.0, 0.0, 0.0]
        self._evdev_next_scan = 0.0
        self._no_backend_warned: bool = False
        self._connected: bool = False
        self._override_latched: bool = False
        self._override_pending: bool = False
        self._bookmark_pending: bool = False
        self._prev_triangle_pressed: bool = False
        self._last_bookmark_ts: float = 0.0
        self._estop_pending: bool = False
        self._prev_estop_pressed: bool = False
        self._disconnect_pending: bool = False
        self._autonomous_active: bool = False
        self._manual_was_active: bool = False
        self._latest_axes: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._latest_manual_active: bool = False
        self._poll_counter: int = 0
        self._lock = threading.Lock()

        self._init_pygame_and_joystick()

    def _try_init_evdev(self) -> bool:
        """Probe Linux evdev interfaces for DualSense/Sony gamepads."""
        if evdev is None:
            return False
        try:
            paths = evdev.list_devices()
        except OSError:
            paths = []
        ec = evdev.ecodes
        axis_codes = (ec.ABS_X, ec.ABS_Y, ec.ABS_RX, ec.ABS_RY)
        for path in paths:
            dev = None
            selected = False
            try:
                dev = evdev.InputDevice(path)
                name = (dev.name or "").lower()
                if (
                    "motion" in name
                    or "touchpad" in name
                    or not any(label in name for label in ("dualsense", "wireless controller", "sony"))
                ):
                    continue
                caps = dev.capabilities()

                def codes(event_type: int) -> set[int]:
                    return {
                        item[0] if isinstance(item, tuple) else item
                        for item in caps.get(event_type, [])
                    }

                if not set(axis_codes).issubset(codes(ec.EV_ABS)) or ec.BTN_EAST not in codes(ec.EV_KEY):
                    continue
                axis_info = {code: dev.absinfo(code) for code in axis_codes}
                axes = [
                    self._normalize_evdev_axis(axis_info[code].value, axis_info[code])
                    for code in axis_codes
                ]
                self._evdev_absinfo = axis_info
                self._evdev_axes = axes
                self._evdev_device = dev
                selected = True
                with self._lock:
                    self._connected = True
                print(f"[DUALSENSE] evdev ile baglandi: {dev.name}")
                return True
            except Exception:
                # One unavailable or malformed interface must not hide other devices.
                continue
            finally:
                if dev is not None and not selected:
                    try:
                        dev.close()
                    except OSError:
                        pass
        return False

    def _init_pygame_and_joystick(self) -> None:
        """Initialize evdev (preferred on Linux) or pygame without failing when absent."""
        if os.name == "posix" and os.sys.platform.startswith("linux") and evdev is not None:
            if self._try_init_evdev():
                return
        if pygame is None:
            if evdev is not None and self._try_init_evdev():
                return
            self.joystick = None
            with self._lock:
                self._connected = False
            return

        try:
            if not os.environ.get("DISPLAY"):
                os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
                os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
            if not pygame.get_init():
                pygame.init()
            if not pygame.joystick.get_init():
                pygame.joystick.init()
            if pygame.joystick.get_count() > 0:
                self.joystick = pygame.joystick.Joystick(0)
                self.joystick.init()
                with self._lock:
                    self._connected = True
                print("[DUALSENSE] Baglandi")
        except Exception:
            self.joystick = None
            with self._lock:
                self._connected = False

    def set_override_callback(self, callback: Callable[[], None]) -> None:
        self._on_override = callback

    def set_manual_sticks_callback(
        self, callback: Callable[[float, float, float, float, bool], None]
    ) -> None:
        self._on_manual_sticks = callback

    def set_autonomous_active(self, active: bool) -> None:
        with self._lock:
            self._autonomous_active = active
            if active:
                self._manual_was_active = False

    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    def get_latest_sticks(self) -> Tuple[float, float, float, float, bool]:
        with self._lock:
            lx, ly, rx, ry = self._latest_axes
            return (lx, ly, rx, ry, self._latest_manual_active)

    def consume_override_event(self) -> bool:
        with self._lock:
            if self._override_pending:
                self._override_pending = False
                return True
            return False

    def process_bookmark_button(
        self, pressed: bool, now: Optional[float] = None
    ) -> bool:
        """Detect rising-edge Triangle button press with debounce (~500 ms)."""
        ts = time.monotonic() if now is None else now
        triggered = False
        if pressed and not self._prev_triangle_pressed:
            if (ts - self._last_bookmark_ts) >= self.bookmark_debounce_sec:
                self._last_bookmark_ts = ts
                with self._lock:
                    self._bookmark_pending = True
                triggered = True
        self._prev_triangle_pressed = pressed
        return triggered

    def consume_bookmark_event(self) -> bool:
        with self._lock:
            if self._bookmark_pending:
                self._bookmark_pending = False
                return True
            return False

    def process_estop_button(self, pressed: bool) -> bool:
        """Detect rising-edge E-Stop button press (Circle/B)."""
        triggered = False
        if pressed and not self._prev_estop_pressed:
            with self._lock:
                self._estop_pending = True
            triggered = True
        self._prev_estop_pressed = pressed
        return triggered

    def consume_estop_event(self) -> bool:
        with self._lock:
            if self._estop_pending:
                self._estop_pending = False
                return True
            return False

    def consume_disconnect_event(self) -> bool:
        with self._lock:
            if self._disconnect_pending:
                self._disconnect_pending = False
                return True
            return False





    def _log_pressed_buttons_on_connect(self) -> None:
        if self.joystick is None:
            return
        try:
            n = self.joystick.get_numbuttons()
            pressed = [i for i in range(n) if self.joystick.get_button(i)]
            print(f"[DUALSENSE] Baglandi (basili tus indeksleri: {pressed}) [SAHA TESTİNDE DOĞRULANACAK]")
        except Exception:
            print("[DUALSENSE] Baglandi")

    @staticmethod
    def apply_manual_deadzone(value: float, deadzone: float = 0.10) -> float:
        """Return 0.0 inside deadzone, otherwise pass normalized [-1.0, 1.0] value."""
        if abs(value) <= deadzone:
            return 0.0
        return max(-1.0, min(1.0, value))

    def process_stick_sample(
        self, raw_axes: Tuple[float, float, float, float]
    ) -> Tuple[bool, Tuple[float, float, float, float], bool]:
        """Override ONLY on Right Stick (> 0.12); Left Stick stays cooperative during flight."""
        override_fired = False
        with self._lock:
            auto_active = self._autonomous_active

        right_moved = any(abs(raw_axes[idx]) > self.deadzone for idx in (2, 3))
        if auto_active and right_moved:
            if not self._override_latched:
                self._override_latched = True
                override_fired = True
                with self._lock:
                    self._autonomous_active = False
        elif not right_moved:
            self._override_latched = False

        lx, ly, rx, ry = (
            self.apply_manual_deadzone(v, self.manual_deadzone) for v in raw_axes
        )
        is_active_manual = any(v != 0.0 for v in (lx, ly, rx, ry))
        with self._lock:
            self._latest_axes = (lx, ly, rx, ry)
            self._latest_manual_active = is_active_manual
            if override_fired:
                self._override_pending = True
        return (override_fired, (lx, ly, rx, ry), is_active_manual)

    @staticmethod
    def _normalize_evdev_axis(value: int, info: Any) -> float:
        span = float(info.max - info.min)
        if span <= 0:
            return 0.0
        return max(-1.0, min(1.0, 2.0 * (value - info.min) / span - 1.0))

    def _poll_evdev(self) -> Tuple[float, float, float, float, bool]:
        if evdev is None:
            return (0.0, 0.0, 0.0, 0.0, False)
        now = time.monotonic()
        if self._evdev_device is None:
            if now >= self._evdev_next_scan:
                self._evdev_next_scan = now + 2.0
                self._init_pygame_and_joystick()
            if self._evdev_device is None:
                return (0.0, 0.0, 0.0, 0.0, False)
        dev = self._evdev_device
        ec = evdev.ecodes
        axis_codes = (ec.ABS_X, ec.ABS_Y, ec.ABS_RX, ec.ABS_RY)
        try:
            try:
                for event in dev.read():
                    if event.type == ec.EV_ABS and event.code in axis_codes:
                        idx = axis_codes.index(event.code)
                        self._evdev_axes[idx] = self._normalize_evdev_axis(event.value, self._evdev_absinfo[event.code])
                    elif event.type == ec.EV_KEY:
                        if event.code == ec.BTN_EAST:
                            self.process_estop_button(bool(event.value))
                        elif event.code == ec.BTN_NORTH:
                            self.process_bookmark_button(bool(event.value))
            except BlockingIOError:
                pass
            override, axes, manual = self.process_stick_sample(tuple(self._evdev_axes))
            if override and self._on_override is not None:
                self._on_override()
            with self._lock:
                auto = self._autonomous_active
            if not auto:
                if manual or self._manual_was_active:
                    self._manual_was_active = manual
                    if self._on_manual_sticks is not None:
                        self._on_manual_sticks(*axes, manual)
            return (*axes, manual)
        except OSError:
            try:
                dev.close()
            except OSError:
                pass
            self._evdev_device = None
            self._evdev_absinfo = {}
            self._evdev_next_scan = now + 2.0
            self._evdev_axes = [0.0, 0.0, 0.0, 0.0]
            with self._lock:
                self._connected = False
                self._disconnect_pending = True
                self._latest_axes = (0.0, 0.0, 0.0, 0.0)
                self._latest_manual_active = False
            self._override_latched = False
            self._prev_estop_pressed = False
            self._prev_triangle_pressed = False
            if self._manual_was_active and self._on_manual_sticks is not None:
                self._on_manual_sticks(0.0, 0.0, 0.0, 0.0, False)
            self._manual_was_active = False
            return (0.0, 0.0, 0.0, 0.0, False)

    def _pygame_axis_indices(self, num_axes: int) -> Tuple[int, int, int, int]:
        """Return (lx, ly, rx, ry) axis indices; avoid Linux DualSense ABS_Z (L2=-1.0) on axis 2."""
        if (
            os.sys.platform.startswith("linux")
            and num_axes >= 5
            and self.joystick is not None
        ):
            name = ""
            if hasattr(self.joystick, "get_name"):
                try:
                    name = str(self.joystick.get_name() or "").lower()
                except Exception:
                    name = ""
            if any(label in name for label in ("dualsense", "wireless controller", "sony")):
                return (0, 1, 3, 4)
        return self._ANALOG_AXES

    def poll(self) -> Tuple[float, float, float, float, bool]:
        """Pump evdev (Linux preferred) or SDL2 events on the Main Thread."""
        self._poll_counter += 1
        if self._evdev_device is not None or pygame is None:
            return self._poll_evdev()
        try:
            pygame.event.pump()
            count = pygame.joystick.get_count()
            if count == 0:
                if self._connected or self._manual_was_active:
                    was_connected = self._connected
                    with self._lock:
                        self._connected = False
                        self._latest_axes = (0.0, 0.0, 0.0, 0.0)
                        self._latest_manual_active = False
                        if was_connected:
                            self._disconnect_pending = True
                    self.joystick = None
                    self._override_latched = False
                    self._prev_estop_pressed = False
                    if self._manual_was_active:
                        self._manual_was_active = False
                        if self._on_manual_sticks is not None:
                            self._on_manual_sticks(0.0, 0.0, 0.0, 0.0, False)
                # Re-probe every ~2 seconds for hot-plugged controllers
                if self._poll_counter % 120 == 0:
                    pygame.joystick.quit()
                    pygame.joystick.init()
                    if pygame.joystick.get_count() > 0:
                        self.joystick = pygame.joystick.Joystick(0)
                        self.joystick.init()
                        with self._lock:
                            self._connected = True
                        self._log_pressed_buttons_on_connect()
            elif self.joystick is None or not self.joystick.get_init():
                self.joystick = pygame.joystick.Joystick(0)
                self.joystick.init()
                with self._lock:
                    self._connected = True
                self._log_pressed_buttons_on_connect()

            if self.joystick is not None and self.joystick.get_init():
                num_axes = self.joystick.get_numaxes()
                axis_indices = self._pygame_axis_indices(num_axes)
                raw = tuple(
                    self.joystick.get_axis(idx) if idx < num_axes else 0.0
                    for idx in axis_indices
                )
                override_fired, (lx, ly, rx, ry), is_manual = self.process_stick_sample(
                    (raw[0], raw[1], raw[2], raw[3])
                )
                try:
                    num_btns = self.joystick.get_numbuttons()
                    tri_pressed = (
                        bool(self.joystick.get_button(self.triangle_button_index))
                        if self.triangle_button_index < num_btns
                        else False
                    )
                    estop_pressed = (
                        bool(self.joystick.get_button(self.estop_button_index))
                        if self.estop_button_index < num_btns
                        else False
                    )
                except Exception:
                    tri_pressed = False
                    estop_pressed = False
                self.process_bookmark_button(tri_pressed)
                self.process_estop_button(estop_pressed)

                if override_fired and self._on_override is not None:
                    self._on_override()

                with self._lock:
                    auto_now = self._autonomous_active

                if not auto_now:
                    if is_manual:
                        self._manual_was_active = True
                        if self._on_manual_sticks is not None:
                            self._on_manual_sticks(lx, ly, rx, ry, True)
                    elif self._manual_was_active:
                        self._manual_was_active = False
                        if self._on_manual_sticks is not None:
                            self._on_manual_sticks(0.0, 0.0, 0.0, 0.0, False)
                return (lx, ly, rx, ry, is_manual)
        except Exception:
            was_connected = self._connected
            with self._lock:
                self._connected = False
                self._latest_axes = (0.0, 0.0, 0.0, 0.0)
                self._latest_manual_active = False
                if was_connected:
                    self._disconnect_pending = True
            self.joystick = None
            self._override_latched = False
            self._prev_estop_pressed = False
            if self._manual_was_active:
                self._manual_was_active = False
                if self._on_manual_sticks is not None:
                    self._on_manual_sticks(0.0, 0.0, 0.0, 0.0, False)

        return (0.0, 0.0, 0.0, 0.0, False)

    def start(self) -> None:
        """No-op: polling is driven on the Main Thread via `poll()`."""

    def stop(self) -> None:
        """Clean up pygame/evdev joystick subsystem on exit."""
        if self._evdev_device is not None:
            try:
                self._evdev_device.close()
            except Exception:
                pass
            self._evdev_device = None
            self._evdev_absinfo = {}
        if pygame is not None:
            try:
                pygame.joystick.quit()
            except Exception:
                pass
