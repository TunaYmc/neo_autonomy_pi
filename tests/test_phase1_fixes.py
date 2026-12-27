"""Phase 1 regression tests: safety, ADB touch release, DualSense, frame source, WS, engine, signals."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import struct
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from config import AppConfig
from core.adb_bridge import ADBBridge
from core.dualsense_guard import DualSenseGuard
from core.health_guard import Alert
from engine.flight_engine import FlightEngine
from engine.frame_source import DirectStreamSource
from engine.commands import Command
from server.app import create_app


class Phase1ADBBridgeTests(unittest.TestCase):
    def _make_bridge(self) -> ADBBridge:
        return ADBBridge()

    def test_dual_to_single_touch_releases_both_pointers_first(self) -> None:
        bridge = self._make_bridge()
        bridge._phys_long = 2000
        bridge._phys_short = 1000
        sent_packets: list[bytes] = []

        class FakeSock:
            def sendall(self, data: bytes) -> None:
                sent_packets.append(data)

            def close(self) -> None:
                pass

        bridge._scrcpy_ctrl_sock = FakeSock()
        bridge._dual_touch_active = True
        bridge._scrcpy_last_left = (300, 700)
        bridge._scrcpy_last_right = (1700, 700)

        ok = bridge.send_touch_move(500, 350, 1000, 500, autonomous=True)
        self.assertTrue(ok)
        self.assertFalse(bridge._dual_touch_active)
        # Stream of 3 packets: ACTION_UP pointer 0, ACTION_UP pointer 1, ACTION_DOWN pointer 0
        raw = b"".join(sent_packets)
        fmt = ">bbQIIHHHII"
        psz = struct.calcsize(fmt)
        self.assertEqual(len(raw), 3 * psz)
        up0 = struct.unpack_from(fmt, raw, 0)
        up1 = struct.unpack_from(fmt, raw, psz)
        down0 = struct.unpack_from(fmt, raw, 2 * psz)
        self.assertEqual(up0[1], 1)  # ACTION_UP
        self.assertEqual(up0[2], 0)  # pointer 0
        self.assertEqual(up1[1], 1)  # ACTION_UP
        self.assertEqual(up1[2], 1)  # pointer 1
        self.assertEqual(down0[1], 0)  # ACTION_DOWN for single-touch

    def test_release_touch_releases_dual_even_when_single_fails(self) -> None:
        bridge = self._make_bridge()
        bridge._touch_active = True
        bridge._dual_touch_active = True
        bridge._scrcpy_single_active = False
        bridge._touch_device = "/dev/input/event99"

        calls: list[str] = []

        def fake_write(cmd: str, reset_touch_flags: bool = True) -> bool:
            calls.append(cmd)
            if "motionevent UP" in cmd:
                return False
            return True

        with (
            mock.patch.object(bridge, "_write_cmd_locked", side_effect=fake_write),
            mock.patch("core.adb_bridge.time.sleep"),
        ):
            ok = bridge.release_touch(emergency=True)

        self.assertFalse(ok)
        self.assertFalse(bridge._dual_touch_active)
        self.assertTrue(any("motionevent UP" in c for c in calls))
        self.assertTrue(any("sendevent /dev/input/event99" in c for c in calls))

    def test_unknown_screen_size_uses_frame_dimensions_not_2800x1260(self) -> None:
        bridge = self._make_bridge()
        bridge._phys_long = None
        bridge._phys_short = None
        sent_packets: list[bytes] = []

        class FakeSock:
            def sendall(self, data: bytes) -> None:
                sent_packets.append(data)

            def close(self) -> None:
                pass

        bridge._scrcpy_ctrl_sock = FakeSock()
        ok = bridge.send_touch_move(640, 360, 1280, 720, autonomous=True)
        self.assertTrue(ok)
        self.assertEqual(len(sent_packets), 1)
        pkt = struct.unpack(">bbQIIHHHII", sent_packets[0])
        # Coordinates must use frame_w/frame_h (1280x720), not 2800x1260
        self.assertEqual(pkt[3], 640)
        self.assertEqual(pkt[4], 360)
        self.assertEqual(pkt[5], 1280)
        self.assertEqual(pkt[6], 720)


class Phase1DualSenseTests(unittest.TestCase):
    def test_linux_pygame_dualsense_axis_mapping_ignores_l2_axis2(self) -> None:
        guard = DualSenseGuard(AppConfig())

        class FakeJoystick:
            def get_name(self) -> str:
                return "Sony Interactive Entertainment DualSense Wireless Controller"

            def get_numaxes(self) -> int:
                return 6

            def get_axis(self, idx: int) -> float:
                # Axis 2 is L2 trigger resting at -1.0; Axis 3/4 are right stick at 0.0
                return {0: 0.0, 1: 0.0, 2: -1.0, 3: 0.0, 4: 0.0, 5: -1.0}[idx]

            def get_numbuttons(self) -> int:
                return 10

            def get_button(self, _idx: int) -> int:
                return 0

        fake_pygame = types.SimpleNamespace(
            error=RuntimeError,
            event=types.SimpleNamespace(pump=lambda: None),
        )
        guard._joystick = FakeJoystick()
        guard._evdev_device = None
        guard._connected = True
        guard._autonomous_active = True

        with (
            mock.patch("core.dualsense_guard.pygame", fake_pygame),
            mock.patch("core.dualsense_guard.os.sys.platform", "linux"),
        ):
            lx, ly, rx, ry, active = guard.poll()

        self.assertEqual((lx, ly, rx, ry), (0.0, 0.0, 0.0, 0.0))
        self.assertFalse(active)
        self.assertFalse(guard.consume_override_event())

    def test_evdev_preferred_on_linux_when_available(self) -> None:
        guard = DualSenseGuard(AppConfig())
        with (
            mock.patch("core.dualsense_guard.os.name", "posix"),
            mock.patch("core.dualsense_guard.os.sys.platform", "linux"),
            mock.patch("core.dualsense_guard.evdev", object()),
            mock.patch.object(guard, "_try_init_evdev", return_value=True) as init_evdev,
            mock.patch("core.dualsense_guard.pygame") as fake_pygame,
        ):
            guard._init_pygame_and_joystick()

        init_evdev.assert_called_once()
        fake_pygame.joystick.get_count.assert_not_called()

    def test_poll_exception_triggers_disconnect_and_releases_manual_sticks(self) -> None:
        releases: list[tuple[float, float, float, float, bool]] = []
        guard = DualSenseGuard(
            AppConfig(),
            on_manual_sticks=lambda lx, ly, rx, ry, a: releases.append((lx, ly, rx, ry, a)),
        )

        class BrokenJoystick:
            def get_name(self) -> str:
                return "DualSense"

            def get_numaxes(self) -> int:
                raise RuntimeError("controller unplugged")

        fake_pygame = types.SimpleNamespace(
            error=RuntimeError,
            event=types.SimpleNamespace(pump=lambda: None),
        )
        guard._joystick = BrokenJoystick()
        guard._evdev_device = None
        guard._connected = True
        guard._manual_was_active = True
        guard._latest_axes = (0.5, 0.5, 0.5, 0.5)
        guard._latest_manual_active = True

        with mock.patch("core.dualsense_guard.pygame", fake_pygame):
            res = guard.poll()

        self.assertEqual(res, (0.0, 0.0, 0.0, 0.0, False))
        self.assertFalse(guard._connected)
        self.assertTrue(guard.consume_disconnect_event())
        self.assertEqual(releases, [(0.0, 0.0, 0.0, 0.0, False)])


class Phase1FrameSourceTests(unittest.TestCase):
    def test_drain_proc_output_keeps_tail_and_closes_stream(self) -> None:
        src = DirectStreamSource()
        lines = [f"line-{i}\n".encode("utf-8") for i in range(30)]

        class FakeStream:
            def __init__(self) -> None:
                self._idx = 0
                self.closed = False

            def readline(self) -> bytes:
                if self._idx >= len(lines):
                    return b""
                out = lines[self._idx]
                self._idx += 1
                return out

            def close(self) -> None:
                self.closed = True

        stream = FakeStream()
        src._drain_proc_output(stream)
        self.assertTrue(stream.closed)
        self.assertEqual(len(src._proc_output_tail), 20)
        self.assertEqual(src._proc_output_tail[-1], "line-29")

    def test_cleanup_transport_closes_proc_streams_and_removes_forward(self) -> None:
        src = DirectStreamSource()
        proc = mock.MagicMock()
        proc.poll.return_value = None
        proc.stdout = mock.MagicMock()
        proc.stderr = mock.MagicMock()
        sock = mock.MagicMock()
        src._proc = proc
        src._sock = sock
        src._fwd_port = 27183

        with (
            mock.patch("engine.frame_source.shutil.which", return_value="/usr/bin/adb"),
            mock.patch("engine.frame_source.subprocess.run") as sub_run,
        ):
            src._cleanup_transport()

        sock.close.assert_called_once()
        proc.terminate.assert_called_once()
        proc.wait.assert_called_once()
        proc.stdout.close.assert_called_once()
        proc.stderr.close.assert_called_once()
        sub_run.assert_called_once()
        self.assertEqual(sub_run.call_args[0][0], ["/usr/bin/adb", "forward", "--remove", "tcp:27183"])


class Phase1ServerTests(unittest.TestCase):
    def test_sender_loop_timeout_triggers_controller_disconnect(self) -> None:
        from starlette.testclient import TestClient

        cfg = AppConfig()
        engine = mock.MagicMock()
        engine.config = cfg
        engine.get_state_snapshot.return_value = {"seq": 1}
        engine.get_pending_events.return_value = []
        engine.get_pending_acks.return_value = []
        engine.is_controller_connected = True
        engine.get_latest_jpeg.return_value = (b"", 0)
        engine.demo_source = mock.MagicMock(is_demo_mode=False)

        app = create_app(engine, port=8000, session_token="testtoken", allow_lan=False)
        client = TestClient(app)

        disconnect_calls = []
        engine.on_controller_disconnected.side_effect = lambda: disconnect_calls.append(1)

        orig_wait_for = asyncio.wait_for

        async def selective_timeout(coro, timeout=None, *args, **kwargs):
            if timeout == 0.5:
                coro.close()
                raise asyncio.TimeoutError()
            return await orig_wait_for(coro, timeout=timeout, *args, **kwargs)

        with mock.patch("server.app.asyncio.wait_for", side_effect=selective_timeout):
            client.get("/?token=testtoken", headers={"host": "127.0.0.1:8000"}, follow_redirects=False)
            with client.websocket_connect(
                "/ws",
                headers={"origin": "http://127.0.0.1:8000", "host": "127.0.0.1:8000"},
            ) as ws:
                try:
                    ws.receive_text()
                except Exception:
                    pass

        self.assertGreaterEqual(len(disconnect_calls), 1)


class Phase1EngineAndSignalTests(unittest.TestCase):
    def _make_engine(self, tmpdir: str) -> FlightEngine:
        cfg = AppConfig()
        cfg.calibration_profile_path = str(Path(tmpdir) / "cal.json")
        cfg.blackbox_logs_dir = str(Path(tmpdir) / "bb_logs")
        engine = FlightEngine(cfg)
        return engine

    def test_duplicate_frame_does_not_refresh_health_timestamp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            engine = self._make_engine(tmp)
            try:
                frame = np.zeros((360, 640, 3), dtype=np.uint8)
                engine.frame_source = mock.MagicMock()
                engine.frame_source.last_frame_is_stale = False
                engine.frame_source.last_fresh_frame_ts = 0.0
                engine.frame_source.dropped_frames = 0
                engine.frame_source.get_latest_frame_with_ts.return_value = (True, frame, 100.0)
                engine.dualsense = mock.MagicMock()
                engine.dualsense.poll.return_value = (0.0, 0.0, 0.0, 0.0, False)
                engine.dualsense.consume_estop_event.return_value = False
                engine.dualsense.consume_disconnect_event.return_value = False
                engine.dualsense.consume_override_event.return_value = False
                engine.dualsense.consume_bookmark_event.return_value = False
                engine.demo_source = mock.MagicMock(is_demo_mode=False)

                with mock.patch.object(engine.health, "mark_frame_received") as mark_rx:
                    engine.step_tick()
                    engine.step_tick()
                    self.assertEqual(mark_rx.call_count, 1)
                    # A truly new timestamp refreshes again
                    engine.frame_source.get_latest_frame_with_ts.return_value = (True, frame, 101.0)
                    engine.step_tick()
                    self.assertEqual(mark_rx.call_count, 2)
            finally:
                engine.shutdown()

    def test_clear_critical_overlay_and_critical_health_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            engine = self._make_engine(tmp)
            try:
                engine._step = 4
                engine._flight_mode = "FOLLOW"
                engine._last_frame_w = 640
                engine._last_frame_h = 360
                engine.tracker.locked_track_id = 1
                engine.demo_source = mock.MagicMock(is_demo_mode=False)
                engine.frame_source = mock.MagicMock(
                    last_frame_is_stale=False, last_fresh_frame_ts=0.0, dropped_frames=0
                )

                # While critical health persists, toggle tracking and clear must fail
                crit = Alert("critical", "Batarya Kritik", "Şarj kritik seviyede.")
                with (
                    mock.patch.object(type(engine.tracker), "models_ready", new_callable=mock.PropertyMock, return_value=True),
                    mock.patch.object(engine.health_worker, "get_latest", return_value=(None, crit)),
                    mock.patch.object(engine.inference_worker, "get_error_stats", return_value=(0, 0, False, "")),
                ):
                    ack_start = engine._cmd_toggle_tracking(1)
                    self.assertFalse(ack_start.ok)
                    self.assertEqual(ack_start.reason, "critical_health_active")

                    engine._critical_overlay = "Eski uyarı"
                    ack_clear = engine._handle_command(Command(2, "clear_critical_overlay", {}))
                    self.assertFalse(ack_clear.ok)
                    self.assertEqual(ack_clear.reason, "critical_condition_persists")
                    self.assertEqual(engine._critical_overlay, "Eski uyarı")

                # Once healthy, clear succeeds
                ok_alert = Alert("info", "OK", "")
                with (
                    mock.patch.object(engine.health_worker, "get_latest", return_value=(None, ok_alert)),
                    mock.patch.object(engine.inference_worker, "get_error_stats", return_value=(0, 0, False, "")),
                ):
                    ack_clear2 = engine._handle_command(Command(3, "clear_critical_overlay", {}))
                    self.assertTrue(ack_clear2.ok)
                    self.assertEqual(engine._critical_overlay, "")
            finally:
                engine.shutdown()

    def test_dualsense_disconnect_during_manual_touch_releases_adb(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            engine = self._make_engine(tmp)
            try:
                engine.frame_source = mock.MagicMock(
                    last_frame_is_stale=False, last_fresh_frame_ts=0.0, dropped_frames=0
                )
                engine.frame_source.get_latest_frame_with_ts.return_value = (False, None, 0.0)
                engine.dualsense = mock.MagicMock()
                engine.dualsense.poll.return_value = (0.0, 0.0, 0.5, 0.0, True)
                engine.dualsense.consume_estop_event.return_value = False
                engine.dualsense.consume_disconnect_event.return_value = True
                engine.dualsense.consume_override_event.return_value = False
                engine.dualsense.consume_bookmark_event.return_value = False
                engine.demo_source = mock.MagicMock(is_demo_mode=False)

                with mock.patch.object(engine.adb, "release_touch", return_value=True) as rel:
                    engine.step_tick()
                rel.assert_called_once_with(emergency=True)
            finally:
                engine.shutdown()

    def test_signal_handler_sets_flags_without_calling_locking_estop(self) -> None:
        import web_main

        fake_engine = mock.MagicMock()
        fake_engine._estop_flag = threading.Event()
        fake_engine._stop_event = threading.Event()
        fake_engine._shutdown_requested = False

        with mock.patch.object(web_main, "_ACTIVE_ENGINE", fake_engine):
            web_main._signal_handler(15, None)

        self.assertTrue(fake_engine._estop_flag.is_set())
        self.assertTrue(fake_engine._stop_event.is_set())
        self.assertTrue(fake_engine._shutdown_requested)
        fake_engine.request_emergency_stop.assert_not_called()


if __name__ == "__main__":
    unittest.main()
