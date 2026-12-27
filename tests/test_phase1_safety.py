"""Regression tests for Pi flight safety and reconnect behavior."""
import signal
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from config import AppConfig
from core.adb_bridge import ADBBridge
from core.vision_tracker import Detection, VisionTracker
import core.dualsense_guard as ds_module
import web_main


def test_coast_kalman_predicts_only_frame_intervals():
    tracker = VisionTracker(AppConfig(), load_model=False)
    det = Detection(track_id=1, cls_id=0, label="person", conf=.9, x1=20, y1=20, x2=100, y2=180)
    tracker.select_target_at(50, 50, [det])
    tracker.evaluate_detections([det], now=10.0)
    tracker._kalman.vx = 60.0
    with patch.object(tracker._kalman, 'predict', wraps=tracker._kalman.predict) as predict:
        for i in range(1, 11):
            tracker.evaluate_detections([], now=10.0 + i * .033)
    steps = [call.args[0] for call in predict.call_args_list]
    assert len(steps) == 10
    assert all(abs(dt - .033) < 1e-6 for dt in steps)
    assert abs(sum(steps) - .33) < 1e-6


def test_control_bridge_cooldown_and_explicit_reset():
    bridge = ADBBridge()
    with patch('core.adb_bridge.time.monotonic') as clock, patch.object(bridge, '_find_scrcpy_server_and_version', return_value=None) as find:
        clock.return_value = 100.0
        assert not bridge.start_scrcpy_control_bridge()
        assert not bridge.start_scrcpy_control_bridge()
        assert find.call_count == 1
        clock.return_value = 103.1
        assert not bridge.start_scrcpy_control_bridge()
        assert find.call_count == 2
        bridge.reset_control_bridge_retry()
        assert not bridge.start_scrcpy_control_bridge()
        assert find.call_count == 3


def test_evdev_sticks_override_buttons_and_disconnect():
    ec = SimpleNamespace(EV_ABS=3, EV_KEY=1, ABS_X=0, ABS_Y=1, ABS_RX=3, ABS_RY=4, BTN_EAST=305, BTN_NORTH=307)
    info = SimpleNamespace(min=0, max=255, value=128)
    device = MagicMock(name='DualSense')
    device.name = 'DualSense Wireless Controller'
    device.absinfo.return_value = info
    device.capabilities.return_value = {ec.EV_ABS: [ec.ABS_X, ec.ABS_Y, ec.ABS_RX, ec.ABS_RY], ec.EV_KEY: [ec.BTN_EAST]}
    device.read.side_effect = [
        [SimpleNamespace(type=ec.EV_ABS, code=ec.ABS_RX, value=255),
         SimpleNamespace(type=ec.EV_KEY, code=ec.BTN_EAST, value=1),
         SimpleNamespace(type=ec.EV_KEY, code=ec.BTN_NORTH, value=1)],
        OSError('disconnected'),
    ]
    fake = SimpleNamespace(ecodes=ec, list_devices=lambda: ['/dev/input/event0'], InputDevice=lambda path: device)
    with patch.object(ds_module, 'pygame', None), patch.object(ds_module, 'evdev', fake):
        guard = ds_module.DualSenseGuard()
        guard.set_autonomous_active(True)
        sample = guard.poll()
        assert sample[2] == 1.0 and sample[4]
        assert guard.consume_override_event()
        assert guard.consume_estop_event()
        assert guard.consume_bookmark_event()
        assert device.absinfo.call_count == 4
        assert guard.poll() == (0.0, 0.0, 0.0, 0.0, False)
        assert guard.consume_disconnect_event()
        assert not guard.is_connected()
        device.close.assert_called_once()


def test_signal_handler_only_requests_shutdown():
    engine = MagicMock()
    with patch.object(web_main, '_ACTIVE_ENGINE', engine):
        web_main._signal_handler(signal.SIGTERM, None)
    engine.request_emergency_stop.assert_called_once_with()
    engine.adb.release_touch.assert_not_called()
    assert engine._shutdown_requested is True
    engine._stop_event.set.assert_called_once_with()


def test_pose_disabled_and_old_settings_ignored(tmp_path):
    import json
    from engine.flight_engine import FlightEngine

    profile = tmp_path / 'profile.json'
    profile.write_text(json.dumps({'advanced_settings': {'rth_enabled': True, 'enable_pose_model': True, 'dualsense_rth_button': 7}}))
    config = AppConfig(enable_pose_model=True, calibration_profile_path=str(profile))
    with patch('engine.flight_engine.DualSenseGuard') as gamepad:
        gamepad.return_value.is_connected.return_value = False
        engine = FlightEngine(config, load_models_async=False, start_workers=False)
        try:
            assert not engine.config.enable_pose_model
            assert not hasattr(engine.config, 'rth_enabled')
            assert not hasattr(engine.config, 'dualsense_rth_button')
            try:
                engine.tracker.set_active_model_mode('pose')
            except ValueError:
                pass
            else:
                raise AssertionError('pose mode must be rejected')
        finally:
            engine.shutdown()


def test_evdev_selects_only_gamepad_and_skips_broken_interfaces():
    ec = SimpleNamespace(EV_ABS=3, EV_KEY=1, ABS_X=0, ABS_Y=1, ABS_RX=3, ABS_RY=4, BTN_EAST=305, BTN_NORTH=307)
    info = SimpleNamespace(min=0, max=255, value=128)
    touchpad = MagicMock()
    touchpad.name = 'Sony DualSense Wireless Controller Touchpad'
    motion = MagicMock()
    motion.name = 'Sony DualSense Wireless Controller Motion Sensors'
    malformed = MagicMock()
    malformed.name = 'Sony DualSense Wireless Controller'
    malformed.capabilities.side_effect = OSError('device disappeared')
    wrong_caps = MagicMock()
    wrong_caps.name = 'Sony DualSense Wireless Controller'
    wrong_caps.capabilities.return_value = {ec.EV_ABS: [ec.ABS_X, ec.ABS_Y], ec.EV_KEY: [ec.BTN_EAST]}
    bad_abs = MagicMock()
    bad_abs.name = 'Sony DualSense Wireless Controller'
    bad_abs.capabilities.return_value = {ec.EV_ABS: [ec.ABS_X, ec.ABS_Y, ec.ABS_RX, ec.ABS_RY], ec.EV_KEY: [ec.BTN_EAST]}
    bad_abs.absinfo.side_effect = OSError('axis unavailable')
    gamepad = MagicMock()
    gamepad.name = 'Sony DualSense Wireless Controller'
    gamepad.capabilities.return_value = {
        ec.EV_ABS: [(ec.ABS_X, info), ec.ABS_Y, (ec.ABS_RX, info), ec.ABS_RY],
        ec.EV_KEY: [(ec.BTN_EAST, None), ec.BTN_NORTH],
    }
    gamepad.absinfo.return_value = info
    gamepad.read.return_value = [SimpleNamespace(type=ec.EV_ABS, code=ec.ABS_RX, value=255)]
    devices = {'touch': touchpad, 'motion': motion, 'broken': malformed, 'wrong': wrong_caps, 'bad_abs': bad_abs, 'gamepad': gamepad}
    def open_device(path):
        if path == 'unavailable':
            raise PermissionError('permission denied')
        return devices[path]
    fake = SimpleNamespace(ecodes=ec, list_devices=lambda: ['touch', 'motion', 'unavailable', 'broken', 'wrong', 'bad_abs', 'gamepad'], InputDevice=open_device)
    with patch.object(ds_module, 'pygame', None), patch.object(ds_module, 'evdev', fake):
        guard = ds_module.DualSenseGuard()
        try:
            assert guard.is_connected() and guard._evdev_device is gamepad
            for dev in (touchpad, motion, malformed, wrong_caps, bad_abs):
                dev.close.assert_called_once_with()
            gamepad.close.assert_not_called()
            assert guard.poll()[2] == 1.0
            assert guard.poll()[2] == 1.0
            assert gamepad.absinfo.call_count == 4
        finally:
            guard.stop()
