"""Regression tests for Pi phase 2/3 control and resource fixes."""
import asyncio
from collections import deque
from pathlib import Path
import threading
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from config import AppConfig
from core.blackbox import BlackBoxRecorder
from core.health_guard import HealthGuard
from core.pd_controller import PDController
from engine.flight_engine import FlightEngine
from server.app import create_app
from server.security import SESSION_COOKIE_NAME
from server import uploads


def test_intermediate_tick_retains_vertical_pd_and_user_input():
    pd = PDController(AppConfig(min_effective_stick=0.0))
    out = pd.compute(target_cx=640, target_cy=450, frame_height=720,
                     current_area=10000, target_area=10000, frame_width=1280,
                     joy_cx=1000, joy_cy=400, left_joy_cx=240, left_joy_cy=400,
                     user_ly=-.2, dt=.033)
    assert pd._last_throttle_pd != 0
    interim = pd.step_slew_only(.016, 1000, 400, 240, 400, user_ly=-.2)
    assert interim.left_touch_y == out.left_touch_y
    pd.sync_slew_to_zero()
    assert pd._last_throttle_pd == 0
    pd._last_throttle_pd = 10
    pd.reset()
    assert pd._last_throttle_pd == 0


def test_yaw_search_returns_slew_limited_right_stick():
    pd = PDController(AppConfig(min_effective_stick=0.0))
    pd._prev_roll_offset, pd._prev_pitch_offset = 25.0, -20.0
    out = pd.compute_yaw_search(1, .2, .016, 1000, 400, 240, 400)
    assert 0 < out.roll_offset < 25
    assert -20 < out.pitch_offset < 0
    assert out.touch_x > 1000 and out.touch_y > 400
    assert out.post_slew_roll == out.roll_offset and out.post_slew_pitch == out.pitch_offset


def test_defaults_user_deadzone_and_explicit_override(tmp_path):
    config = AppConfig(calibration_profile_path=str(tmp_path / 'absent.json'), min_effective_stick=0.0,
                       circle_feedforward_yaw_gain=.65, deadzone_x_px=18.0)
    defaults = AppConfig()
    assert (defaults.min_effective_stick, defaults.circle_feedforward_yaw_gain, defaults.deadzone_x_px) == (.15, .22, 6.0)
    defaults.calibration_profile_path = str(tmp_path / 'default-absent.json')
    default_engine = FlightEngine(defaults, load_models_async=False, start_workers=False)
    try:
        assert default_engine.pd.min_effective_stick == defaults.min_effective_stick
        assert default_engine.config.circle_feedforward_yaw_gain == defaults.circle_feedforward_yaw_gain
        assert default_engine.pd.deadzone_x_px == defaults.deadzone_x_px
    finally:
        default_engine.shutdown()
    engine = FlightEngine(config, load_models_async=False, start_workers=False)
    try:
        assert (engine.pd.min_effective_stick, engine.config.circle_feedforward_yaw_gain, engine.pd.deadzone_x_px) == (0.0, .65, 18.0)
        engine._apply_settings_dict({'deadzone_x_px': 12.0}, save=False)
        engine._apply_center_lock_tuning()
        assert engine.pd.deadzone_x_px == 12.0
    finally:
        engine.shutdown()


def test_upload_stream_writes_incrementally_and_endpoint_cleans_on_413(tmp_path):
    async def run():
        async def chunks():
            yield b'h' * 65536
            pending = list(tmp_path.glob('.upload-*'))
            assert len(pending) == 1 and pending[0].stat().st_size == 65536
            yield b'world'
        with patch.object(uploads, 'validate_media_file', return_value=True):
            ok, name, reason = await uploads.save_async_streamed_upload(tmp_path, 'demo.mp4', chunks())
        assert ok and reason == 'ok' and (tmp_path / name).read_bytes() == b'h' * 65536 + b'world'
        assert not list(tmp_path.glob('.upload-*'))
    asyncio.run(run())
    engine = MagicMock()
    engine.get_latest_raw_frame.return_value = (None, 0, 0)
    token = 'test-phase23-secret'
    app = create_app(engine, port=80, session_token=token, upload_dir=tmp_path)
    with patch.object(uploads, 'MAX_UPLOAD_BYTES', 4), TestClient(app) as client:
        client.cookies.set(SESSION_COOKIE_NAME, token)
        resp = client.post('/api/demo/upload?filename=clip.mp4', content=b'12345', headers={'host':'localhost'})
        assert resp.status_code == 413
    assert not list(tmp_path.glob('.upload-*'))


@pytest.mark.parametrize('millidegrees,expected', [(64000,'NOMINAL(64C)'), (65000,'FAIR(65C)'), (75000,'SERIOUS(75C)'), (82000,'CRITICAL(82C)')])
def test_linux_thermal_and_missing_sensor(millidegrees, expected):
    bb = BlackBoxRecorder(AppConfig())
    with patch('core.blackbox.platform.system', return_value='Linux'), patch.object(Path, 'read_text', return_value=str(millidegrees)):
        assert bb._poll_thermal_1hz(5) == expected
    with patch('core.blackbox.platform.system', return_value='Linux'), patch.object(Path, 'read_text', side_effect=OSError):
        assert bb._poll_thermal_1hz(7) == 'UNKNOWN'


def test_oscillation_window_matches_1_5_seconds():
    h = deque()
    for t, val in [(0, 5), (.4, -5), (.8, 5)]:
        assert not BlackBoxRecorder._check_oscillation(h, val, t)
    assert BlackBoxRecorder._check_oscillation(h, -5, 1.5)
    assert not BlackBoxRecorder._check_oscillation(h, 0, 1.51)


def test_cli_linux_message_is_pi_specific():
    with patch('core.health_guard.sys.platform', 'linux'), patch('core.health_guard.shutil.which', return_value=None):
        alert = HealthGuard.check_cli_tools()
    assert alert is not None and 'apt install adb' in alert.instruction
    assert 'README_PI.md' in alert.instruction and 'scrcpy 3.1+' in alert.instruction


def test_auto_calibration_does_not_block_health_endpoint(tmp_path):
    entered, release = threading.Event(), threading.Event()
    engine = MagicMock()
    engine.get_latest_raw_frame.return_value = (None, 0, 0)
    def calibrate():
        entered.set()
        if not release.wait(3):
            raise TimeoutError('test calibration timeout')
        return {'ok': True}
    engine.auto_calibrate_from_frame.side_effect = calibrate
    token = 'test-phase23-calibration'
    app = create_app(engine, port=80, session_token=token, upload_dir=tmp_path)
    with TestClient(app) as client:
        client.cookies.set(SESSION_COOKIE_NAME, token)
        responses = []
        thread = threading.Thread(target=lambda: responses.append(client.post('/api/calibrate/auto', headers={'host':'localhost'})))
        thread.start()
        try:
            assert entered.wait(2)
            response = client.get('/health', headers={'host':'localhost'})
            assert response.status_code == 200
        finally:
            release.set()
            thread.join(4)
        assert len(responses) == 1 and responses[0].json()['ok']


def test_capture_worker_starts_lazily_and_lan_preview_is_20fps(tmp_path):
    with patch('engine.flight_engine.CaptureWorker') as capture, \
         patch('engine.flight_engine.InferenceWorker'), \
         patch('engine.flight_engine.HealthPollWorker'), \
         patch('engine.flight_engine.DualSenseGuard'), \
         patch('engine.flight_engine.ScrcpyManager') as scrcpy, \
         patch.object(FlightEngine, 'start_watchdog'), \
         patch.object(FlightEngine, '_publish_snapshot'):
        scrcpy.return_value.start_live_scrcpy.return_value = True
        config = AppConfig(calibration_profile_path=str(tmp_path / 'absent.json'))
        engine = FlightEngine(config, start_workers=True, load_models_async=False)
        try:
            capture.return_value.start.assert_not_called()
            assert engine.frame_source.start()
            capture.return_value.start.assert_called_once_with()
        finally:
            engine.shutdown()
    with patch('server.app.PreviewEncoder') as encoder:
        create_app(MagicMock(), port=80, session_token='x', allow_lan=True)
        assert encoder.call_args.kwargs['target_fps'] == 20.0


def test_linux_loop_wait_is_interruptible(tmp_path):
    cfg = AppConfig(calibration_profile_path=str(tmp_path / 'absent.json'))
    engine = FlightEngine(cfg, start_workers=False, load_models_async=False)
    stop = MagicMock()
    stop.is_set.side_effect = [False, True]
    try:
        engine._stop_event = stop
        with patch('engine.flight_engine.sys.platform', 'linux'), patch.object(engine, 'step_tick'), patch.object(engine, 'status_tick'):
            engine.run_loop()
        stop.wait.assert_called_once()
        assert stop.wait.call_args.args[0] > 0
    finally:
        engine.shutdown()


def test_upload_disconnect_cleans_temporary_file(tmp_path):
    async def run():
        async def broken_stream():
            yield b'partial data'
            raise ConnectionError('client disconnected')
        ok, _, reason = await uploads.save_async_streamed_upload(tmp_path, 'demo.mp4', broken_stream())
        assert not ok and reason == 'write_failed'
        assert not list(tmp_path.iterdir())
    asyncio.run(run())
