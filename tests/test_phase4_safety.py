"""Regression tests for phase 4 control, socket and visual tracker safety."""
import struct
import threading
import time
from unittest.mock import patch

import numpy as np

from config import AppConfig
from core.adb_bridge import ADBBridge
from core.pd_controller import PDController
from core.vision_tracker import Detection, VisionTracker


def _det(track_id=1, x=300):
    return Detection(track_id=track_id, cls_id=0, label='person', conf=.9,
                     x1=x, y1=100, x2=x + 120, y2=300)


def test_hybrid_mil_scaled_and_runs_without_state_lock():
    vt = VisionTracker(AppConfig(), load_model=False)
    vt._last_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    calls = []
    class FakeTracker:
        def init(self, frame, box):
            assert not vt._lock._is_owned()
            calls.append(('init', frame.shape, box))
        def update(self, frame):
            assert not vt._lock._is_owned()
            calls.append(('update', frame.shape))
            return True, calls[0][2]
    with patch.object(vt, '_create_csrt_tracker', return_value=FakeTracker()), \
         patch.object(vt, '_compare_hsv_hist', return_value=1.0):
        vt.select_target_at(350, 150, [_det()])
        vt.evaluate_detections([_det()], now=10.0)
        out = vt.evaluate_detections([], now=10.1)
    assert [c[0] for c in calls] == ['init', 'update']
    assert all(c[1][:2] == (360, 640) for c in calls)
    assert out.track_state == 'VISUAL_FALLBACK'
    assert abs(out.locked_target.cx - _det().cx) < 3


def test_slow_hybrid_result_discarded_after_target_change():
    vt = VisionTracker(AppConfig(), load_model=False)
    vt._last_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    started, release = threading.Event(), threading.Event()
    class SlowTracker:
        def init(self, frame, box): pass
        def update(self, frame):
            started.set()
            assert release.wait(3)
            return True, (157, 62, 45, 75)
    with patch.object(vt, '_create_csrt_tracker', return_value=SlowTracker()):
        vt.select_target_at(350, 150, [_det()])
        vt.evaluate_detections([_det()], now=10.0)
        thread = threading.Thread(target=lambda: vt.evaluate_detections([], now=10.1))
        thread.start()
        try:
            assert started.wait(1)
            start = time.monotonic()
            vt.select_target_at(650, 150, [_det(2, 600)])
            assert time.monotonic() - start < .5
        finally:
            release.set()
            thread.join(3)
        assert not thread.is_alive() and vt.locked_track_id == 2
        assert vt._smooth_cx == _det(2, 600).cx


def test_single_to_dual_releases_pointer_zero_and_disconnect_resets_state():
    bridge = ADBBridge()
    class Socket:
        def __init__(self): self.sent = []
        def sendall(self, packet): self.sent.append(packet)
        def close(self): pass
    sock = Socket()
    bridge._scrcpy_ctrl_sock = sock
    assert bridge.send_touch_move(100, 200)[0]
    assert bridge.send_dual_touch((300, 400), (900, 400))
    packets = [struct.unpack('>BBqiiHHHii', chunk) for chunk in (sock.sent[0], sock.sent[1], sock.sent[2][:32], sock.sent[2][32:])]
    assert [(p[1], p[2], p[7]) for p in packets] == [(0, 0, 65535), (1, 0, 0), (0, 0, 65535), (0, 1, 65535)]
    bridge._scrcpy_single_active = bridge._touch_active = True
    with bridge._lock:
        bridge._on_scrcpy_ctrl_disconnected_locked()
    replacement = Socket()
    bridge._scrcpy_ctrl_sock = replacement
    assert bridge.send_touch_move(150, 250)[0]
    assert struct.unpack('>BBqiiHHHii', replacement.sent[0])[1] == 0
    bridge._scrcpy_ctrl_sock = None


def test_pd_compute_uses_real_inference_dt_and_yaw_search_deadzone():
    pd = PDController(AppConfig(min_effective_stick=.15))
    pd.set_mode('CIRCLE')
    for _ in range(10):
        pd.compute(target_cx=640, current_area=10000, target_area=10000,
                   frame_width=1280, joy_cx=1000, joy_cy=400, left_joy_cx=240, left_joy_cy=400, dt=.1)
    assert abs(pd._circle_elapsed_sec - 1.0) < 1e-6
    with patch.object(pd, '_compensate_deadzone', wraps=pd._compensate_deadzone) as comp:
        out = pd.compute_yaw_search(1, .25, .05, 1000, 400, 240, 400)
    assert comp.call_count == 3
    expected = pd._compensate_deadzone(out.yaw_offset, float(pd.left_max_radius), pd.left_max_radius * pd.speed_limit_pct)
    assert out.left_touch_x == round(240 + expected)


def test_slow_hybrid_init_does_not_lock_state_and_stale_init_is_discarded():
    vt = VisionTracker(AppConfig(), load_model=False)
    vt._last_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    started, release = threading.Event(), threading.Event()
    class SlowInit:
        def init(self, frame, box):
            started.set()
            assert release.wait(3)
        def update(self, frame):
            return False, (0, 0, 0, 0)
    with patch.object(vt, '_create_csrt_tracker', return_value=SlowInit()):
        vt.select_target_at(350, 150, [_det()])
        thread = threading.Thread(target=lambda: vt.evaluate_detections([_det()], now=10.0))
        thread.start()
        try:
            assert started.wait(1)
            start = time.monotonic()
            vt.clear_target()
            assert time.monotonic() - start < .5
        finally:
            release.set()
            thread.join(3)
        assert not thread.is_alive() and vt._hybrid_tracker is None


def test_disconnect_releases_immediately_but_mutates_tracking_on_engine_thread():
    import tempfile
    from test_engine import _make_engine
    with tempfile.TemporaryDirectory() as tmp:
        engine, adb, *_ = _make_engine(tmp)
        try:
            engine._is_tracking = True
            called_from = []
            original = engine._set_tracking
            def observe(*args, **kwargs):
                called_from.append(threading.get_ident())
                return original(*args, **kwargs)
            with patch.object(engine, '_set_tracking', side_effect=observe):
                worker = threading.Thread(target=engine.on_controller_disconnected)
                worker.start()
                worker.join(2)
                assert adb.release_calls == [True]
                assert engine._is_tracking and engine._controller_disconnect_pending.is_set()
                assert not called_from
                engine.step_tick()
            assert not engine._is_tracking and called_from == [threading.get_ident()]
        finally:
            engine.shutdown()


def test_freeze_and_health_failures_latch_estop():
    import tempfile
    from test_engine import _make_engine
    from core.health_guard import Alert
    with tempfile.TemporaryDirectory() as tmp:
        engine, adb, _tracker, _src, _worker, health_worker = _make_engine(tmp)
        try:
            engine._is_tracking = True
            alert = Alert('critical', 'Test', 'Kontrolü devralın')
            engine._on_freeze_alert(alert)
            assert adb.release_calls[-1] is True and adb.is_estop_latched
            adb.is_estop_latched = False
            engine._is_tracking = True
            old_status, _ = health_worker.get_latest()
            with patch.object(health_worker, 'get_latest', return_value=(old_status, alert)):
                engine.status_tick()
            assert adb.release_calls[-1] is True and adb.is_estop_latched
        finally:
            engine.shutdown()


def test_watchdog_disables_autonomy_and_stops_blackbox():
    import tempfile
    from unittest.mock import MagicMock
    from test_engine import _make_engine
    with tempfile.TemporaryDirectory() as tmp:
        engine, adb, *_ = _make_engine(tmp)
        try:
            engine._is_tracking = True
            engine._heartbeat_ts = time.monotonic() - 10
            engine._watchdog_stop_event = MagicMock()
            engine._watchdog_stop_event.wait.side_effect = [False, True]
            with patch.object(engine.dualsense, 'set_autonomous_active') as set_auto, \
                 patch.object(engine, '_stop_blackbox_async') as stop_recording:
                engine._ui_watchdog_loop()
            assert not engine._is_tracking and adb.release_calls[-1] is True
            set_auto.assert_called_once_with(False)
            stop_recording.assert_called_once_with()
        finally:
            engine.shutdown()


def test_coasting_integrates_decaying_velocity_without_reversing():
    cfg = AppConfig(target_lost_timeout_sec=3.0, coasting_velocity_decay=2.0)
    vt = VisionTracker(cfg, load_model=False)
    vt.select_target_at(350, 150, [_det()])
    vt._last_seen_ts = 10.0
    vt._last_kalman_ts = 10.0
    vt._kalman.initialized = False
    vt._vel_x = 80.0
    samples = [vt.evaluate_detections([], now=10.0 + elapsed).smooth_cx for elapsed in (.1, .5, 1.0, 1.5)]
    assert all(a < b for a, b in zip(samples, samples[1:]))
    assert samples[-1] < _det().cx + 80.0 / 2.0


def test_ego_motion_update_does_not_wait_on_tracker_state_lock():
    vt = VisionTracker(AppConfig(), load_model=False)
    finished = threading.Event()
    with vt._lock:
        worker = threading.Thread(target=lambda: (vt.set_ego_motion_px(12.0), finished.set()))
        worker.start()
        assert finished.wait(.3)
    worker.join(1)
    assert vt._ego_motion_px == 12.0


def test_pd_derivative_uses_tenth_second_inference_interval():
    def derivative(dt):
        pd = PDController(AppConfig())
        pd.compute(target_cx=640, current_area=10000, target_area=10000,
                   frame_width=1280, joy_cx=1000, joy_cy=400, dt=.05)
        pd.compute(target_cx=740, current_area=10000, target_area=10000,
                   frame_width=1280, joy_cx=1000, joy_cy=400, dt=dt)
        return pd._filt_d_err_x
    assert abs(derivative(.1) * 2 - derivative(.05)) < 1e-9


def test_detection_lock_rejects_negative_ids_and_roi_chooses_valid_id():
    vt = VisionTracker(AppConfig(), load_model=False)
    bad, good = _det(-1), _det(5)
    assert vt.select_target_at(350, 150, [bad]) is None
    assert vt.locked_track_id is None
    assert vt.select_target_at(350, 150, [bad, good]).track_id == 5
    vt.clear_target()
    assert vt.select_roi(300, 100, 420, 300, detections=[bad, good]).track_id == 5
    vt.clear_target()
    assert vt.select_roi(300, 100, 420, 300, detections=[bad], frame=None) is None


def test_visual_fallback_uses_current_timeout_and_one_kalman_prediction():
    cfg = AppConfig(target_lost_timeout_sec=.2)
    vt = VisionTracker(cfg, load_model=False)
    vt._last_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    class FakeTracker:
        count = 0
        def update(self, frame):
            self.count += 1
            return True, (315, 125, 90, 150)
    vt.select_target_at(350, 150, [_det()])
    vt.evaluate_detections([_det()], now=10.0)
    tracker = FakeTracker()
    vt._hybrid_tracker, vt._hybrid_size = tracker, (1280, 720)
    with patch.object(vt, '_compare_hsv_hist', return_value=1.0), \
         patch.object(vt._kalman, 'predict', wraps=vt._kalman.predict) as predict, \
         patch.object(vt._kalman, 'correct', wraps=vt._kalman.correct) as correct:
        assert vt.evaluate_detections([], now=10.1).track_state == 'VISUAL_FALLBACK'
        assert predict.call_count == 1 and correct.call_count == 1
        cfg.target_lost_timeout_sec = 1.0
        assert vt.evaluate_detections([], now=10.4).track_state == 'VISUAL_FALLBACK'
        assert tracker.count == 2 and predict.call_count == 2 and correct.call_count == 2


def test_roi_initializes_off_lock_on_scaled_frame():
    vt = VisionTracker(AppConfig(), load_model=False)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    init_calls = []
    class FakeROI:
        def init(self, img, bbox):
            init_calls.append(bbox)
            assert not vt._lock._is_owned()
            assert img.shape[:2] == (360, 640)
            assert bbox == (100, 50, 80, 100)
        def update(self, img):
            assert not vt._lock._is_owned()
            assert img.shape[:2] == (360, 640)
            return True, (100, 50, 80, 100)
    with patch.object(vt, '_create_csrt_tracker', return_value=FakeROI()):
        det = vt.select_roi(200, 100, 360, 300, detections=[], frame=frame)
        assert det is not None and vt._csrt_tracker is None
        result = vt.update(frame, now=10.0)
    assert result.locked_target is not None and len(init_calls) == 1
    assert (result.locked_target.x1, result.locked_target.y1, result.locked_target.x2, result.locked_target.y2) == (200, 100, 360, 300)


def test_direct_stream_stale_timeout_with_live_socket_fallback():
    from engine.frame_source import DirectStreamSource
    stream = DirectStreamSource(stale_timeout_sec=.8)
    stream._last_fresh_frame_ts = 10.0
    with patch('engine.frame_source.time.monotonic', return_value=10.9):
        assert stream.last_frame_is_stale
        stream._skip_codec_options = True
        stream._running = True
        stream._sock = object()
        assert not stream.last_frame_is_stale
    with patch('engine.frame_source.time.monotonic', return_value=11.6):
        assert stream.last_frame_is_stale
    stream._sock = None
    with patch('engine.frame_source.time.monotonic', return_value=10.9):
        assert stream.last_frame_is_stale
    stream._last_frame_is_stale = True
    with patch('engine.frame_source.time.monotonic', return_value=10.1):
        assert stream.last_frame_is_stale


def test_blackbox_resizes_only_for_new_frame():
    import tempfile
    from test_engine import _make_engine
    with tempfile.TemporaryDirectory() as tmp:
        engine, _adb, _tracker, source, _worker, _health = _make_engine(tmp)
        samples = []
        engine.blackbox.is_active = True
        engine.blackbox.submit_sample = lambda sample, frame: samples.append(frame)
        try:
            # The source returns the same frame object in both ticks.
            engine.step_tick()
            engine.step_tick()
            assert len(samples) == 2 and samples[0] is not None and samples[1] is None
            source.frame = np.zeros_like(source.frame)
            engine.step_tick()
            assert len(samples) == 3 and samples[2] is not None
        finally:
            engine.blackbox.is_active = False
            engine.shutdown()


def test_linux_proc_metrics_without_ps_and_with_fallback():
    from io import StringIO
    from engine.system_metrics import SystemMetricsSampler
    sampler = SystemMetricsSampler()
    # Fields 14/15 are utime/stime; process name can contain spaces or parentheses.
    def stat(utime, stime):
        fields = ['S'] + ['0'] * 10 + [str(utime), str(stime)] + ['0'] * 10
        return '123 (neo (worker)) ' + ' '.join(fields)
    states = iter([stat(100, 50), stat(160, 90)])
    def fake_open(path, *args, **kwargs):
        if path.endswith('/stat'):
            return StringIO(next(states))
        if path.endswith('/status'):
            return StringIO('Name:\tneo\nVmRSS:\t20480 kB\n')
        raise OSError(path)
    with patch('engine.system_metrics.sys.platform', 'linux'), \
         patch('builtins.open', side_effect=fake_open), \
         patch('engine.system_metrics.os.sysconf', return_value=100), \
         patch('engine.system_metrics.time.monotonic', side_effect=[10.0, 10.0, 11.0, 11.0]), \
         patch('engine.system_metrics._sample_linux_sys_ram_pct', return_value=55.0), \
         patch('engine.system_metrics._sample_posix_ps') as ps:
        first, second = sampler.sample_once(), sampler.sample_once()
    assert first.proc_cpu_pct == 0 and first.proc_ram_mb == 20
    assert second.proc_cpu_pct == 100 and second.proc_ram_mb == 20 and second.sys_ram_pct == 55
    ps.assert_not_called()
    with patch('engine.system_metrics.sys.platform', 'linux'), patch('builtins.open', side_effect=OSError), \
         patch('engine.system_metrics._sample_posix_ps', return_value=(4, 20)) as ps, \
         patch('engine.system_metrics._sample_linux_sys_ram_pct', return_value=55):
        fallback = sampler.sample_once()
    assert fallback.proc_cpu_pct == 4 and fallback.proc_ram_mb == 20
    ps.assert_called_once()


def test_headless_stream_defaults_and_environment_overrides():
    from web_main import _configure_pi_stream_defaults
    names = {'NEO_SCRCPY_MAX_SIZE':'1200', 'NEO_SCRCPY_MAX_FPS':'45', 'NEO_NCNN_THREADS':'2'}
    with patch.dict('os.environ', {}, clear=True):
        desktop, headless = AppConfig(), AppConfig()
        _configure_pi_stream_defaults(desktop, False)
        _configure_pi_stream_defaults(headless, True)
        assert (desktop.scrcpy_max_size, desktop.scrcpy_max_fps, desktop.ncnn_threads) == (1280, 60, 4)
        assert (headless.scrcpy_max_size, headless.scrcpy_max_fps, headless.ncnn_threads) == (960, 30, 3)
    with patch.dict('os.environ', names, clear=True):
        _configure_pi_stream_defaults(headless, True)
        assert (headless.scrcpy_max_size, headless.scrcpy_max_fps, headless.ncnn_threads) == (1200, 45, 2)


def test_disconnect_first_release_failure_is_not_hidden_by_retry_success():
    import tempfile
    from unittest.mock import MagicMock
    from test_engine import _make_engine
    with tempfile.TemporaryDirectory() as tmp:
        engine, adb, *_ = _make_engine(tmp)
        events = []
        engine.add_event_listener(lambda kind, payload: events.append((kind, payload)))
        release = MagicMock(side_effect=[False, True, True])
        adb.release_touch = release
        try:
            engine._is_tracking = True
            engine.on_controller_disconnected()
            assert engine._controller_disconnect_release_ok is False
            engine.step_tick()
            assert not engine._is_tracking
            assert engine._latest_alert.title == 'Sanal Joystick Bırakılamadı! Kontrolü Devralın'
            assert 'başarısız' in engine._critical_overlay
            assert any(kind == 'critical' and payload['title'] == engine._latest_alert.title for kind, payload in events)
            assert not any('bırakma komutu gönderildi' in payload.get('instruction', '') for _, payload in events)
            assert release.call_args_list[0].kwargs == {'emergency': True}
            assert release.call_args_list[1].kwargs == {'emergency': True}
        finally:
            engine.shutdown()


def test_disconnect_defers_processing_until_initial_release_finishes():
    import tempfile
    from test_engine import _make_engine
    with tempfile.TemporaryDirectory() as tmp:
        engine, adb, *_ = _make_engine(tmp)
        entered, proceed = threading.Event(), threading.Event()
        calls = []
        def release(emergency=False):
            calls.append(emergency)
            if len(calls) == 1:
                entered.set()
                assert proceed.wait(3)
                return False
            return True
        adb.release_touch = release
        try:
            engine._is_tracking = True
            worker = threading.Thread(target=engine.on_controller_disconnected)
            worker.start()
            assert entered.wait(1)
            engine.step_tick()
            assert engine._is_tracking and engine._controller_disconnect_pending.is_set()
            proceed.set()
            worker.join(2)
            engine.step_tick()
            assert not engine._is_tracking and 'başarısız' in engine._critical_overlay
        finally:
            proceed.set()
            engine.shutdown()


def test_roi_scaled_box_is_clamped_at_lower_right_edge():
    vt = VisionTracker(AppConfig(), load_model=False)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    boxes = []
    class FakeROI:
        def init(self, image, box):
            assert not vt._lock._is_owned()
            boxes.append(box)
            x, y, w, h = box
            assert x >= 0 and y >= 0 and w >= 2 and h >= 2
            assert x + w <= image.shape[1] and y + h <= image.shape[0]
    with patch.object(vt, '_create_csrt_tracker', return_value=FakeROI()):
        assert vt.select_roi(1278, 718, 1305, 750, detections=[], frame=frame) is not None
        vt._run_pending_roi_init()
    assert boxes == [(638, 358, 2, 2)] and vt._csrt_tracker is not None


def test_live_inference_submits_each_frame_and_timestamp_pair_once():
    import tempfile
    from unittest.mock import MagicMock
    from test_engine import _make_engine
    with tempfile.TemporaryDirectory() as tmp:
        engine, _adb, _tracker, source, worker, _health = _make_engine(tmp)
        timestamp = [100.0]
        source.get_latest_frame_with_ts = lambda: (True, source.frame, timestamp[0])
        worker.submit_frame = MagicMock()
        try:
            engine.step_tick()
            engine.step_tick()
            assert worker.submit_frame.call_count == 1
            timestamp[0] = 100.1
            engine.step_tick()
            assert worker.submit_frame.call_count == 2
            source.frame = np.zeros_like(source.frame)
            engine.step_tick()
            assert worker.submit_frame.call_count == 3
            engine.demo_source._demo = True
            engine.demo_source.frame = source.frame
            engine.demo_source.get_latest_frame_with_ts = lambda: (True, source.frame, timestamp[0])
            engine.step_tick()
            engine.step_tick()
            assert worker.submit_frame.call_count == 5
        finally:
            engine.shutdown()
