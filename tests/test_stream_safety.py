"""Regression coverage for silent video stalls and decoded frame freshness."""
import socket
import threading
import time
import unittest

import numpy as np

from engine.frame_source import DirectStreamSource


class StreamSafetyTest(unittest.TestCase):
    def test_socket_timeout_does_not_refresh_frame(self):
        src = DirectStreamSource()
        src._record_decoded_frame(np.zeros((8, 8, 3), dtype=np.uint8))
        before = src.last_fresh_frame_ts
        src._proc = type("Proc", (), {"poll": lambda self: None})()
        src._create_codec = lambda: object()
        src._cleanup_transport = lambda: None

        class SilentSocket:
            def recv(self, size):
                time.sleep(0.03)
                raise socket.timeout()

        worker = threading.Thread(target=src._decode_loop, args=(SilentSocket(),))
        worker.start()
        time.sleep(0.65)
        self.assertEqual(src.last_fresh_frame_ts, before)
        self.assertTrue(src.last_frame_is_stale)
        src._stop_event.set()
        worker.join(1)
        self.assertFalse(worker.is_alive())

    def test_new_decoded_frame_recovers_freshness(self):
        src = DirectStreamSource()
        src._last_fresh_frame_ts = time.monotonic() - 3
        self.assertTrue(src.last_frame_is_stale)
        src._record_decoded_frame(np.zeros((8, 8, 3), dtype=np.uint8))
        self.assertFalse(src.last_frame_is_stale)


class EngineStopSafetyTest(unittest.TestCase):
    def test_old_inference_stops_tracking(self):
        import tempfile
        from test_engine import _make_engine
        with tempfile.TemporaryDirectory() as tmp:
            eng, adb, tracker, _src, worker, _hw = _make_engine(tmp)
            tracker.locked_track_id = 3
            eng._is_tracking = True
            worker.next_res = tracker.update(np.zeros((10, 10, 3), dtype=np.uint8), frame_ts=time.monotonic() - 3)
            eng.step_tick()
            self.assertFalse(eng._is_tracking)
            self.assertIn(True, adb.release_calls)
            eng.shutdown()

    def test_controller_disconnect_release_failure_retains_alarm(self):
        import tempfile
        from test_engine import _make_engine
        with tempfile.TemporaryDirectory() as tmp:
            eng, adb, _tracker, _src, _worker, _hw = _make_engine(tmp)
            eng._is_tracking = True
            adb.release_touch = lambda emergency=False: False
            eng.on_controller_disconnected()
            self.assertTrue(eng._is_tracking)  # State mutation waits for the engine thread.
            eng.step_tick()
            self.assertFalse(eng._is_tracking)
            self.assertIn('başarısız', eng._critical_overlay)
            eng.on_controller_reconnected()
            self.assertFalse(eng._is_tracking)
            eng.shutdown()

    def test_release_exception_stops_tracking_and_raises_alarm(self):
        import tempfile
        from test_engine import _make_engine
        with tempfile.TemporaryDirectory() as tmp:
            eng, adb, _tracker, _src, _worker, _hw = _make_engine(tmp)
            eng._is_tracking = True
            def fail(emergency=False):
                raise OSError('connection lost')
            adb.release_touch = fail
            eng.on_controller_disconnected()
            self.assertTrue(eng._is_tracking)  # State mutation waits for the engine thread.
            eng.step_tick()
            self.assertFalse(eng._is_tracking)
            self.assertIn('başarısız', eng._critical_overlay)
            eng.shutdown()


if __name__ == "__main__":
    unittest.main()
