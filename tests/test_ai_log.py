from pathlib import Path
import json
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch

from engine.ai_log import AiLog, _clean


def fake_engine():
    src = types.SimpleNamespace(is_demo_mode=False, is_running=True, last_fresh_frame_ts=time.monotonic(),
                                last_frame_is_stale=False, dropped_frames=0, decoded_frames=10, last_error='')
    metrics = types.SimpleNamespace(proc_cpu_pct=0, proc_ram_mb=42, sys_ram_pct=20, sampled_ts=1)
    e = types.SimpleNamespace(frame_source=src, demo_source=types.SimpleNamespace(is_demo_mode=False),
        _metrics_sampler=types.SimpleNamespace(snapshot=lambda: metrics),
        health_worker=types.SimpleNamespace(get_latest=lambda: ((True,), types.SimpleNamespace(severity='ok'))),
        inference_worker=types.SimpleNamespace(get_error_stats=lambda: (0, 0, False, '')),
        tracker=types.SimpleNamespace(models_ready=True), _is_tracking=False, _controller_connected=False,
        _fps_smooth=30, _last_inf_ms=10, _model_load_error=None)
    return e


class AiLogTests(unittest.TestCase):
    def test_sensitive_values_are_removed(self):
        cleaned = _clean('token=secret password=hunter2 serial=ABCD ip 192.168.1.4 https://host/?token=abc /home/tuna/private')
        for value in ('secret', 'hunter2', 'ABCD', '192.168.1.4', 'https://host', '/home/tuna'):
            self.assertNotIn(value, cleaned)

    def test_queue_full_and_lock_contention_never_wait(self):
        log = AiLog(Path('/tmp'), fake_engine())
        for _ in range(300):
            log.emit('event')
        self.assertEqual(len(log._pending), 256)
        self.assertEqual(log.dropped, 44)
        log._lock.acquire()
        try:
            t = time.monotonic()
            log.emit('event')
            self.assertLess(time.monotonic() - t, 0.1)
        finally:
            log._lock.release()
        self.assertEqual(log.dropped, 45)

    def test_rotation_and_redaction(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = AiLog(Path(tmp), fake_engine())
            with patch('engine.ai_log._MAX_BYTES', 200):
                for _ in range(20):
                    log._write({'type': 'engine_event', 'instruction': 'token=secret ' + 'a'*70})
            files = list((Path(tmp) / 'ai-log').iterdir())
            self.assertLessEqual(len(files), 5)
            for path in files:
                self.assertNotIn('secret', path.read_text())
                for line in path.read_text().splitlines():
                    json.loads(line)

    def test_failed_writes_and_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = AiLog(Path(tmp), fake_engine())
            sample = log._sample()
            self.assertIsNone(sample['cpu_pct'])
            self.assertEqual(sample['ram_mb'], 42)
            with patch.object(log, '_write', side_effect=OSError('disk full')):
                log._safe_write({'type': 'x'})
            self.assertEqual(log.write_errors, 1)
            log.start()
            log.emit('failure', success=False)
            log.stop()
            self.assertFalse(log._thread.is_alive())

    def test_inaccessible_thermal_sensor(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = AiLog(Path(tmp), fake_engine())
            with patch('pathlib.Path.read_text', side_effect=OSError('missing')):
                self.assertIsNone(log._sample()['temperature_c'])


if __name__ == '__main__':
    unittest.main()
