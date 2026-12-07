"""Bounded, best-effort local diagnostics. Never performs I/O in the control loop."""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import threading
import time
from typing import Any

_MAX_BYTES = 2 * 1024 * 1024
_BACKUPS = 4
_CAPACITY = 256


def _clean(value: Any) -> str:
    s = str(value)[:1000]
    s = re.sub(r'''(?i)(token|password|serial|authorization|cookie)([\"']?\s*[=:]\s*[\"']?|%3d)[^\s,;&\"']+''', r'\1\2[redacted]', s)
    s = re.sub(r"(?i)(device\s+['\"]?)[^\s'\"]+", r'\1[redacted]', s)
    s = re.sub(r'https?://[^\s]+', '[url]', s)
    s = re.sub(r'\b(?:\d{1,3}\.){3}\d{1,3}\b', '[ip]', s)
    s = re.sub(r'(?<![\w.])/(?:[^\s/:]+/)*[^\s/:]+', '[path]', s)
    return s[:400]


def _command(args: list[str], cwd: Path) -> str | None:
    try:
        result = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=2, check=True)
        return _clean(result.stdout.splitlines()[0]) if result.stdout else ''
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


class AiLog:
    def __init__(self, root: Path, engine: Any, *, interval: float = 5.0) -> None:
        self.root = Path(root)
        self.engine = engine
        self.interval = max(5.0, interval)
        self._pending: deque[dict] = deque()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.dropped = 0
        self.write_errors = 0
        self._write_unavailable = False
        self._last_frames: tuple[int, float] | None = None
        self._last_state: tuple | None = None
        self._last_release: tuple | None = None
        self._last_release_ts = 0.0

    def emit(self, kind: str, **fields: Any) -> None:
        # No waiting for the consumer or filesystem from control paths.
        if not self._lock.acquire(blocking=False):
            self.dropped += 1
            return
        try:
            if kind == 'joystick_release':
                key = (fields.get('success'), fields.get('emergency'))
                now = time.monotonic()
                if key == self._last_release and now - self._last_release_ts < 5.0:
                    return
                self._last_release, self._last_release_ts = key, now
            if len(self._pending) >= _CAPACITY:
                self.dropped += 1
                return
            self._pending.append({'type': kind, 'time': datetime.now(timezone.utc).isoformat(), **fields})
        finally:
            self._lock.release()

    def on_event(self, kind: str, payload: dict) -> None:
        if kind in ('critical', 'alert', 'mode'):
            # Sanitization and formatting happen on the worker, not the control thread.
            self.emit('engine_event', event=kind, title=str(payload.get('title', ''))[:400],
                      instruction=str(payload.get('instruction', ''))[:400],
                      tracking_active=payload.get('tracking_active'))

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name='AiLogThread', daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.emit('shutdown')
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=0.5)

    def _metadata(self) -> dict:
        versions = {}
        for name in ('av', 'ultralytics', 'ncnn', 'numpy', 'opencv-python-headless', 'fastapi', 'uvicorn'):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = None
        status = _command(['git', 'status', '--porcelain'], self.root)
        return {'type': 'startup', 'time': datetime.now(timezone.utc).isoformat(),
                'system': platform.system(), 'release': platform.release(), 'arch': platform.machine(),
                'python': platform.python_version(), 'git_commit': _command(['git', 'rev-parse', 'HEAD'], self.root),
                'git_dirty': None if status is None else bool(status),
                'scrcpy': _command(['scrcpy', '--version'], self.root),
                'adb': _command(['adb', 'version'], self.root), 'packages': versions}

    def _sample(self) -> dict:
        e = self.engine
        src = e.demo_source if e.demo_source.is_demo_mode else e.frame_source
        src = getattr(src, '_active', src)
        now = time.monotonic()
        count = getattr(src, 'decoded_frames', None)
        fps = None
        if count is not None and self._last_frames is not None:
            prev_count, prev_time = self._last_frames
            if count >= prev_count and now > prev_time:
                fps = round((count - prev_count) / (now - prev_time), 2)
        if count is not None:
            self._last_frames = (count, now)
        fresh = src.last_fresh_frame_ts
        m = e._metrics_sampler.snapshot()
        try:
            temperature = round(int(Path('/sys/class/thermal/thermal_zone0/temp').read_text().strip()) / 1000, 1)
        except (OSError, ValueError):
            temperature = None
        status, alert = e.health_worker.get_latest()
        errors = e.inference_worker.get_error_stats()
        # Existing sampler returns zero both for failure and a legitimate zero: do not guess.
        nonzero = lambda x: x if x > 0 and m.sampled_ts > 0 else None
        return {'type': 'sample', 'time': datetime.now(timezone.utc).isoformat(),
                'tracking': e._is_tracking, 'controller_connected': e._controller_connected,
                'adb_connected': bool(status[0]), 'video_running': src.is_running,
                'video_stale': src.last_frame_is_stale, 'video_error': _clean(getattr(src, 'last_error', '')),
                'decoded_fps': fps, 'frame_age_ms': round((now - fresh) * 1000, 1) if fresh > 0 else None,
                'dropped_frames': src.dropped_frames, 'control_loop_fps': round(e._fps_smooth, 2),
                'inference_ms': e._last_inf_ms if e._last_inf_ms > 0 else None,
                'inference_errors': errors[0], 'inference_failed': errors[2],
                'inference_error': _clean(errors[3]), 'models_ready': bool(e.tracker.models_ready),
                'model_error': _clean(e._model_load_error or ''), 'health_severity': alert.severity,
                'cpu_pct': nonzero(m.proc_cpu_pct), 'ram_mb': nonzero(m.proc_ram_mb),
                'system_ram_pct': nonzero(m.sys_ram_pct), 'temperature_c': temperature,
                'log_dropped': self.dropped, 'log_write_errors': self.write_errors}

    def _write(self, record: dict) -> None:
        self.root.joinpath('ai-log').mkdir(mode=0o700, exist_ok=True)
        directory = self.root / 'ai-log'
        path = directory / 'diagnostics.jsonl'
        for key in ('title', 'instruction', 'reason'):
            if key in record:
                record[key] = _clean(record[key])
        data = (json.dumps(record, ensure_ascii=False, default=str) + '\n').encode('utf-8')
        if path.exists() and path.stat().st_size + len(data) > _MAX_BYTES:
            for i in range(_BACKUPS, 0, -1):
                old = path if i == 1 else directory / f'diagnostics.jsonl.{i-1}'
                new = directory / f'diagnostics.jsonl.{i}'
                if old.exists():
                    os.replace(old, new)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, 'ab') as fh:
            fh.write(data)

    def _safe_write(self, record: dict) -> None:
        try:
            self._write(record)
            if self._write_unavailable:
                print("[AI-LOG] Tanı kaydı yeniden kullanılabilir.")
                self._write_unavailable = False
        except (OSError, ValueError, TypeError):
            self.write_errors += 1
            if not self._write_unavailable:
                print("[AI-LOG] Tanı kaydı yazılamıyor; uçuş kontrolü devam ediyor.")
                self._write_unavailable = True

    def _run(self) -> None:
        try:
            self._safe_write(self._metadata())
        except Exception:
            self.write_errors += 1
        next_sample = 0.0
        while True:
            with self._lock:
                pending = list(self._pending)
                self._pending.clear()
            for record in pending:
                self._safe_write(record)
            if self._stop.is_set():
                return
            now = time.monotonic()
            if now >= next_sample:
                try:
                    sample = self._sample()
                    state = tuple(sample[k] for k in ('adb_connected', 'controller_connected', 'video_running', 'video_stale', 'tracking', 'models_ready', 'inference_failed'))
                    if state != self._last_state:
                        self._safe_write({'type': 'state_change', 'time': sample['time'],
                                          'state': dict(zip(('adb_connected', 'controller_connected', 'video_running', 'video_stale', 'tracking', 'models_ready', 'inference_failed'), state))})
                        self._last_state = state
                    self._safe_write(sample)
                except Exception:
                    self.write_errors += 1
                next_sample = now + self.interval
            self._stop.wait(0.2)
