"""Atomic JSON persistence for calibration_profile.json (backward compatible with PySide6 UI)."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


class AsyncProfileSaver:
    """Debounced single-worker background writer for calibration_profile.json."""

    def __init__(self, debounce_sec: float = 0.15) -> None:
        self._debounce_sec = max(0.01, float(debounce_sec))
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._pending: Optional[Tuple[Path, Dict[str, Any]]] = None
        self._thread: Optional[threading.Thread] = None

    def schedule(self, path: Path, payload: Dict[str, Any]) -> None:
        with self._lock:
            self._pending = (Path(path), json.loads(json.dumps(payload)))
            if self._thread is None or not self._thread.is_alive():
                self._stop.clear()
                self._thread = threading.Thread(
                    target=self._worker_loop, name="ProfileSaverThread", daemon=True
                )
                self._thread.start()
        self._wake.set()

    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            self._wake.wait()
            self._wake.clear()
            if self._stop.wait(self._debounce_sec):
                break
            self._write_pending_once()
        self._write_pending_once()

    def _write_pending_once(self) -> bool:
        with self._lock:
            item = self._pending
            self._pending = None
        if item is None:
            return False
        path, payload = item
        return save_profile_atomic(path, payload)

    def flush(self, timeout: float = 2.0) -> None:
        self._write_pending_once()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            self._wake.set()
            t.join(timeout=timeout)

    def close(self, timeout: float = 2.0) -> None:
        self._stop.set()
        self._wake.set()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=timeout)
        self._write_pending_once()
        self._thread = None


def load_profile(path: Path) -> Optional[Dict[str, Any]]:
    """Load calibration profile dict; return None silently on missing or invalid JSON."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def save_profile_atomic(path: Path, payload: Dict[str, Any]) -> bool:
    """Atomically write calibration_profile.json via temp file + os.replace."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".calib_tmp_", suffix=".json", dir=str(path.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, indent=2))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, str(path))
            return True
        except Exception:
            try:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
            except OSError:
                pass
            return False
    except OSError:
        return False
