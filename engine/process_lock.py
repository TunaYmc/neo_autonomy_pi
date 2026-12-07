"""Shared single-instance process lock (.neo_autonomy.lock) for main.py and web_main.py."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Optional

LOCK_FILENAME = ".neo_autonomy.lock"


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        try:
            import ctypes

            SYNCHRONIZE = 0x00100000
            handle = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE, False, pid)  # type: ignore[attr-defined]
            if not handle:
                return False
            ctypes.windll.kernel32.CloseHandle(handle)  # type: ignore[attr-defined]
            return True
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def acquire_process_lock(root_dir: Optional[Path] = None) -> Path:
    """Acquire .neo_autonomy.lock; cleans stale dead-PID lock or raises RuntimeError."""
    base = (root_dir or Path(__file__).resolve().parent.parent).resolve()
    lock_path = base / LOCK_FILENAME
    if lock_path.exists():
        try:
            old_pid = int(lock_path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            old_pid = -1
        if old_pid > 0 and old_pid != os.getpid() and _is_pid_alive(old_pid):
            raise RuntimeError(
                f"UYARI: NEO AUTONOMY ZATEN ÇALIŞIYOR (PID={old_pid}, {lock_path}). "
                "AYNI TELEFONA İKİ SÜRECİN DOKUNMASINI ÖNLEMEK İÇİN BAŞLATMA DURDURULDU."
            )
        if old_pid > 0:
            print(
                f"[LOCK] Ölü sürece ait eski kilit dosyası ({LOCK_FILENAME}, PID={old_pid}) temizlendi."
            )
        try:
            lock_path.unlink()
        except OSError:
            pass
    lock_path.write_text(str(os.getpid()), encoding="utf-8")
    return lock_path


def release_process_lock(lock_path: Optional[Path]) -> None:
    if lock_path is None:
        return
    try:
        if lock_path.exists():
            txt = lock_path.read_text(encoding="utf-8").strip()
            if txt == str(os.getpid()):
                lock_path.unlink()
    except OSError:
        pass
