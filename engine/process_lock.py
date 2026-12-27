"""Shared single-instance process lock (.neo_autonomy.lock) for main.py and web_main.py."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Dict, Optional

try:
    import fcntl  # type: ignore
except ImportError:  # pragma: no cover (Windows)
    fcntl = None  # type: ignore

LOCK_FILENAME = ".neo_autonomy.lock"
_HELD_LOCK_FDS: Dict[Path, int] = {}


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
    """Acquire .neo_autonomy.lock; uses fcntl.flock on POSIX, cleans stale dead-PID lock on Windows."""
    base = (root_dir or Path(__file__).resolve().parent.parent).resolve()
    lock_path = base / LOCK_FILENAME
    if fcntl is not None:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except (BlockingIOError, OSError) as exc:
                try:
                    raw = os.read(fd, 64).decode("utf-8", errors="ignore").strip()
                    holder_pid = int(raw)
                except (OSError, ValueError):
                    holder_pid = -1
                os.close(fd)
                raise RuntimeError(
                    f"UYARI: NEO AUTONOMY ZATEN ÇALIŞIYOR (PID={holder_pid}, {lock_path}). "
                    "AYNI TELEFONA İKİ SÜRECİN DOKUNMASINI ÖNLEMEK İÇİN BAŞLATMA DURDURULDU."
                ) from exc

            try:
                os.lseek(fd, 0, os.SEEK_SET)
                prev_txt = os.read(fd, 64).decode("utf-8", errors="ignore").strip()
                prev_pid = int(prev_txt) if prev_txt else -1
            except (OSError, ValueError):
                prev_pid = -1
            if prev_pid > 0 and prev_pid != os.getpid():
                print(
                    f"[LOCK] Ölü sürece ait eski kilit dosyası ({LOCK_FILENAME}, PID={prev_pid}) temizlendi."
                )
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, str(os.getpid()).encode("utf-8"))
            _HELD_LOCK_FDS[lock_path] = fd
            return lock_path
        except Exception:
            if lock_path not in _HELD_LOCK_FDS:
                try:
                    os.close(fd)
                except OSError:
                    pass
            raise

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
    resolved = lock_path.resolve()
    fd = _HELD_LOCK_FDS.pop(resolved, None)
    try:
        if lock_path.exists():
            txt = lock_path.read_text(encoding="utf-8").strip()
            if txt == str(os.getpid()):
                lock_path.unlink()
    except OSError:
        pass
    if fd is not None:
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass
