"""Safe streaming demo media upload & validation for .web_uploads/."""

from __future__ import annotations

from pathlib import Path
import secrets
from typing import Iterable, Tuple

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None  # type: ignore

ALLOWED_DEMO_EXTS = {".mp4", ".mov", ".avi", ".png", ".jpg", ".jpeg", ".webp", ".bmp"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
MAX_UPLOAD_BYTES = 250 * 1024 * 1024
MAX_UPLOAD_FILES = 5
MAX_UPLOAD_TOTAL_BYTES = 500 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000


def resolve_safe_upload_path(upload_dir: Path, filename: str) -> Path:
    """Resolve filename strictly inside upload_dir; raises ValueError on traversal."""
    base = upload_dir.resolve()
    clean_name = Path(filename).name
    if not clean_name or clean_name != filename:
        raise ValueError("path_rejected")
    target = (base / clean_name).resolve()
    target.relative_to(base)
    return target


def _prune_uploads_dir(upload_dir: Path) -> None:
    """Keep at most MAX_UPLOAD_FILES and MAX_UPLOAD_TOTAL_BYTES in upload_dir."""
    try:
        files = [p for p in upload_dir.glob("demo_*") if p.is_file()]
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        total = 0
        for idx, p in enumerate(files):
            sz = p.stat().st_size
            if idx >= MAX_UPLOAD_FILES or (total + sz) > MAX_UPLOAD_TOTAL_BYTES:
                p.unlink(missing_ok=True)
            else:
                total += sz
    except OSError:
        pass


def validate_media_file(path: Path) -> bool:
    """Verify uploaded file is a readable image or video using cv2 when available."""
    if not path.is_file() or path.stat().st_size <= 0:
        return False
    if cv2 is None:
        return True
    ext = path.suffix.lower()
    if ext in IMAGE_EXTS:
        img = cv2.imread(str(path))
        if img is None or img.size <= 0:
            return False
        h, w = img.shape[:2]
        return (w * h) <= MAX_IMAGE_PIXELS
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return False
        ok, frame = cap.read()
        if not ok or frame is None or frame.size <= 0:
            return False
        h, w = frame.shape[:2]
        return (w * h) <= MAX_IMAGE_PIXELS
    finally:
        cap.release()


def save_streamed_upload(
    upload_dir: Path, original_name: str, chunks: Iterable[bytes]
) -> Tuple[bool, str, str]:
    """Stream chunks into randomized filename inside upload_dir and validate."""
    ext = Path(Path(original_name).name).suffix.lower()
    if ext not in ALLOWED_DEMO_EXTS:
        return (False, "", "invalid_extension")

    upload_dir.mkdir(parents=True, exist_ok=True)
    rand_name = f"demo_{secrets.token_hex(12)}{ext}"
    dest = upload_dir / rand_name
    total = 0
    try:
        with dest.open("wb") as fh:
            for chunk in chunks:
                if not chunk:
                    continue
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise ValueError("file_too_large")
                fh.write(chunk)
        if total <= 0 or not validate_media_file(dest):
            dest.unlink(missing_ok=True)
            return (False, "", "invalid_media")
        _prune_uploads_dir(upload_dir)
        return (True, rand_name, "ok")
    except ValueError as exc:
        dest.unlink(missing_ok=True)
        return (False, "", str(exc))
    except OSError:
        dest.unlink(missing_ok=True)
        return (False, "", "write_failed")


async def save_async_streamed_upload(upload_dir: Path, original_name: str, chunks) -> Tuple[bool, str, str]:
    """Stream an asynchronous request to a temporary file, validate and atomically publish it."""
    import asyncio
    import os
    import tempfile

    ext = Path(Path(original_name).name).suffix.lower()
    if ext not in ALLOWED_DEMO_EXTS:
        return (False, "", "invalid_extension")
    tmp_path = None
    try:
        upload_dir.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=".upload-", suffix=ext, dir=upload_dir)
        tmp_path = Path(name)
        total = 0
        with os.fdopen(fd, "wb") as fh:
            async for chunk in chunks:
                if not chunk:
                    continue
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    return (False, "", "file_too_large")
                # Wait for the write even during cancellation before closing the file.
                def write_chunk() -> None:
                    fh.write(chunk)

                task = asyncio.create_task(asyncio.to_thread(write_chunk))
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    await task
                    raise
        if total <= 0 or not await asyncio.to_thread(validate_media_file, tmp_path):
            return (False, "", "invalid_media")
        rand_name = f"demo_{secrets.token_hex(12)}{ext}"
        os.replace(tmp_path, upload_dir / rand_name)
        tmp_path = None
        _prune_uploads_dir(upload_dir)
        return (True, rand_name, "ok")
    except OSError:
        return (False, "", "write_failed")
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
