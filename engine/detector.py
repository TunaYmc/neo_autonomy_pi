"""Raspberry Pi 4B optimized YOLOv8 NCNN model resolver, auto-exporter, and thread manager."""

from __future__ import annotations

import gc
import os
from pathlib import Path
from typing import Any, Optional


def configure_cpu_threads(num_threads: int = 4, torch_module: Any = None) -> int:
    """Configure CPU thread counts (OMP/BLAS/PyTorch) for 4-core Cortex-A72 (Pi 4B)."""
    threads = max(1, int(num_threads))
    t_str = str(threads)
    os.environ["OMP_NUM_THREADS"] = t_str
    os.environ["OPENBLAS_NUM_THREADS"] = t_str
    os.environ["MKL_NUM_THREADS"] = t_str
    os.environ["NUMEXPR_NUM_THREADS"] = t_str
    if torch_module is None:
        try:
            import torch as _torch  # type: ignore

            torch_module = _torch
        except Exception:
            torch_module = None
    if torch_module is not None and hasattr(torch_module, "set_num_threads"):
        try:
            torch_module.set_num_threads(threads)
        except Exception:
            pass
    return threads


def is_valid_ncnn_dir(path: Path) -> bool:
    """Return True if `path` is a directory containing both `.param` and `.bin` NCNN files."""
    if not path.is_dir():
        return False
    has_param = any(path.glob("*.param"))
    has_bin = any(path.glob("*.bin"))
    return has_param and has_bin


def resolve_model_path(
    pt_path: str,
    use_ncnn: bool = True,
    models_dir: Optional[str] = "models",
) -> str:
    """Prefer `<stem>_ncnn_model/` directory when `use_ncnn` is True, else `.pt` path."""
    p = Path(pt_path)
    search_parents = [p.parent]
    if models_dir and not p.is_absolute() and p.parent == Path("."):
        m_dir = Path(models_dir)
        if m_dir not in search_parents:
            search_parents.append(m_dir)

    if use_ncnn:
        for parent in search_parents:
            ncnn_dir = parent / f"{p.stem}_ncnn_model"
            if is_valid_ncnn_dir(ncnn_dir):
                return str(ncnn_dir)

    if p.is_file():
        return str(p)
    if models_dir and not p.is_absolute() and p.parent == Path("."):
        candidate = Path(models_dir) / p.name
        if candidate.is_file():
            return str(candidate)
    return pt_path


def _warn_ncnn_imgsz_mismatch(ncnn_dir: Path, target_imgsz: int) -> None:
    meta_path = ncnn_dir / "metadata.yaml"
    if not meta_path.is_file():
        return
    try:
        import re

        txt = meta_path.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"imgsz\s*:\s*(?:\[\s*|-\s*)?(\d+)", txt)
        if not m:
            return
        exported_imgsz = int(m.group(1))
        if exported_imgsz != int(target_imgsz):
            print(
                f"[DETECTOR] Uyari: NCNN modeli imgsz={exported_imgsz} ile export edilmis, "
                f"yapilandirma imgsz={int(target_imgsz)} ({ncnn_dir})."
            )
    except OSError:
        pass


def ensure_ncnn_model(
    pt_path: str,
    *,
    use_ncnn: bool = True,
    imgsz: int = 320,
    models_dir: Optional[str] = "models",
    auto_export: bool = True,
    yolo_cls: Any = None,
) -> str:
    """Resolve NCNN model directory, auto-exporting from `.pt` and calling `gc.collect()` if missing."""
    target_imgsz = max(160, int(imgsz))
    resolved = resolve_model_path(pt_path, use_ncnn=use_ncnn, models_dir=models_dir)
    if use_ncnn and is_valid_ncnn_dir(Path(resolved)):
        _warn_ncnn_imgsz_mismatch(Path(resolved), target_imgsz)
        return resolved
    if not use_ncnn or not auto_export:
        return resolved

    if yolo_cls is None:
        try:
            from ultralytics import YOLO as _YOLO  # type: ignore

            yolo_cls = _YOLO
        except Exception as exc:
            print(f"[DETECTOR] ultralytics yuklenemedi, NCNN donusumu atlandi: {exc}")
            return resolved

    source_pt = Path(resolved)
    if not source_pt.is_file() and models_dir and not Path(pt_path).is_absolute():
        m_dir = Path(models_dir)
        m_dir.mkdir(parents=True, exist_ok=True)
        source_pt = m_dir / Path(pt_path).name

    export_model: Any = None
    try:
        print(
            f"[DETECTOR] NCNN modeli bulunamadi; '{source_pt}' -> NCNN "
            f"(imgsz={target_imgsz}) donusturuluyor..."
        )
        export_model = yolo_cls(str(source_pt))
        exported_path = export_model.export(format="ncnn", imgsz=target_imgsz)
        if exported_path and is_valid_ncnn_dir(Path(str(exported_path))):
            return str(exported_path)
    except Exception as exc:
        print(f"[DETECTOR] NCNN otomatik donusum basarisiz ({exc}); '{resolved}' kullanilacak.")
    finally:
        if export_model is not None:
            del export_model
        gc.collect()

    after = resolve_model_path(pt_path, use_ncnn=use_ncnn, models_dir=models_dir)
    return after
