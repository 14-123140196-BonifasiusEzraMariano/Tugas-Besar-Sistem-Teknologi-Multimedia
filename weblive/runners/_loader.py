"""Helper impor terisolasi agar tidak ada tabrakan nama modul antar-folder proyek."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent


def load_module_from_path(unique_name: str, file_path: Path, extra_sys_path: Path | None = None) -> ModuleType:
    """Memuat modul Python dari path spesifik secara terisolasi ke sys.modules[unique_name]."""
    if unique_name in sys.modules:
        return sys.modules[unique_name]

    if extra_sys_path is not None:
        path_str = str(extra_sys_path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)

    spec = importlib.util.spec_from_file_location(unique_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Tidak dapat memuat modul {unique_name} dari {file_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[unique_name] = module
    spec.loader.exec_module(module)
    return module

