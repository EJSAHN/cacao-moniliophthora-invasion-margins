"""Windows DLL path bootstrap and reproducible thread controls."""
import os
import sys
from pathlib import Path


def bootstrap_env() -> Path:
    """Ensure Conda DLL directories are registered before scientific imports."""
    env_root = Path(sys.executable).resolve().parent
    dll_dirs = [
        env_root / "Library" / "bin",
        env_root / "Library" / "mingw-w64" / "bin",
        env_root / "DLLs",
    ]
    existing = [str(d) for d in dll_dirs if d.exists()]
    os.environ["PATH"] = os.pathsep.join(existing + [os.environ.get("PATH", "")])
    if hasattr(os, "add_dll_directory"):
        for d in existing:
            os.add_dll_directory(d)
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    return Path(__file__).resolve().parent.parent


PROJECT_ROOT = bootstrap_env()
