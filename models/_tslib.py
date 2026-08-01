"""Load model modules from the pinned local Time-Series-Library checkout."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any


_TSLIB_ROOT = Path(__file__).resolve().parents[1] / "third_party" / "Time-Series-Library"
_TSLIB_SOURCE_DIRS = ("layers", "models", "utils")
_TSLIB_SOURCE_FILE_COUNT = 71
_TSLIB_SOURCE_SHA256 = "39ef1120b7b8828d56bc0c578e98806699aff4fe7d08bb9ee3df6fb6421dfc86"
_SUPPORTED_MODELS = frozenset({"DLinear", "iTransformer", "PatchTST"})
_MODEL_MODULES: dict[str, ModuleType] = {}
_LOAD_LOCK = threading.RLock()
_VERIFIED_DIGEST: tuple[str, int] | None = None


def _tslib_source_digest(root: Path = _TSLIB_ROOT) -> tuple[str, int]:
    """Hash the pinned Python sources with path and length framing."""

    try:
        resolved_root = root.resolve(strict=True)
    except OSError as exc:
        raise RuntimeError(f"pinned Time-Series-Library root is unavailable: {root}") from exc

    sources: list[tuple[str, Path]] = []
    for relative_dir in _TSLIB_SOURCE_DIRS:
        directory = resolved_root / relative_dir
        if directory.is_symlink() or not directory.is_dir():
            raise RuntimeError(f"invalid Time-Series-Library source directory: {directory}")
        for source in directory.glob("*.py"):
            if source.is_symlink():
                raise RuntimeError(f"symlinked Time-Series-Library source is not allowed: {source}")
            resolved_source = source.resolve(strict=True)
            if not resolved_source.is_relative_to(resolved_root):
                raise RuntimeError(f"Time-Series-Library source escapes pinned root: {source}")
            relative = resolved_source.relative_to(resolved_root).as_posix()
            sources.append((relative, resolved_source))

    digest = hashlib.sha256()
    for relative, source in sorted(sources):
        relative_bytes = relative.encode("utf-8")
        # Git may materialize the pinned checkout with CRLF or LF. Python
        # executes both identically, so hash a platform-independent form.
        contents = source.read_bytes().replace(b"\r\n", b"\n")
        digest.update(len(relative_bytes).to_bytes(4, "big"))
        digest.update(relative_bytes)
        digest.update(len(contents).to_bytes(8, "big"))
        digest.update(contents)
    return digest.hexdigest(), len(sources)


def verify_tslib_integrity() -> None:
    """Fail closed unless the executable upstream source matches the audit."""

    global _VERIFIED_DIGEST
    digest, file_count = _tslib_source_digest()
    if file_count != _TSLIB_SOURCE_FILE_COUNT or digest != _TSLIB_SOURCE_SHA256:
        raise RuntimeError(
            "pinned Time-Series-Library integrity check failed "
            f"(expected {_TSLIB_SOURCE_FILE_COUNT} files and {_TSLIB_SOURCE_SHA256}, "
            f"found {file_count} files and {digest})"
        )
    _VERIFIED_DIGEST = (digest, file_count)


def _integrity_already_verified() -> bool:
    return _VERIFIED_DIGEST == (_TSLIB_SOURCE_SHA256, _TSLIB_SOURCE_FILE_COUNT)


def _assert_import_origins() -> None:
    """Reject preloaded top-level modules that could shadow pinned sources."""

    root = _TSLIB_ROOT.resolve(strict=True)
    for name, module in tuple(sys.modules.items()):
        if not any(name == prefix or name.startswith(f"{prefix}.") for prefix in ("layers", "utils")):
            continue
        module_file = getattr(module, "__file__", None)
        if module_file is None:
            raise RuntimeError(f"preloaded module {name!r} has no auditable source path")
        try:
            origin = Path(module_file).resolve(strict=True)
        except OSError as exc:
            raise RuntimeError(f"cannot verify source path for preloaded module {name!r}") from exc
        if not origin.is_relative_to(root):
            raise RuntimeError(
                f"preloaded module {name!r} shadows the pinned Time-Series-Library: {origin}"
            )


def load_tslib_model(name: str) -> type:
    """Return a pinned TSLib ``Model`` class without importing its models package.

    The upstream checkout has a hyphenated directory name and uses absolute
    imports such as ``layers.Embed``. Loading the requested source module under
    a private name avoids colliding with HEART's own top-level ``models``
    package while leaving the audited upstream source untouched.
    """

    if name not in _SUPPORTED_MODELS:
        raise ValueError(f"unsupported Time-Series-Library model: {name!r}")

    with _LOAD_LOCK:
        module = _MODEL_MODULES.get(name)
        if module is None:
            if not _integrity_already_verified():
                verify_tslib_integrity()
            _assert_import_origins()
            source = _TSLIB_ROOT / "models" / f"{name}.py"
            if not source.is_file():
                raise RuntimeError(f"pinned Time-Series-Library model is missing: {source}")

            root = str(_TSLIB_ROOT)
            sys.path.insert(0, root)

            module_name = f"_heart_tslib_{name}"
            spec = importlib.util.spec_from_file_location(module_name, source)
            if spec is None or spec.loader is None:
                sys.path.remove(root)
                raise ImportError(f"cannot load Time-Series-Library module from {source}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            try:
                spec.loader.exec_module(module)
                _assert_import_origins()
                verify_tslib_integrity()
            except BaseException:
                if sys.modules.get(module_name) is module:
                    sys.modules.pop(module_name, None)
                raise
            finally:
                sys.path.remove(root)
            _MODEL_MODULES[name] = module

    model_class = getattr(module, "Model", None)
    if model_class is None:
        raise ImportError(f"Time-Series-Library module {name!r} has no Model class")
    return model_class


def tslib_config(**kwargs: Any) -> SimpleNamespace:
    """Build the attribute-style configuration expected by upstream models."""

    defaults = {
        "task_name": "long_term_forecast",
        "embed": "timeF",
        "freq": "h",
        "dropout": 0.1,
        "factor": 1,
        "activation": "gelu",
        "output_attention": False,
    }
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)
