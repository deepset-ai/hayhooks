"""
Chainlit integration utilities for Hayhooks.

This module provides utilities to mount Chainlit as an embedded frontend
for Hayhooks, allowing users to interact with deployed pipelines through
a chat interface.
"""

import atexit
import importlib.util
import os
import shutil
import sys
import tempfile
from pathlib import Path

from fastapi.staticfiles import StaticFiles

from hayhooks.server.logger import log
from hayhooks.settings import settings

# Path to the default Chainlit app directory and file
DEFAULT_CHAINLIT_APP_DIR = Path(__file__).parent.parent / "chainlit_app"
DEFAULT_CHAINLIT_APP = DEFAULT_CHAINLIT_APP_DIR / "app.py"
# The writable copy of the default app this process staged and Chainlit now reads.
_staged_root: str | None = None


def is_chainlit_available() -> bool:
    """
    Check if Chainlit is available.

    Returns:
        bool: True if Chainlit is installed, False otherwise.
    """
    if "chainlit" in sys.modules:
        return sys.modules["chainlit"] is not None
    try:
        return importlib.util.find_spec("chainlit") is not None
    except (ImportError, ValueError):
        return False


def _seed_public_assets(app_root: str) -> None:
    """
    Copy built-in public assets into the app root without overwriting.

    Seeds the ``public/`` directory with default logos, favicons, and theme so
    that custom Chainlit apps inherit branding automatically.  Files already
    present in the target directory are left untouched.
    """
    builtin_public = DEFAULT_CHAINLIT_APP_DIR / "public"
    if not builtin_public.is_dir():
        return

    if Path(app_root).resolve() == DEFAULT_CHAINLIT_APP_DIR.resolve():
        return

    target_public = Path(app_root) / "public"
    target_public.mkdir(parents=True, exist_ok=True)

    for src_file in builtin_public.iterdir():
        if not src_file.is_file():
            continue
        dest = target_public / src_file.name
        if dest.exists():
            continue
        shutil.copyfile(src_file, dest)
        log.debug("Seeded default asset: {}", src_file.name)


def _merge_custom_elements(app_root: str) -> None:
    """
    Copy custom ``.jsx`` element files into the Chainlit ``public/elements/`` directory.

    Reads the source directory from ``settings.chainlit_custom_elements_dir``.
    Only files with a ``.jsx`` extension are copied.  If a custom file has the
    same name as a built-in element, the built-in is overridden and a warning
    is logged.
    """
    custom_dir_str = settings.chainlit_custom_elements_dir
    if not custom_dir_str:
        return

    custom_dir = Path(custom_dir_str).resolve()
    if not custom_dir.is_dir():
        log.warning("HAYHOOKS_CHAINLIT_CUSTOM_ELEMENTS_DIR '{}' is not a directory, skipping", custom_dir)
        return

    jsx_files = [f for f in custom_dir.glob("*.jsx") if f.is_file()]
    if not jsx_files:
        log.warning("No .jsx files found in '{}'", custom_dir)
        return

    elements_dir = Path(app_root) / "public" / "elements"
    elements_dir.mkdir(parents=True, exist_ok=True)

    for jsx_file in jsx_files:
        dest = elements_dir / jsx_file.name
        if dest.exists():
            log.warning("Custom element '{}' overrides built-in element", jsx_file.name)
        shutil.copyfile(jsx_file, dest)
        log.info("Loaded custom Chainlit element: {}", jsx_file.stem)


def _copy_tree_writable(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dst / item.name
        if item.is_dir():
            _copy_tree_writable(item, target)
        elif item.is_file():
            shutil.copyfile(item, target)


def _stage_default_chainlit_root() -> str:
    staged_root = Path(tempfile.mkdtemp(prefix="hayhooks-chainlit-"))
    atexit.register(shutil.rmtree, staged_root, ignore_errors=True)
    for subdir in (".chainlit", "public"):
        source = DEFAULT_CHAINLIT_APP_DIR / subdir
        if source.is_dir():
            _copy_tree_writable(source, staged_root / subdir)
    return str(staged_root)


def _default_app_root() -> tuple[str, str | None]:
    """Return the staged root for the default app, and the same root again if this call created it."""
    # Chainlit reads CHAINLIT_APP_ROOT once, when chainlit.config is first imported.
    config_mod = sys.modules.get("chainlit.config")
    active_root = getattr(config_mod, "APP_ROOT", None)
    if _staged_root is not None and (config_mod is None or active_root == _staged_root):
        return _staged_root, None
    if config_mod is not None:
        log.warning("Chainlit was imported before Hayhooks mounted it, so it reads its config from '{}'", active_root)
    staged_root = _stage_default_chainlit_root()
    return staged_root, staged_root


def _restore_chainlit_root_env(previous_root: str | None) -> None:
    if previous_root is None:
        os.environ.pop("CHAINLIT_APP_ROOT", None)
    else:
        os.environ["CHAINLIT_APP_ROOT"] = previous_root


def mount_chainlit_app(
    app,
    target: str | Path | None = None,
    path: str = "/chat",
) -> None:
    """
    Mount a Chainlit app as a sub-application on a FastAPI app.

    This allows users to access a chat interface at the specified path
    that communicates with Hayhooks' OpenAI-compatible endpoints.

    Args:
        app: FastAPI application instance to mount Chainlit on.
        target: Path to the Chainlit app file. If None, uses the default app.
        path: URL path where Chainlit will be mounted (default: "/chat").

    Raises:
        ImportError: If Chainlit is not installed.

    Example:
        >>> from fastapi import FastAPI
        >>> from hayhooks.server.utils.chainlit_utils import mount_chainlit_app
        >>> app = FastAPI()
        >>> mount_chainlit_app(app, path="/chat")
    """
    if not is_chainlit_available():
        msg = "Run 'pip install \"hayhooks[chainlit]\"' to install Chainlit UI support."
        raise ImportError(msg)

    target_path = DEFAULT_CHAINLIT_APP if target is None else Path(target)
    if not target_path.exists():
        msg = f"Chainlit app file not found: {target_path}"
        raise FileNotFoundError(msg)

    global _staged_root  # noqa: PLW0603
    is_default_app = target_path.parent.resolve() == DEFAULT_CHAINLIT_APP_DIR.resolve()
    previous_root = os.environ.get("CHAINLIT_APP_ROOT")
    created_staged_root: str | None = None
    try:
        if is_default_app:
            app_root, created_staged_root = _default_app_root()
        else:
            app_root = str(target_path.parent)
            _seed_public_assets(app_root)

        _merge_custom_elements(app_root)

        if os.environ.get("CHAINLIT_APP_ROOT", "") != app_root:
            os.environ["CHAINLIT_APP_ROOT"] = app_root
            log.debug("Set CHAINLIT_APP_ROOT to '{}'", app_root)

        try:
            from chainlit.utils import mount_chainlit  # ty: ignore[import-not-found]
        except ImportError as e:
            msg = "Run 'pip install \"hayhooks[chainlit]\"' to install Chainlit UI support."
            raise ImportError(msg) from e

        target_str = str(target_path)
        log.info("Mounting Chainlit UI at path '{}' using app: {}", path, target_str)

        public_dir = Path(app_root) / "public"
        if public_dir.exists() and public_dir.is_dir():
            app.mount("/public", StaticFiles(directory=str(public_dir)), name="chainlit_public")
            log.debug("Mounted Chainlit public directory at '/public'")

        mount_chainlit(app=app, target=target_str, path=path)
        if created_staged_root is not None:
            _staged_root = created_staged_root
    except BaseException:
        _restore_chainlit_root_env(previous_root)
        if created_staged_root is not None:
            shutil.rmtree(created_staged_root, ignore_errors=True)
        raise

    log.success("Chainlit UI available at {}{}", settings.chainlit_base_url, path)
