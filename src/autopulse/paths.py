"""Centralized filesystem paths for AutoPulse.AI."""

from pathlib import Path


def _resolve_project_root() -> Path:
    """Resolve the repository root for both editable and wheel installs."""
    # Editable install: <repo>/src/autopulse/paths.py -> <repo>
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "data").is_dir() and (candidate / "css").is_dir():
        return candidate

    # Non-editable wheel install (e.g., Streamlit Community Cloud): cwd is repo root
    cwd = Path.cwd().resolve()
    if (cwd / "data").is_dir() and (cwd / "css").is_dir():
        return cwd

    return candidate


PROJECT_ROOT = _resolve_project_root()
CSS_DIR = PROJECT_ROOT / "css"
DATA_DIR = PROJECT_ROOT / "data"
IMAGES_DIR = PROJECT_ROOT / "images"
ICONS_DIR = IMAGES_DIR / "icons"
MODELS_DIR = PROJECT_ROOT / "models"
