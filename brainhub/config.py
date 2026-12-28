from __future__ import annotations

import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent
HOME = Path(os.environ.get(
    "BRAINHUB_HOME", Path.home() / ".chatbot-code-ouvert"
)).expanduser().resolve()
DATA_ROOT = Path(os.environ.get("BRAINHUB_DATA", HOME / "data")).expanduser().resolve()
KNOWLEDGE_ROOT = DATA_ROOT / "knowledge"
DATABASE = HOME / "brainhub.sqlite3"
WORKSPACE = Path(os.environ.get("BRAINHUB_WORKSPACE", HOME / "workspace")).expanduser().resolve()
WEB_ROOT = PACKAGE_ROOT / "static"
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_DOCUMENT_BYTES = 1 * 1024 * 1024


def ensure_directories() -> None:
    HOME.mkdir(parents=True, exist_ok=True)
    KNOWLEDGE_ROOT.mkdir(parents=True, exist_ok=True)
    WORKSPACE.mkdir(parents=True, exist_ok=True)
