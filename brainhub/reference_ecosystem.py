"""Status helpers for the pinned AI source-code ecosystem."""
from __future__ import annotations
import json
from pathlib import Path
from .config import PROJECT_ROOT

LOCK_PATH = PROJECT_ROOT / "data" / "reference_model_sources.json"

def reference_ecosystem_status(project_root: str | Path | None = None) -> dict:
    root = Path(project_root or PROJECT_ROOT).resolve()
    try:
        manifest = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"status": "manifest_missing", "source_projects": [],
                "pretrained_weights_included": False}
    base = root / "third_party" / "model-sources"
    projects = []
    for item in manifest.get("projects", []):
        target = (base / item["id"]).resolve()
        try:
            target.relative_to(base.resolve())
            available = target.is_dir() and any(target.iterdir())
        except ValueError:
            available = False
        projects.append({
            "id": item["id"], "name": item["name"], "url": item["url"],
            "commit": item["commit"], "file_count_in_original": item["files"],
            "available_locally": available,
        })
    ready = bool(projects) and all(item["available_locally"] for item in projects)
    return {
        "status": "ready" if ready else "sources_not_yet_fetched",
        "source_projects": projects,
        "source_project_count": len(projects),
        "original_archive_file_count": manifest.get("source_file_count", 0),
        "empty_entries": manifest.get("empty_entries", []),
        "pretrained_weights_included": False,
        "fetch_command": "python scripts/fetch_model_sources.py",
        "no_checkpoint_download": True,
    }
