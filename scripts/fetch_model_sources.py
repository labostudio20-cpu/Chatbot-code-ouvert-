from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "data" / "reference_model_sources.json"
DESTINATION = ROOT / "third_party" / "model-sources"
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


def run_git(args: list[str], cwd: Path | None = None) -> None:
    env = os.environ.copy()
    env["GIT_LFS_SKIP_SMUDGE"] = "1"
    subprocess.run(["git", *args], cwd=cwd, env=env, check=True)


def validate_project(project: dict) -> None:
    url = project.get("url", "")
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.netloc != "github.com" or not url.endswith(".git"):
        raise ValueError(f"URL GitHub non autorisée : {url!r}")
    if not COMMIT_RE.fullmatch(project.get("commit", "")):
        raise ValueError(f"Commit SHA-1 invalide pour {project.get('name')!r}")
    if not re.fullmatch(r"[a-z0-9_-]+", project.get("id", "")):
        raise ValueError("Identifiant de projet invalide")


def fetch_project(project: dict, destination: Path, verify_only: bool = False) -> dict:
    validate_project(project)
    target = (destination / project["id"]).resolve()
    target.relative_to(destination.resolve())
    commit = project["commit"]
    if verify_only:
        if not (target / ".git").exists():
            return {"id": project["id"], "available": False, "commit_verified": False}
        actual_url = subprocess.check_output(
            ["git", "-C", str(target), "remote", "get-url", "origin"], text=True
        ).strip()
        actual_commit = subprocess.check_output(
            ["git", "-C", str(target), "rev-parse", "HEAD"], text=True
        ).strip()
        return {
            "id": project["id"],
            "available": actual_url == project["url"] and actual_commit == commit,
            "commit_verified": actual_commit == commit,
            "actual_commit": actual_commit,
        }

    if target.exists() and not (target / ".git").exists():
        raise RuntimeError(
            f"{target} existe mais n'est pas un dépôt Git ; aucun fichier local n'a été écrasé."
        )
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        run_git([
            "clone", "--filter=blob:none", "--no-checkout", "--no-tags",
            project["url"], str(target)
        ])
    actual_url = subprocess.check_output(
        ["git", "-C", str(target), "remote", "get-url", "origin"], text=True
    ).strip()
    if actual_url != project["url"]:
        raise RuntimeError(f"Origine différente pour {project['name']} : {actual_url}")
    run_git(["fetch", "--depth=1", "origin", commit], cwd=target)
    run_git(["checkout", "--detach", commit], cwd=target)
    actual_commit = subprocess.check_output(
        ["git", "-C", str(target), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual_commit != commit:
        raise RuntimeError(f"Commit inattendu pour {project['name']}")
    return {"id": project["id"], "available": True, "commit_verified": True}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Récupère les sources IA épinglées, sans poids LLM ni smudge Git LFS."
    )
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--project", help="ID d'un seul projet de la liste")
    args = parser.parse_args()
    payload = json.loads(LOCK.read_text(encoding="utf-8"))
    projects = payload["projects"]
    if args.project:
        projects = [p for p in projects if p["id"] == args.project]
        if not projects:
            parser.error(f"Projet inconnu : {args.project}")
    DESTINATION.mkdir(parents=True, exist_ok=True)
    results = []
    for project in projects:
        try:
            results.append(fetch_project(project, DESTINATION, args.verify_only))
        except (OSError, subprocess.CalledProcessError, RuntimeError, ValueError) as exc:
            results.append({"id": project["id"], "available": False, "error": str(exc)})
    print(json.dumps({
        "source_archive": payload["source_archive"],
        "source_file_count": payload["source_file_count"],
        "pretrained_weights_downloaded": False,
        "git_lfs_smudge_enabled": False,
        "results": results,
    }, ensure_ascii=False, indent=2))
    return 0 if all(r.get("available") for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
