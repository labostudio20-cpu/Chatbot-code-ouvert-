from __future__ import annotations

"""Import pinned source trees and reconstruct ZIPs from public Git commits.

The uploaded private CerveauGeant ZIPs are inventoried separately. This script
reconstructs only projects whose exact source commits are public and verified.
Git LFS smudging is disabled: large pretrained weights are never fetched.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE_MANIFEST = ROOT / "data" / "reference_model_sources.json"
RECEIVED_MANIFEST = ROOT / "data" / "received_archives_manifest.json"
DESTINATION = ROOT / "third_party" / "model-sources"
DISTRIBUTION = ROOT / "distribution" / "reference-source-archives"
MAX_GIT_FILE_BYTES = 90 * 1024 * 1024

ARCHIVE_NAMES = {
    "deepseek_v3": "DeepSeek-V3-9b4e9788e4a3a731f7567338ed15d3ec549ce03b.zip",
    "gpt_fast": "gpt-fast-6ecad9b5b6b987d17ac4303965545873d0192086.zip",
    "litgpt": "litgpt-4738993a5e0190b851162a52173729827d3884e7.zip",
    "llama_cpp": "llama.cpp-d4c345d6c4c0396be18b5878fbf78359124a68bf.zip",
    "llms_from_scratch": "LLMs-from-scratch-28769e19032a309a219e4bc4eb2c7dd4e3.zip",
    "mingpt": "minGPT-37baab71b9abea1b76ab957409a1cc2fbfba8a26.zip",
    "nanochat": "nanochat-92d63d4e8bb4df75c3b71618f31ddde2378b2bcd.zip",
    "nanogpt": "nanoGPT-3adf61e154c3fe3fca428ad6bc3818b27a3b8291.zip",
    "olmo": "OLMo-090253dac6688f2532509daa7aa2eb5fae50e956.zip",
    "tinyllama": "TinyLlama-bf122247c486b6b897050e98cbb7bedae8eeba73.zip",
    "x_transformers": "x-transformers-ee6b76f01c2590665a7a10549249ecd6b6c4b.zip",
}


def run(command: list[str], cwd: Path | None = None, env: dict | None = None) -> str:
    result = subprocess.run(
        command, cwd=cwd, env=env, check=True, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    return result.stdout.strip()


def load_projects() -> tuple[list[dict], dict]:
    core = json.loads(CORE_MANIFEST.read_text(encoding="utf-8"))
    received = json.loads(RECEIVED_MANIFEST.read_text(encoding="utf-8"))
    projects = []
    for item in core["projects"]:
        row = dict(item)
        row["archive_filename"] = ARCHIVE_NAMES[row["id"]]
        projects.append(row)
    extra = received["additional_public_source"]
    projects.append({
        "id": "rc_conversational_model",
        "name": "RC_Conversational_Model",
        "url": extra["url"],
        "commit": extra["commit"],
        "files": extra["files_in_git_tree"],
        "role": "Reservoir Computing conversational model and training code.",
        "archive_filename": extra["archive_name"],
    })
    return projects, received


def inspect_tree(repo: Path) -> tuple[int, int, list[dict]]:
    files = 0
    total_bytes = 0
    oversized = []
    for path in repo.rglob("*"):
        if not path.is_file() or ".git" in path.parts:
            continue
        size = path.stat().st_size
        files += 1
        total_bytes += size
        if size >= MAX_GIT_FILE_BYTES:
            oversized.append({"path": path.relative_to(repo).as_posix(), "size_bytes": size})
    return files, total_bytes, oversized


def source_metadata(project: dict, files: int, bytes_total: int) -> dict:
    return {
        "name": project["name"],
        "repository": project["url"],
        "commit": project["commit"],
        "imported_files": files,
        "imported_worktree_bytes": bytes_total,
        "git_lfs_smudge_disabled": True,
        "pretrained_weights_downloaded": False,
    }


def import_project(project: dict, root: Path, archives_dir: Path) -> dict:
    project_id = project["id"]
    commit = project["commit"]
    if not project_id.replace("_", "").replace("-", "").isalnum():
        raise ValueError(f"Identifiant non sûr : {project_id}")
    destination = root / project_id
    archive_path = archives_dir / project["archive_filename"]
    already_imported = False
    if destination.exists():
        marker = destination / ".source-import.json"
        if marker.is_file():
            previous = json.loads(marker.read_text(encoding="utf-8"))
            if previous.get("commit") == commit:
                already_imported = True
            else:
                raise FileExistsError(
                    f"{destination} existe déjà à un autre commit. "
                    "Aucun dossier existant n'a été remplacé."
                )
        else:
            raise FileExistsError(
                f"{destination} existe sans marqueur d'import vérifié. "
                "Aucun dossier existant n'a été remplacé."
            )

    env = os.environ.copy()
    env["GIT_LFS_SKIP_SMUDGE"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_CONFIG_COUNT"] = "1"
    env["GIT_CONFIG_KEY_0"] = "filter.lfs.smudge"
    env["GIT_CONFIG_VALUE_0"] = "cat"

    with tempfile.TemporaryDirectory(prefix=f"import-{project_id}-") as temp:
        checkout = Path(temp) / "checkout"
        run([
            "git", "clone", "--filter=blob:none", "--no-checkout", "--no-tags",
            project["url"], str(checkout)
        ], env=env)
        run(["git", "fetch", "--depth=1", "origin", commit], cwd=checkout, env=env)
        run(["git", "checkout", "--detach", commit], cwd=checkout, env=env)
        actual = run(["git", "rev-parse", "HEAD"], cwd=checkout, env=env)
        if actual != commit:
            raise RuntimeError(f"Commit vérifié incorrect pour {project['name']}: {actual}")

        count, total_bytes, oversized = inspect_tree(checkout)
        if oversized:
            raise RuntimeError(
                f"{project['name']} contient des fichiers individuels dépassant la limite GitHub : "
                + json.dumps(oversized[:10], ensure_ascii=False)
            )

        # Preserve the whole source worktree; exclude only the upstream .git database.
        if not already_imported:
            shutil.copytree(
                checkout, destination,
                symlinks=True,
                ignore=shutil.ignore_patterns(".git"),
            )
            metadata = source_metadata(project, count, total_bytes)
            (destination / ".source-import.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

        archive_path.parent.mkdir(parents=True, exist_ok=True)
        prefix = project["name"].replace("/", "_").replace(" ", "_") + "/"
        run([
            "git", "archive", "--format=zip", f"--prefix={prefix}",
            f"--output={archive_path}", commit
        ], cwd=checkout, env=env)

    with zipfile.ZipFile(archive_path) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP produit invalide pour {project['name']}: {bad}")
    digest_state = hashlib.sha256()
    with archive_path.open("rb") as source_file:
        for chunk in iter(lambda: source_file.read(4 * 1024 * 1024), b""):
            digest_state.update(chunk)
    digest = digest_state.hexdigest()
    return {
        "id": project_id, "status": "already_imported" if already_imported else "imported",
        "commit": commit, "directory": str(destination.relative_to(ROOT)),
        "files": count, "worktree_bytes": total_bytes,
        "archive": str(archive_path.relative_to(ROOT)),
        "archive_bytes": archive_path.stat().st_size,
        "archive_sha256": digest,
    }


def build_reconstructed_outer(projects: list[dict], archives_dir: Path,
                              output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    qwen = output_dir / "QwenDownloads.zip"
    with zipfile.ZipFile(qwen, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("QwenDownloads/.quark_download_test", b"")
        archive.writestr("QwenDownloads/", b"")

    outer = output_dir / "cerveau_D_ai_reconstruit.zip"
    ordered_core = [project for project in projects if project["id"] != "rc_conversational_model"]
    with zipfile.ZipFile(outer, "w", compression=zipfile.ZIP_STORED) as archive:
        for project in ordered_core:
            path = archives_dir / project["archive_filename"]
            if not path.is_file():
                raise FileNotFoundError(path)
            archive.write(path, arcname=project["archive_filename"])
        archive.write(qwen, arcname="QwenDownloads.zip")
    with zipfile.ZipFile(outer) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise RuntimeError(f"Archive mère reconstruite invalide: {bad}")
        if len(archive.infolist()) != 12:
            raise RuntimeError("L'archive mère reconstruite doit contenir 12 ZIP internes.")
    return outer


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Importe les dossiers sources publics épinglés et reconstruit les ZIP du corpus."
    )
    parser.add_argument("--root", type=Path, default=DESTINATION)
    parser.add_argument("--archives", type=Path, default=DISTRIBUTION)
    parser.add_argument("--report", type=Path, default=ROOT / "data" / "reference_import_report.json")
    args = parser.parse_args()

    projects, received_manifest = load_projects()
    args.root.mkdir(parents=True, exist_ok=True)
    args.archives.mkdir(parents=True, exist_ok=True)
    results = []
    errors = []

    for project in projects:
        try:
            results.append(import_project(project, args.root, args.archives))
        except Exception as exc:
            errors.append({
                "id": project["id"], "status": "failed",
                "error_type": type(exc).__name__, "message": str(exc)[:1500],
            })

    output_dir = args.archives.parent
    outer = None
    if not errors:
        outer = build_reconstructed_outer(projects, args.archives, output_dir)

    report = {
        "status": "complete" if not errors else "partial_or_failed",
        "source_project_count": len(projects),
        "imported_or_verified_count": sum(
            item["status"] in {"imported", "already_imported"} for item in results
        ),
        "errors": errors,
        "projects": results,
        "outer_archive": str(outer.relative_to(ROOT)) if outer else None,
        "outer_archive_bytes": outer.stat().st_size if outer else None,
        "original_uploaded_zip_attachments": received_manifest["total_zip_attachments"],
        "original_attachment_crc_verified": received_manifest["zip_attachments_crc_verified"],
        "original_cerveaugeant_custom_archives_transferred": False,
        "notice": (
            "Les dossiers publics sont copiés depuis les commits épinglés. "
            "Les octets des ZIP CerveauGeant personnalisés restent séparés et ne sont pas remplacés "
            "par une reconstruction supposée identique."
        ),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
