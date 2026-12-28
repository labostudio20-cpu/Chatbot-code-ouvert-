from __future__ import annotations

from pathlib import Path

from .config import WORKSPACE


class Workspace:
    """Opérations de fichiers confinées à workspace ; aucune exécution de commandes."""

    def __init__(self, root: Path = WORKSPACE):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _safe_path(self, relative: str) -> Path:
        candidate = (self.root / relative).resolve()
        if candidate != self.root and self.root not in candidate.parents:
            raise PermissionError("Chemin hors de l'espace de travail")
        return candidate

    def list_files(self, relative: str = ".") -> list[str]:
        directory = self._safe_path(relative)
        if not directory.is_dir():
            raise NotADirectoryError(directory)
        return sorted(str(path.relative_to(self.root)) for path in directory.iterdir())

    def read_text(self, relative: str, max_bytes: int = 200_000) -> str:
        path = self._safe_path(relative)
        if not path.is_file() or path.stat().st_size > max_bytes:
            raise ValueError("Fichier absent ou trop volumineux")
        return path.read_text(encoding="utf-8")

    def write_text(self, relative: str, content: str, *, approved: bool = False) -> str:
        if approved is not True:
            raise PermissionError("Approbation explicite requise pour écrire")
        path = self._safe_path(relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        if len(content.encode("utf-8")) > 200_000:
            raise ValueError("Contenu trop volumineux")
        path.write_text(content, encoding="utf-8")
        return str(path.relative_to(self.root))
