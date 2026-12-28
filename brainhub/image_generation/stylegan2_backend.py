from __future__ import annotations

"""Accès facultatif au StyleGAN2-ADA vendored. Toujours sans checkpoint téléchargé."""

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
STYLEGAN_ROOT = PROJECT_ROOT / "third_party" / "stylegan2-ada-pytorch"
TRAIN_SCRIPT = STYLEGAN_ROOT / "train.py"
GENERATE_SCRIPT = STYLEGAN_ROOT / "generate.py"
PROJECT_SCRIPT = STYLEGAN_ROOT / "projector.py"
CONFIGS = ("scaling-up-xxl", "scaling-up-xxxl")


def _require_source(script: Path) -> None:
    if not script.is_file():
        raise RuntimeError(
            "Le code source StyleGAN2-ADA est absent du dépôt. "
            "Vérifie third_party/stylegan2-ada-pytorch."
        )


def _run_local(script: Path, arguments: list[str]) -> subprocess.CompletedProcess:
    _require_source(script)
    command = [sys.executable, str(script), *arguments]
    try:
        result = subprocess.run(command, cwd=STYLEGAN_ROOT, check=False)
    except OSError as exc:
        raise RuntimeError(f"Impossible de lancer le moteur StyleGAN2 local : {exc}") from exc
    if result.returncode:
        raise RuntimeError(
            f"StyleGAN2 s'est arrêté avec le code {result.returncode}. "
            "Vérifie PyTorch, CUDA, le compilateur NVCC, la mémoire GPU et le jeu de données."
        )
    return result


def train_from_scratch(
    dataset: str | Path,
    outdir: str | Path,
    config: str = "scaling-up-xxl",
    gpus: int = 1,
    kimg: int | None = None,
) -> subprocess.CompletedProcess:
    """Entraîne depuis une initialisation aléatoire ; aucun --resume/checkpoint n'est passé."""
    if config not in CONFIGS:
        raise ValueError(f"Configuration inconnue. Choix : {', '.join(CONFIGS)}")
    if isinstance(gpus, bool) or not isinstance(gpus, int) or not 1 <= gpus <= 8:
        raise ValueError("Le nombre de GPU doit être compris entre 1 et 8.")
    dataset_path = Path(dataset).expanduser().resolve()
    if not dataset_path.exists():
        raise FileNotFoundError(f"Jeu de données introuvable : {dataset_path}")
    output_path = Path(outdir).expanduser().resolve()
    if kimg is not None and (isinstance(kimg, bool) or not isinstance(kimg, int) or kimg < 1):
        raise ValueError("kimg doit être un entier positif.")

    arguments = [
        f"--outdir={output_path}",
        f"--data={dataset_path}",
        f"--gpus={gpus}",
        f"--cfg={config}",
        "--aug=ada",
        "--mirror=1",
        "--metrics=none",
    ]
    if kimg is not None:
        arguments.append(f"--kimg={kimg}")
    # Aucun --resume : le réseau part de poids initialisés aléatoirement.
    return _run_local(TRAIN_SCRIPT, arguments)


def generate_from_local_checkpoint(
    checkpoint: str | Path,
    outdir: str | Path,
    seeds: str = "0-3",
    truncation: float = 0.6,
) -> subprocess.CompletedProcess:
    """Génère uniquement à partir d'un checkpoint déjà présent sur le disque."""
    path = Path(checkpoint).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(
            "Checkpoint local introuvable. Entraîne d'abord ton propre StyleGAN2 ; "
            "aucun téléchargement automatique n'est effectué."
        )
    if not 0.0 <= float(truncation) <= 2.0:
        raise ValueError("La troncature doit être comprise entre 0 et 2.")
    output_path = Path(outdir).expanduser().resolve()
    return _run_local(
        GENERATE_SCRIPT,
        [f"--outdir={output_path}", f"--network={path}", f"--seeds={seeds}",
         f"--trunc={float(truncation)}"],
    )


def project_local_image(
    checkpoint: str | Path,
    target: str | Path,
    outdir: str | Path,
) -> subprocess.CompletedProcess:
    """Projette une image dans l'espace latent d'un StyleGAN2 entraîné localement."""
    model_path = Path(checkpoint).expanduser().resolve()
    target_path = Path(target).expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError("Checkpoint StyleGAN2 local introuvable.")
    if not target_path.is_file():
        raise FileNotFoundError("Image source introuvable.")
    output_path = Path(outdir).expanduser().resolve()
    return _run_local(
        PROJECT_SCRIPT,
        [f"--outdir={output_path}", f"--network={model_path}", f"--target={target_path}"],
    )
