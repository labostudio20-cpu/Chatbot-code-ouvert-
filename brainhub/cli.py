from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import ensure_directories
from .orchestrator import BrainHub


def main() -> None:
    parser = argparse.ArgumentParser(description="Chatbot Code Ouvert — assistant local")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="Afficher l'état du cerveau")
    ask = sub.add_parser("ask", help="Poser une question")
    ask.add_argument("message", nargs="+")
    ask.add_argument("--conversation", default="terminal")
    ingest = sub.add_parser("ingest", help="Indexer un dossier documentaire")
    ingest.add_argument("directory", type=Path)
    generate = sub.add_parser("generate", help="Créer une illustration sans modèle ni poids")
    generate.add_argument("prompt", nargs="+")
    generate.add_argument("--output", type=Path, default=Path("generated.png"))
    generate.add_argument("--width", type=int, default=512)
    generate.add_argument("--height", type=int, default=512)
    generate.add_argument("--engine", choices=("auto", "scene", "bloom", "fractal", "tree", "material"), default="auto")
    generate.add_argument("--seed", type=int, default=None)

    transform = sub.add_parser("transform", help="Appliquer un style à une image sans modèle")
    transform.add_argument("image", type=Path)
    transform.add_argument("prompt", nargs="+")
    transform.add_argument("--output", type=Path, default=Path("transformed.png"))

    train_sg = sub.add_parser("stylegan2-train", help="Entraîner StyleGAN2 depuis zéro, sans checkpoint externe")
    train_sg.add_argument("--data", type=Path, required=True)
    train_sg.add_argument("--outdir", type=Path, default=Path("training-runs"))
    train_sg.add_argument("--config", choices=("scaling-up-xxl", "scaling-up-xxxl"), default="scaling-up-xxl")
    train_sg.add_argument("--gpus", type=int, default=1)
    train_sg.add_argument("--kimg", type=int)

    gen_sg = sub.add_parser("stylegan2-generate", help="Générer avec un checkpoint StyleGAN2 local")
    gen_sg.add_argument("--network", type=Path, required=True)
    gen_sg.add_argument("--outdir", type=Path, default=Path("stylegan2-output"))
    gen_sg.add_argument("--seeds", default="0-3")
    gen_sg.add_argument("--truncation", type=float, default=0.6)

    proj_sg = sub.add_parser("stylegan2-project", help="Projeter une image avec un checkpoint local")
    proj_sg.add_argument("--network", type=Path, required=True)
    proj_sg.add_argument("--target", type=Path, required=True)
    proj_sg.add_argument("--outdir", type=Path, default=Path("stylegan2-projection"))

    sub.add_parser("serve", help="Démarrer l'interface et l'API locales")
    args = parser.parse_args()

    ensure_directories()
    brain = BrainHub()
    if args.command == "status":
        print(json.dumps(brain.status(), ensure_ascii=False, indent=2))
    elif args.command == "ask":
        result = brain.answer(" ".join(args.message), args.conversation)
        print(result.answer)
        print("\nAgents : " + ", ".join(result.agents))
        print(f"Confiance de récupération : {result.confidence:.2f}")
    elif args.command == "ingest":
        result = brain.store.ingest_directory(args.directory)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "generate":
        from generation_d_images_agent import generate_image, save_generation
        prompt = " ".join(args.prompt)
        image_bytes, metadata = generate_image(
            prompt, args.width, args.height, engine=args.engine, seed=args.seed
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(image_bytes)
        gallery = save_generation(image_bytes, prompt, metadata)
        print(json.dumps({"saved_to": str(args.output), "gallery": gallery, **metadata},
                         ensure_ascii=False, indent=2))
    elif args.command == "transform":
        from .image_generation import transform_image
        if not args.image.is_file():
            raise SystemExit(f"Image source introuvable : {args.image}")
        image_bytes, metadata = transform_image(args.image.read_bytes(), " ".join(args.prompt), args.image.name)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(image_bytes)
        print(json.dumps({"saved_to": str(args.output), **metadata}, ensure_ascii=False, indent=2))
    elif args.command == "stylegan2-train":
        from .image_generation.stylegan2_backend import train_from_scratch
        train_from_scratch(args.data, args.outdir, args.config, args.gpus, args.kimg)
        print("Entraînement terminé. Les checkpoints créés sont enregistrés localement.")
    elif args.command == "stylegan2-generate":
        from .image_generation.stylegan2_backend import generate_from_local_checkpoint
        generate_from_local_checkpoint(args.network, args.outdir, args.seeds, args.truncation)
        print(f"Images générées dans {args.outdir}.")
    elif args.command == "stylegan2-project":
        from .image_generation.stylegan2_backend import project_local_image
        project_local_image(args.network, args.target, args.outdir)
        print(f"Projection terminée dans {args.outdir}.")
    elif args.command == "serve":
        from .api import serve
        serve()


if __name__ == "__main__":
    main()
