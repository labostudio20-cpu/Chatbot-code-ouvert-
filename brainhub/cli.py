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

    translate = sub.add_parser("translate", help="Traduire une entrée exacte du micro-lexique local")
    translate.add_argument("text", nargs="+")
    translate.add_argument("--to", required=True, dest="target_language")

    vision_train = sub.add_parser("vision-train", help="Entraîner un petit CNN depuis zéro sur des crops étiquetés")
    vision_train.add_argument("dataset", type=Path)
    vision_train.add_argument("--output", type=Path)
    vision_train.add_argument("--epochs", type=int, default=8)
    vision_train.add_argument("--batch-size", type=int, default=16)

    sub.add_parser("vision-status", help="État du classifieur visuel local")
    vision_extract = sub.add_parser("vision-extract", help="Segmenter et extraire les grandes régions d'une image")
    vision_extract.add_argument("image", type=Path)
    vision_extract.add_argument("--output-dir", type=Path, default=Path("vision-crops"))
    sub.add_parser("model-sources-status", help="État de l'écosystème des 11 sources")
    cereau_train = sub.add_parser("cereau-train", help="Entraîner le Transformer Cerveau depuis zéro")
    cereau_train.add_argument("corpus", type=Path)
    cereau_train.add_argument("--output", type=Path)
    cereau_train.add_argument("--epochs", type=int, default=1)
    cereau_train.add_argument("--batch-size", type=int, default=2)
    cereau_train.add_argument("--max-steps", type=int, default=200)
    cereau_train.add_argument("--learning-rate", type=float, default=0.0002)
    sub.add_parser("cereau-status", help="État du Transformer Cerveau local")
    reservoir_status = sub.add_parser("reservoir-status", help="État du réservoir ESN et estimation mémoire")
    reservoir_status.add_argument("--estimate-neurons", type=int, default=1_000_000_000)
    reservoir_status.add_argument("--fanout", type=int, default=8)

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
    brain = BrainHub() if args.command in {"status", "ask", "ingest"} else None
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
    elif args.command == "translate":
        from .language_bridge import translate_seeded
        result = translate_seeded(" ".join(args.text), args.target_language)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "vision-status":
        from .vision_training import classifier_status
        print(json.dumps(classifier_status(), ensure_ascii=False, indent=2))
    elif args.command == "vision-train":
        from .vision_training import train_region_classifier, DEFAULT_CHECKPOINT
        result = train_region_classifier(args.dataset, args.output or DEFAULT_CHECKPOINT,
                                         args.epochs, args.batch_size)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "vision-extract":
        from .vision import export_region_crops
        if not args.image.is_file():
            raise SystemExit(f"Image source introuvable : {args.image}")
        result = export_region_crops(args.image.read_bytes(), args.output_dir, args.image.name)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "model-sources-status":
        from .reference_ecosystem import reference_ecosystem_status
        print(json.dumps(reference_ecosystem_status(), ensure_ascii=False, indent=2))
    elif args.command == "cereau-status":
        from .cereau_core.runtime import CerveauRuntime
        print(json.dumps(CerveauRuntime().status(), ensure_ascii=False, indent=2))
    elif args.command == "cereau-train":
        from .cereau_core.training import train_from_scratch
        result = train_from_scratch(
            args.corpus, args.output, args.epochs, args.batch_size,
            args.max_steps, args.learning_rate,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "reservoir-status":
        from .reservoir import build_seeded_reservoir_router, estimate_reservoir_resources
        network = build_seeded_reservoir_router()
        print(json.dumps({
            "active_router": network.status(),
            "requested_estimate": estimate_reservoir_resources(
                args.estimate_neurons, args.fanout, input_dim=96, classes=13
            ),
            "actual_allocation_for_estimate": False,
        }, ensure_ascii=False, indent=2))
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
