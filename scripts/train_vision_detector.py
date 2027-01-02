from __future__ import annotations

import argparse
import json

from brainhub.vision_detection import DEFAULT_CHECKPOINT, train_object_detector


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraîner le détecteur local depuis zéro avec COCO.")
    parser.add_argument("--annotations", required=True, help="Fichier annotations COCO JSON.")
    parser.add_argument("--images", required=True, help="Répertoire des images.")
    parser.add_argument("--output", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=731)
    args = parser.parse_args()
    result = train_object_detector(
        args.annotations, args.images, args.output,
        args.epochs, args.batch_size, args.learning_rate, args.seed,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
