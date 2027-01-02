from __future__ import annotations

import argparse
import json
from pathlib import Path

from brainhub.vision_detection import DEFAULT_CHECKPOINT, detect_objects


def main() -> None:
    parser = argparse.ArgumentParser(description="Détecter les objets avec le checkpoint local.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--threshold", type=float, default=0.35)
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error("Le fichier image est introuvable.")
    result = detect_objects(args.image.read_bytes(), args.image.name, args.checkpoint, args.threshold)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
