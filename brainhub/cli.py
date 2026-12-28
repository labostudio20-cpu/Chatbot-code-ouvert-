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
    elif args.command == "serve":
        from .api import serve
        serve()


if __name__ == "__main__":
    main()
