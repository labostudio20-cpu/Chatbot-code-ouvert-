from __future__ import annotations

import base64
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .config import MAX_IMAGE_BYTES, WEB_ROOT
from .orchestrator import BrainHub
from .vision import analyze_image
from .language_bridge import translate_seeded
from .workspace import Workspace


class BrainHubHandler(BaseHTTPRequestHandler):
    brain: BrainHub | None = None
    server_version = "BrainHubLocal/0.1"

    def _send(self, status: int, payload: dict, content_type: str = "application/json; charset=utf-8"):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, self.brain.status())
            return
        if self.path in {"/", "/index.html"}:
            page = WEB_ROOT / "index.html"
            if page.is_file():
                body = page.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(body)
            else:
                self._send(404, {"error": "Interface absente"})
            return
        self._send(404, {"error": "Route inconnue"})

    def do_POST(self):
        routes = {"/chat", "/vision", "/vision-detect", "/workspace", "/generate", "/transform", "/translate"}
        if self.path not in routes:
            self._send(404, {"error": "Route inconnue"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send(400, {"error": "Content-Length invalide"})
            return
        image_routes = {"/vision", "/vision-detect", "/transform"}
        limit = MAX_IMAGE_BYTES * 2 if self.path in image_routes else 256_000
        if length <= 0 or length > limit:
            self._send(413, {"error": "Taille de requête invalide ou trop grande"})
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send(400, {"error": "JSON invalide"})
            return
        if not isinstance(payload, dict):
            self._send(400, {"error": "Un objet JSON est requis"})
            return

        if self.path == "/generate":
            prompt = payload.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 2000:
                self._send(400, {"error": "Le champ prompt doit contenir 1 à 2 000 caractères"})
                return
            width, height = payload.get("width", 512), payload.get("height", 512)
            if (not isinstance(width, int) or isinstance(width, bool)
                    or not isinstance(height, int) or isinstance(height, bool)):
                self._send(400, {"error": "Les dimensions doivent être des nombres entiers"})
                return
            try:
                from generation_d_images_agent import generate_image, save_generation
                image_bytes, metadata = generate_image(
                    prompt, width, height, engine=payload.get("engine", "auto"), seed=payload.get("seed"),
                )
                metadata = {**metadata, "gallery": save_generation(image_bytes, prompt, metadata)}
            except (TypeError, ValueError) as exc:
                self._send(400, {"error": str(exc)})
                return
            self._send(200, {
                "type": "image/png", "filename": "brainhub-procedural.png",
                "data_base64": base64.b64encode(image_bytes).decode("ascii"), "metadata": metadata,
            })
            return

        if self.path == "/transform":
            encoded, prompt = payload.get("image_base64"), payload.get("prompt")
            filename = payload.get("filename", "image")
            if not isinstance(encoded, str) or len(encoded) > limit:
                self._send(400, {"error": "image_base64 invalide"})
                return
            if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 500:
                self._send(400, {"error": "Le champ prompt doit contenir 1 à 500 caractères"})
                return
            try:
                image_bytes = base64.b64decode(encoded, validate=True)
                from .image_generation import transform_image
                transformed, metadata = transform_image(image_bytes, prompt, str(filename)[:200])
            except (ValueError, base64.binascii.Error) as exc:
                self._send(400, {"error": str(exc)})
                return
            except RuntimeError as exc:
                self._send(503, {"error": str(exc)})
                return
            self._send(200, {
                "type": "image/png", "filename": "brainhub-transformed.png",
                "data_base64": base64.b64encode(transformed).decode("ascii"), "metadata": metadata,
            })
            return

        if self.path == "/translate":
            text_value, target_language = payload.get("text"), payload.get("target_language")
            if not isinstance(text_value, str) or not text_value.strip() or len(text_value) > 2000:
                self._send(400, {"error": "Le champ text doit contenir 1 à 2 000 caractères"})
                return
            if not isinstance(target_language, str) or len(target_language) > 40:
                self._send(400, {"error": "target_language invalide"})
                return
            try:
                self._send(200, translate_seeded(text_value, target_language))
            except ValueError as exc:
                self._send(400, {"error": str(exc)})
            return

        if self.path == "/chat":
            message = payload.get("message")
            if not isinstance(message, str) or len(message) > 12000:
                self._send(400, {"error": "Le champ message doit être du texte (12 000 caractères max)"})
                return
            result = self.brain.answer(
                message, payload.get("conversation_id"), image_engine=payload.get("image_engine", "auto"),
            )
            self._send(200, {
                "answer": result.answer, "conversation_id": result.conversation_id,
                "agents": result.agents, "confidence": result.confidence, "mode": result.mode,
                "artifacts": result.artifacts,
                "evidence": [{"title": hit.title, "source": hit.source, "score": hit.score}
                             for hit in result.evidence],
            })
            return

        if self.path == "/workspace":
            action, path = payload.get("action"), payload.get("path", ".")
            workspace = Workspace()
            try:
                if action == "list":
                    result = {"items": workspace.list_files(path)}
                elif action == "read":
                    result = {"content": workspace.read_text(path)}
                elif action == "write":
                    content = payload.get("content")
                    if not isinstance(content, str):
                        self._send(400, {"error": "Le champ content doit être du texte"})
                        return
                    saved = workspace.write_text(path, content, approved=payload.get("approved") is True)
                    result = {"saved": saved}
                else:
                    self._send(400, {"error": "Action attendue : list, read ou write"})
                    return
            except PermissionError as exc:
                self._send(403, {"error": str(exc)})
                return
            except (OSError, ValueError) as exc:
                self._send(400, {"error": str(exc)})
                return
            self._send(200, result)
            return

        encoded, filename = payload.get("image_base64"), payload.get("filename", "image")
        if not isinstance(encoded, str) or len(encoded) > limit:
            self._send(400, {"error": "image_base64 invalide"})
            return
        try:
            image_bytes = base64.b64decode(encoded, validate=True)
            if self.path == "/vision-detect":
                from .vision_detection import detect_objects
                result = detect_objects(
                    image_bytes, str(filename)[:200],
                    confidence_threshold=payload.get("confidence_threshold", 0.35),
                )
            else:
                result = analyze_image(image_bytes, str(filename)[:200])
        except (ValueError, base64.binascii.Error) as exc:
            self._send(400, {"error": str(exc)})
            return
        self._send(200, result)

    def log_message(self, fmt, *args):
        return


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("Par sécurité, l'API locale écoute uniquement sur loopback")
    BrainHubHandler.brain = BrainHub()
    server = ThreadingHTTPServer((host, port), BrainHubHandler)
    print(f"Chatbot Code Ouvert disponible sur http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nArrêt demandé.")
    finally:
        server.server_close()
