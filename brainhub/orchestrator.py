from __future__ import annotations

import base64
import hashlib
import uuid

from .agents import SpecialistAgent
from .knowledge import KnowledgeStore
from .memory import ConversationMemory
from .neural_router import build_seeded_router
from .router import AGENTS, IntentRouter
from .schemas import ChatResult, KnowledgeHit
from .seed import ensure_seed_knowledge
from .text import normalize, tokens
from .tools import try_calculate


class BrainHub:
    def __init__(self, store: KnowledgeStore | None = None,
                 memory: ConversationMemory | None = None):
        self.store = store or KnowledgeStore()
        self.memory = memory or ConversationMemory(self.store.database)
        ensure_seed_knowledge(self.store)
        self.router = IntentRouter()
        self.neural_router = build_seeded_router()
        self.agents = {
            spec.agent_id: SpecialistAgent(spec, self.store, self.memory)
            for spec in AGENTS
        }

    @staticmethod
    def _is_greeting(message: str) -> bool:
        return normalize(message.strip()) in {
            "bonjour", "bonsoir", "salut", "hello", "coucou", "bjr", "hey"
        }

    def _resolve_followup(self, message: str, history: list[tuple[str, str]]) -> str:
        if len(tokens(message)) >= 4 or not history:
            return message
        previous_user = next((content for role, content in reversed(history) if role == "user"), "")
        return previous_user + " " + message if previous_user else message

    def answer(self, message: str, conversation_id: str | None = None, image_engine: str = "auto") -> ChatResult:
        message = message.strip()
        conversation_id = (conversation_id or str(uuid.uuid4()))[:100]
        if not message:
            return ChatResult("Écris une question ou une consigne pour commencer.", conversation_id)

        history = self.memory.recent(conversation_id)
        if self._is_greeting(message):
            response = (
                "Bonjour ! Je suis Chatbot Code Ouvert. Je fonctionne localement à partir de "
                "mon corpus et de mes outils. Pose-moi une question ; je préciserai lorsque "
                "mes connaissances ne suffisent pas."
            )
            self.memory.add(conversation_id, "user", message)
            self.memory.add(conversation_id, "assistant", response)
            return ChatResult(response, conversation_id, ["dialogue"], confidence=0.99)

        resolved = self._resolve_followup(message, history)
        calculation = try_calculate(message)
        if calculation:
            self.memory.add(conversation_id, "user", message)
            self.memory.add(conversation_id, "assistant", calculation)
            return ChatResult(calculation, conversation_id, ["science"], confidence=1.0)

        selected = self.router.route(resolved, limit=3)
        if selected and selected[0].agent_id == "imagegen":
            from generation_d_images_agent import generate_image, save_generation
            png_bytes, metadata = generate_image(resolved, engine=image_engine)
            gallery_entry = save_generation(png_bytes, resolved, metadata)
            artifact = {
                "type": "image/png",
                "filename": gallery_entry["filename"],
                "data_base64": base64.b64encode(png_bytes).decode("ascii"),
                "metadata": metadata,
            }
            response = (
                f"Image créée avec {metadata['engine']} en {metadata['width']} × "
                f"{metadata['height']} pixels. Aucun poids préentraîné ni téléchargement réseau. "
                f"Nature du moteur : {metadata.get('quality_notice', 'génération procédurale locale.')}"

            )
            self.memory.add(conversation_id, "user", message)
            self.memory.add(conversation_id, "assistant", response)
            return ChatResult(
                response, conversation_id, ["Génération d'images"], [], 1.0,
                artifacts=[artifact],
            )

        predicted_id, neural_confidence = self.neural_router.predict(resolved)
        if neural_confidence >= 0.24 and all(item.agent_id != predicted_id for item in selected):
            predicted = next(item for item in AGENTS if item.agent_id == predicted_id)
            selected = [predicted] + selected[:2]

        results = [
            self.agents[spec.agent_id].run(resolved, conversation_id)
            for spec in selected
        ]
        unique: dict[str, KnowledgeHit] = {}
        for result in results:
            for hit in result.evidence:
                if hit.source not in unique or hit.score > unique[hit.source].score:
                    unique[hit.source] = hit
        evidence = sorted(unique.values(), key=lambda hit: hit.score, reverse=True)[:5]
        insights = [
            result.summary for result in results
            if result.summary and "a trouvé " not in result.summary
            and "n'a pas trouvé" not in result.summary
        ]

        if evidence:
            lines = ["Voici les éléments pertinents trouvés dans mon corpus local :"]
            lines.extend("\n" + insight for insight in insights[:3])
            for hit in evidence[:4]:
                lines.append(f"\n**{hit.title}** — {hit.excerpt}\nSource : {hit.source}")
            lines.append(
                "\nCes passages constituent les éléments disponibles dans ma base. "
                "Ils peuvent être incomplets ; vérifie les sources pour les décisions importantes."
            )
            answer = "\n".join(lines)
            confidence = min(0.92, 0.35 + evidence[0].score / 15.0)
        elif insights:
            answer = "\n".join(insights) + (
                "\n\nJe n'ai pas trouvé de preuve documentaire suffisante pour compléter cette réponse."
            )
            confidence = 0.25
        else:
            answer = (
                "Je n'ai pas trouvé de passage suffisamment pertinent dans mon corpus local "
                "pour répondre de façon fiable. Je préfère ne pas inventer. Ajoute des documents "
                "avec la commande python -m brainhub.cli ingest DOSSIER, puis repose la question."
            )
            confidence = 0.0

        agent_names = [spec.name for spec in selected]
        self.memory.add(conversation_id, "user", message)
        self.memory.add(conversation_id, "assistant", answer)
        return ChatResult(answer, conversation_id, agent_names, evidence, confidence)

    def status(self) -> dict:
        return {
            "name": "Chatbot Code Ouvert", "version": "0.1.0",
            "mode": "offline-retrieval", "agents": len(self.agents),
            "documents": self.store.count(),
            "intent_router_parameters": self.neural_router.parameter_count,
            "intent_router_training_examples": self.neural_router.examples_seen,
            "external_provider_required": False,
            "generative_llm_loaded": False,
            "image_generation": {
                "available": True,
                "folder": "generation_d_images_agent",
                "engines": ["scene", "bloom", "fractal"],
                "text_to_image": "scene + procedural-bloom + mathematical-fractals",
                "image_to_image": "pillow-classic-filters",
                "requires_external_weights": False,
                "external_model_downloads_enabled": False,
                "gallery": "local-json-manifest",
                "stylegan2_source_vendored": True,
                "stylegan2_training": "optional-local-from-scratch",
                "stylegan2_checkpoint_included": False,
            },
        }
