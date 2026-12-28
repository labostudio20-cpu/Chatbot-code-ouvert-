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
from .language_bridge import language_status, parse_translation_request, translate_seeded
from .reference_ecosystem import reference_ecosystem_status
from .vision_training import classifier_status
from .reservoir import build_seeded_reservoir_router
from .cereau_core.runtime import CerveauRuntime


class BrainHub:
    def __init__(self, store: KnowledgeStore | None = None,
                 memory: ConversationMemory | None = None):
        self.store = store or KnowledgeStore()
        self.memory = memory or ConversationMemory(self.store.database)
        ensure_seed_knowledge(self.store)
        self.router = IntentRouter()
        self.neural_router = build_seeded_router()
        self.reservoir_router = build_seeded_reservoir_router()
        self.cereau_runtime = CerveauRuntime()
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
        if self._is_greeting(message) or normalize(message) in {"mbote", "matondi"}:
            if normalize(message) == "mbote":
                response = "Mbote !"
            elif normalize(message) == "matondi":
                response = "Matondi !"
            else:
                response = (
                    "Bonjour ! Je suis Chatbot Code Ouvert. Je fonctionne localement à partir de "
                    "mon corpus et de mes outils. Pose-moi une question ; je préciserai lorsque "
                    "mes connaissances ne suffisent pas."
                )
            self.memory.add(conversation_id, "user", message)
            self.memory.add(conversation_id, "assistant", response)
            return ChatResult(response, conversation_id, ["dialogue"], confidence=0.99)

        translation_request = parse_translation_request(message)
        if translation_request:
            source_text, target_language = translation_request
            translated = translate_seeded(source_text, target_language)
            if translated.get("translations"):
                response = " / ".join(translated["translations"])
                confidence = 0.99
            elif translated["status"] == "seeded_match":
                response = translated["message"] or "La forme dans la langue cible manque au corpus."
                confidence = 0.5
            else:
                response = translated["message"]
                confidence = 0.0
            self.memory.add(conversation_id, "user", message)
            self.memory.add(conversation_id, "assistant", response)
            return ChatResult(response, conversation_id,
                              ["Dialogue", "Connaissances linguistiques"],
                              confidence=confidence)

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
        reservoir_id, reservoir_confidence = self.reservoir_router.predict(resolved)
        candidates = [
            (neural_confidence, predicted_id, 0.24),
            (reservoir_confidence, reservoir_id, 0.30),
        ]
        for confidence_score, candidate_id, threshold in sorted(candidates, reverse=True):
            if confidence_score >= threshold and all(item.agent_id != candidate_id for item in selected):
                candidate = next(item for item in AGENTS if item.agent_id == candidate_id)
                selected = [candidate] + selected[:2]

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
        elif self.cereau_runtime.status()["enabled"]:
            try:
                answer = self.cereau_runtime.generate(resolved, max_new_tokens=96, temperature=0.65)
                if not answer:
                    answer = "Le modèle local n'a pas produit de texte exploitable."
                confidence = 0.15
            except (RuntimeError, ValueError):
                answer = "Le checkpoint Cerveau local n'a pas pu produire une réponse exploitable."
                confidence = 0.0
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
            "generative_llm_loaded": self.cereau_runtime.status()["loaded"],
            "language_support": language_status(),
            "reference_ecosystem": reference_ecosystem_status(),
            "vision": classifier_status(),
            "cereau_core": self.cereau_runtime.status(),
            "reservoir_router": self.reservoir_router.status(),
            "image_generation": {
                "available": True,
                "folder": "generation_d_images_agent",
                "engines": ["scene", "bloom", "fractal", "tree", "material"],
                "text_to_image": "scene + bloom + fractal + tree + material",
                "image_to_image": "pillow-classic-filters",
                "requires_external_weights": False,
                "external_model_downloads_enabled": False,
                "gallery": "local-json-manifest",
                "stylegan2_source_vendored": True,
                "stylegan2_training": "optional-local-from-scratch",
                "stylegan2_checkpoint_included": False,
            },
        }
