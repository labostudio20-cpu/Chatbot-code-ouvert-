from __future__ import annotations

import os
import platform

from .knowledge import KnowledgeStore
from .memory import ConversationMemory
from .router import AgentSpec
from .schemas import AgentResult
from .text import normalize, short_excerpt
from .tools import try_calculate
from .workspace import Workspace


class SpecialistAgent:
    """Spécialiste local avec une mission distincte et des preuves documentaires."""

    LANGUAGES = (
        "python", "java", "kotlin", "javascript", "typescript", "c++", "c#", "rust",
        "go", "swift", "php", "ruby", "html", "css", "sql",
    )

    def __init__(self, spec: AgentSpec, store: KnowledgeStore,
                 memory: ConversationMemory | None = None,
                 workspace: Workspace | None = None):
        self.spec = spec
        self.store = store
        self.memory = memory or ConversationMemory(store.database)
        self.workspace = workspace or Workspace()

    def _specialized_summary(self, question: str, conversation_id: str | None,
                             evidence_count: int) -> str:
        agent_id = self.spec.agent_id
        normalized = normalize(question)

        if agent_id == "dialogue":
            if "?" in question:
                return "Dialogue : demande formulée sous forme de question."
            return "Dialogue : consigne ou demande déclarative détectée."

        if agent_id == "reasoning" and any(word in normalized for word in ("plan", "etape", "organise", "comment faire")):
            return (
                "Raisonnement : commence par préciser l'objectif, liste les contraintes, "
                "décompose en étapes vérifiables, exécute une étape à la fois puis contrôle le résultat."
            )

        if agent_id == "software":
            found = [language for language in self.LANGUAGES if language in normalized]
            if found:
                return "Programmation : langage(s) repéré(s) : " + ", ".join(found) + "."
            if any(word in normalized for word in ("code", "erreur", "bug", "programme")):
                return "Programmation : ajoute le code et le message d'erreur pour un diagnostic précis."

        if agent_id == "science":
            calculated = try_calculate(question)
            if calculated:
                return "Mathématiques : " + calculated

        if agent_id == "memory":
            history = self.memory.recent(conversation_id or "default", limit=6)
            previous = next((text for role, text in reversed(history) if role == "user"), "")
            if previous and any(word in normalized for word in ("rappelle", "precedent", "historique", "memoire")):
                return "Mémoire de cette conversation : dernier sujet utilisateur — " + short_excerpt(previous, 180)

        if agent_id == "imagegen":
            return (
                "Génération d'images : deux voies locales sont disponibles. "
                "Le dessin procédural crée une illustration à partir de texte et de règles, "
                "sans modèle ni poids. La transformation d'une image existante applique des "
                "styles par traitement d'image Pillow, sans poids. Un backend StyleGAN2-ADA "
                "facultatif peut être entraîné depuis zéro sur un jeu de données local ; "
                "il n'utilise aucun checkpoint externe."
            )

        if agent_id == "vision" and any(word in normalized for word in ("image", "photo", "ocr", "pdf")):
            return (
                "Vision : le point d'entrée local POST /vision accepte une image encodée en base64. "
                "Pillow fournit les mesures d'image ; Tesseract ajoute l'OCR si installé. "
                "La reconnaissance générale des objets n'est pas incluse."
            )

        if agent_id == "research" and evidence_count:
            return f"Recherche comparative : {evidence_count} passage(s) documentaire(s) disponibles pour examen."

        if agent_id == "verification":
            return (
                f"Vérification : {evidence_count} élément(s) de preuve retrouvés. "
                "Une source interne n'est pas une confirmation indépendante."
            )

        if agent_id == "workspace" and ("liste" in normalized or "affiche" in normalized) and (
            "fichier" in normalized or "dossier" in normalized
        ):
            try:
                items = self.workspace.list_files(".")
                return "Espace de travail : " + (", ".join(items[:20]) if items else "aucun fichier pour le moment")
            except OSError:
                return "Espace de travail : impossible de lire le répertoire autorisé."

        if agent_id == "systems" and any(word in normalized for word in ("systeme", "performance", "cpu", "version", "ordinateur")):
            return (
                f"Système local : {platform.system()} {platform.release()} ; "
                f"Python {platform.python_version()} ; {os.cpu_count() or 'inconnu'} processeur(s) logique(s)."
            )

        if agent_id == "learning" and any(word in normalized for word in ("corpus", "apprendre", "entrainer", "donnees", "indexer")):
            return f"Apprentissage documentaire : {self.store.count()} document(s) actuellement indexé(s)."

        return ""

    def run(self, question: str, conversation_id: str | None = None) -> AgentResult:
        results = self.store.search(question, limit=4)
        summary = self._specialized_summary(question, conversation_id, len(results))
        confidence = min(0.95, 0.25 + (results[0].score / 12.0)) if results else 0.0
        if not summary:
            summary = (
                f"{self.spec.name} a trouvé {len(results)} élément(s) documentaire(s)."
                if results else
                f"{self.spec.name} n'a pas trouvé de document suffisamment pertinent."
            )
        return AgentResult(
            agent_id=self.spec.agent_id,
            agent_name=self.spec.name,
            summary=summary,
            evidence=results,
            confidence=confidence,
        )
