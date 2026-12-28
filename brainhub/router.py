from __future__ import annotations

from dataclasses import dataclass

from .text import normalize, tokens


@dataclass(frozen=True)
class AgentSpec:
    agent_id: str
    name: str
    purpose: str
    keywords: tuple[str, ...]


AGENTS = (
    AgentSpec("dialogue", "Dialogue et langage", "Intentions, formulation et conversation.",
              ("bonjour", "salut", "conversation", "phrase", "langage", "francais", "anglais",
               "comprendre", "humain", "question", "expliquer", "traduire")),
    AgentSpec("knowledge", "Connaissances et recherche", "Recherche documentaire et synthèse fondée.",
              ("recherche", "source", "connaissance", "document", "corpus", "information",
               "histoire", "definition", "explique", "resume")),
    AgentSpec("reasoning", "Raisonnement et planification", "Décomposition et organisation des tâches.",
              ("raisonnement", "plan", "etape", "strategie", "analyser", "decision", "logique",
               "probleme", "objectif")),
    AgentSpec("software", "Programmation et code", "Conception, lecture et débogage logiciel.",
              ("code", "python", "java", "kotlin", "javascript", "typescript", "cpp", "bug",
               "erreur", "fonction", "classe", "api", "programmation")),
    AgentSpec("science", "Mathématiques et sciences", "Calculs et explications scientifiques.",
              ("calcul", "math", "equation", "addition", "multiplication", "physique", "chimie",
               "biologie", "unite", "conversion", "pourcentage")),
    AgentSpec("memory", "Mémoire et contexte", "Continuité, références et préférences de session.",
              ("souviens", "rappelle", "memoire", "precedent", "avant", "historique", "contexte")),
    AgentSpec("vision", "Vision et documents", "Images, OCR et extraction de contenu documentaire.",
              ("image", "photo", "png", "jpg", "jpeg", "vision", "ocr", "pdf", "capture",
               "photographie", "document scanne")),
    AgentSpec("research", "Recherche comparative", "Comparaison de concepts et de solutions.",
              ("compare", "comparaison", "avantage", "inconvenient", "difference", "alternatif")),
    AgentSpec("verification", "Vérification et preuves", "Contrôle des affirmations et des incertitudes.",
              ("verifie", "preuve", "fiable", "exact", "source", "incertain", "controle")),
    AgentSpec("workspace", "Tâches et espace de travail", "Actions limitées sur les fichiers autorisés.",
              ("fichier", "dossier", "lire", "ecrire", "creer", "organiser", "extraire", "modifier",
               "liste", "lister", "affiche")),
    AgentSpec("systems", "Systèmes et performance", "Architecture, exécution et optimisation.",
              ("systeme", "performance", "optimiser", "memoire vive", "cpu", "gpu", "android",
               "linux", "windows", "installation", "serveur", "version", "ordinateur")),
    AgentSpec("learning", "Apprentissage et corpus", "Enrichissement contrôlé des connaissances.",
              ("apprendre", "entrainer", "entrainement", "corpus", "apprentissage", "neurone",
               "reseau", "donnees", "indexer")),
    AgentSpec("imagegen", "Génération d'images", "Illustrations procédurales sans modèle ni poids.",
              ("dessine", "dessiner", "genere image", "generer image", "illustration",
               "dessin", "draw", "generate image", "create image")),
)


class IntentRouter:
    def route(self, message: str, limit: int = 3) -> list[AgentSpec]:
        from .image_generation import is_generation_request
        if is_generation_request(message):
            return [next(agent for agent in AGENTS if agent.agent_id == "imagegen")]
        normalized = normalize(message)
        words = set(tokens(message, remove_stop_words=False))
        scored: list[tuple[int, int, AgentSpec]] = []
        for order, spec in enumerate(AGENTS):
            score = 0
            for keyword in spec.keywords:
                key = normalize(keyword)
                if " " in key and key in normalized:
                    score += 3
                elif any(word == key or (len(key) >= 4 and word.startswith(key)) for word in words):
                    score += 2
            scored.append((score, -order, spec))
        ranked = [item for item in sorted(scored, reverse=True) if item[0] > 0]
        if not ranked:
            fallback = next(agent for agent in AGENTS if agent.agent_id == "knowledge")
            return [fallback]
        return [item[2] for item in ranked[:max(1, min(limit, 5))]]
