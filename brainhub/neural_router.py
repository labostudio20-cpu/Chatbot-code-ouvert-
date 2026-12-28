"""Classifieur local compact : route les intentions, il ne génère pas de langage général."""
from __future__ import annotations

import math
import re
from collections import defaultdict


class OnlineIntentNetwork:
    def __init__(self, labels: tuple[str, ...], learning_rate: float = 0.08):
        if not labels:
            raise ValueError("Au moins une classe est nécessaire")
        self.labels = labels
        self.learning_rate = learning_rate
        self.weights: dict[tuple[str, str], float] = defaultdict(float)
        self.bias = {label: 0.0 for label in labels}
        self.examples_seen = 0

    @staticmethod
    def _features(text: str) -> dict[str, float]:
        words = re.findall(r"[a-z0-9_+#.-]{2,}", text.casefold())
        features: dict[str, float] = {}
        for word in words:
            key = "w:" + word
            features[key] = features.get(key, 0.0) + 1.0
        for left, right in zip(words, words[1:]):
            key = "b:" + left + "_" + right
            features[key] = features.get(key, 0.0) + 0.5
        return features

    def train_one(self, text: str, label: str) -> None:
        if label not in self.bias:
            raise ValueError("Classe inconnue")
        features = self._features(text)
        logits = {
            candidate: self.bias[candidate] + sum(
                self.weights[(candidate, feature)] * value
                for feature, value in features.items()
            )
            for candidate in self.labels
        }
        maximum = max(logits.values())
        exps = {key: math.exp(max(-30.0, value - maximum)) for key, value in logits.items()}
        total = sum(exps.values()) or 1.0
        for candidate in self.labels:
            error = (1.0 if candidate == label else 0.0) - exps[candidate] / total
            self.bias[candidate] += self.learning_rate * error
            for feature, value in features.items():
                self.weights[(candidate, feature)] += self.learning_rate * error * value
        self.examples_seen += 1

    def predict(self, text: str) -> tuple[str, float]:
        features = self._features(text)
        logits = {
            label: self.bias[label] + sum(
                self.weights[(label, feature)] * value for feature, value in features.items()
            )
            for label in self.labels
        }
        maximum = max(logits.values())
        exps = {key: math.exp(max(-30.0, value - maximum)) for key, value in logits.items()}
        total = sum(exps.values()) or 1.0
        probabilities = {key: value / total for key, value in exps.items()}
        best = max(probabilities, key=probabilities.get)
        return best, probabilities[best]

    @property
    def parameter_count(self) -> int:
        return len(self.weights) + len(self.bias)


def build_seeded_router() -> OnlineIntentNetwork:
    from .router import AGENTS

    network = OnlineIntentNetwork(tuple(agent.agent_id for agent in AGENTS))
    examples = {
        "dialogue": ["bonjour comment vas tu", "explique cette phrase", "traduis en français"],
        "knowledge": ["cherche dans le corpus", "donne une définition", "explique cette connaissance"],
        "reasoning": ["décompose ce problème", "organise un plan", "analyse les étapes"],
        "software": ["écris du code python", "corrige cette erreur java", "crée une api"],
        "science": ["calcule 12 fois 8", "résous une équation", "explique la physique"],
        "memory": ["rappelle notre conversation", "quel était le sujet précédent"],
        "vision": ["analyse cette image", "extrais le texte de cette photo", "lis ce pdf"],
        "research": ["compare ces deux solutions", "quels sont les avantages"],
        "verification": ["vérifie cette affirmation", "quelles sont les preuves"],
        "workspace": ["liste les fichiers", "crée un document dans le dossier"],
        "systems": ["optimise les performances cpu", "installe sur android"],
        "learning": ["entraîne le classifieur", "ajoute des connaissances au corpus"],
        "imagegen": ["dessine une voiture", "genere une image de montagne", "cree une illustration",
                     "draw a cat", "generate an image of a robot"],
    }
    for label, samples in examples.items():
        for sample in samples:
            network.train_one(sample, label)
    return network
