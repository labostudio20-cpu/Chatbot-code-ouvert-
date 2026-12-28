"""Sparse Echo State Network (Reservoir Computing) for lightweight intent routing.

The recurrent reservoir is randomly initialized and fixed; only its small output
readout is trained. It is a real sparse recurrent network, not a language model.
Actual allocation is capped; billion-node requests are estimates only.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re
import threading
from functools import lru_cache

import numpy as np

@dataclass(frozen=True)
class ReservoirConfig:
    neurons: int = 512
    input_dim: int = 96
    fanout: int = 8
    spectral_scale: float = 0.82
    leak_rate: float = 0.35
    seed: int = 731
    max_allocatable_neurons: int = 100_000

    def validate(self) -> None:
        if not 16 <= self.neurons <= self.max_allocatable_neurons:
            raise ValueError(
                f"Le réservoir réel accepte 16 à {self.max_allocatable_neurons:,} neurones. "
                "Les tailles supérieures sont disponibles uniquement en estimation mémoire."
            )
        if not 8 <= self.input_dim <= 4096:
            raise ValueError("input_dim doit être compris entre 8 et 4096.")
        if not 1 <= self.fanout <= min(256, self.neurons):
            raise ValueError("fanout hors limites.")
        if not 0.05 <= self.spectral_scale <= 0.99:
            raise ValueError("spectral_scale doit appartenir à [0.05, 0.99].")
        if not 0.01 <= self.leak_rate <= 1.0:
            raise ValueError("leak_rate doit appartenir à [0.01, 1].")

def estimate_reservoir_resources(neurons: int, fanout: int = 8,
                                 input_dim: int = 96, classes: int = 13) -> dict:
    """Estimate dense input/readout matrices and sparse recurrent edges without allocating."""
    for value, label in ((neurons, "neurons"), (fanout, "fanout"),
                         (input_dim, "input_dim"), (classes, "classes")):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{label} doit être un entier strictement positif.")
    state = neurons * 4
    input_weights = neurons * input_dim * 4
    recurrent_indices = neurons * fanout * 4
    recurrent_weights = neurons * fanout * 4
    readout = neurons * classes * 4
    biases = classes * 4
    total = state + input_weights + recurrent_indices + recurrent_weights + readout + biases
    return {
        "neurons": neurons,
        "recurrent_synapses": neurons * fanout,
        "input_dim": input_dim,
        "classes": classes,
        "bytes": {
            "state": state,
            "input_weights": input_weights,
            "recurrent_indices": recurrent_indices,
            "recurrent_weights": recurrent_weights,
            "readout_weights": readout,
            "readout_bias": biases,
            "total": total,
        },
        "total_gib": round(total / (1024 ** 3), 3),
        "allocation_performed": False,
    }

class SparseEchoStateNetwork:
    """Fixed sparse recurrent reservoir with deterministic word-to-feature hashing."""
    def __init__(self, config: ReservoirConfig | None = None):
        self.config = config or ReservoirConfig()
        self.config.validate()
        rng = np.random.default_rng(self.config.seed)
        n, fanout = self.config.neurons, self.config.fanout
        self.sources = rng.integers(0, n, size=(n, fanout), dtype=np.int32)
        self.targets = np.repeat(np.arange(n, dtype=np.int32), fanout)
        raw = rng.normal(0.0, 1.0 / math.sqrt(fanout), size=(n, fanout)).astype(np.float32)
        # Row normalization bounds the recurrent contribution without constructing a dense matrix.
        norms = np.maximum(np.sum(np.abs(raw), axis=1, keepdims=True), 1e-6)
        self.recurrent_weights = (raw / norms * self.config.spectral_scale).astype(np.float32)
        self.input_weights = rng.normal(
            0.0, 1.0 / math.sqrt(self.config.input_dim),
            size=(n, self.config.input_dim)
        ).astype(np.float32)
        self.state = np.zeros(n, dtype=np.float32)

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return re.findall(r"[\wÀ-ÿ]+(?:['’-][\wÀ-ÿ]+)*", text.casefold(), flags=re.UNICODE)

    def _features(self, token: str) -> np.ndarray:
        feature = np.zeros(self.config.input_dim, dtype=np.float32)
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=16).digest()
        first = int.from_bytes(digest[:8], "little")
        second = int.from_bytes(digest[8:], "little")
        feature[first % self.config.input_dim] += 1.0
        feature[second % self.config.input_dim] += -0.5 if (digest[0] & 1) else 0.5
        return feature

    def encode(self, text: str, reset: bool = True) -> np.ndarray:
        if reset:
            self.state.fill(0.0)
        tokens = self._tokens(text)
        if not tokens:
            return self.state.copy()
        leak = self.config.leak_rate
        n = self.config.neurons
        for token in tokens:
            features = self._features(token)
            recurrent = np.zeros(n, dtype=np.float32)
            edge_values = (
                self.state[self.sources] * self.recurrent_weights
            ).reshape(-1)
            np.add.at(recurrent, self.targets, edge_values)
            drive = self.input_weights @ features + recurrent
            activated = np.tanh(drive).astype(np.float32)
            self.state = (1.0 - leak) * self.state + leak * activated
        return self.state.copy()

    def reset(self) -> None:
        self.state.fill(0.0)

    def resource_status(self, classes: int = 13) -> dict:
        result = estimate_reservoir_resources(
            self.config.neurons, self.config.fanout, self.config.input_dim, classes
        )
        return {
            **result,
            "runtime": "sparse-echo-state-network",
            "reservoir_is_fixed": True,
            "readout_is_trainable": True,
            "actual_parameters": int(self.input_weights.size + self.recurrent_weights.size),
        }

class ReservoirIntentClassifier:
    def __init__(self, labels: tuple[str, ...], config: ReservoirConfig | None = None,
                 learning_rate: float = 0.08):
        if not labels:
            raise ValueError("Au moins une classe est requise.")
        self.labels = tuple(labels)
        self.reservoir = SparseEchoStateNetwork(config)
        self.learning_rate = float(learning_rate)
        self.readout = np.zeros((len(labels), self.reservoir.config.neurons), dtype=np.float32)
        self.bias = np.zeros(len(labels), dtype=np.float32)
        self.examples_seen = 0
        self._lock = threading.RLock()

    def train_one(self, text: str, label: str) -> None:
        if label not in self.labels:
            raise ValueError("Classe inconnue.")
        with self._lock:
            state = self.reservoir.encode(text, reset=True)
            logits = self.readout @ state + self.bias
            logits -= float(np.max(logits))
            probs = np.exp(np.clip(logits, -30.0, 0.0))
            probs /= max(float(probs.sum()), 1e-12)
            target = self.labels.index(label)
            error = -probs
            error[target] += 1.0
            self.readout += self.learning_rate * error[:, None] * state[None, :]
            self.bias += self.learning_rate * error
            self.examples_seen += 1

    def predict(self, text: str) -> tuple[str, float]:
        with self._lock:
            state = self.reservoir.encode(text, reset=True)
            logits = self.readout @ state + self.bias
            logits -= float(np.max(logits))
            probs = np.exp(np.clip(logits, -30.0, 0.0))
            probs /= max(float(probs.sum()), 1e-12)
            index = int(np.argmax(probs))
            return self.labels[index], float(probs[index])

    @property
    def parameter_count(self) -> int:
        # Readout parameters are trainable; recurrent/input reservoir matrices are fixed.
        return int(self.readout.size + self.bias.size)

    def status(self) -> dict:
        return {
            **self.reservoir.resource_status(len(self.labels)),
            "labels": list(self.labels),
            "training_examples": self.examples_seen,
            "trainable_readout_parameters": self.parameter_count,
            "fixed_reservoir": True,
        }

@lru_cache(maxsize=1)\ndef build_seeded_reservoir_router() -> ReservoirIntentClassifier:
    labels = (
        "dialogue", "knowledge", "reasoning", "software", "science", "memory",
        "vision", "research", "verification", "workspace", "systems", "learning", "imagegen",
    )
    samples = {
        "dialogue": ["bonjour comment vas tu", "explique cette phrase", "traduis en français",
                     "mbote", "hello"],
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
        "imagegen": ["dessine une voiture", "génère une image de montagne", "draw a cat",
                     "generate an image of a robot"],
    }
    network = ReservoirIntentClassifier(labels)
    for _ in range(6):
        for label, phrases in samples.items():
            for phrase in phrases:
                network.train_one(phrase, label)
    return network
