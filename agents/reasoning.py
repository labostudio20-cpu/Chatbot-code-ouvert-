from .base import AgentSpec
from brainhub.text import normalize
SPEC=AgentSpec("reasoning","Raisonnement et planification","Décomposition et organisation des tâches.",("raisonnement","plan","etape","strategie","analyser","decision","logique","probleme","objectif"))
def summarize(agent, question, conversation_id, evidence_count):
    q=normalize(question)
    if any(w in q for w in ("plan","etape","organise","comment faire","strategie")):
        return "Raisonnement : formule l'objectif, identifie les contraintes, décompose le travail en étapes vérifiables, puis contrôle chaque résultat."
    return ""
