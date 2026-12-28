from .base import AgentSpec
import os, platform
from brainhub.text import normalize
SPEC=AgentSpec("systems","Systèmes et performance","Architecture, exécution et optimisation.",("systeme","performance","optimiser","memoire vive","cpu","gpu","android","linux","windows","installation","serveur","version","ordinateur"))
def summarize(agent, question, conversation_id, evidence_count):
    q=normalize(question)
    if any(w in q for w in ("systeme","performance","cpu","version","ordinateur")):
        return f"Système local : {platform.system()} {platform.release()} ; Python {platform.python_version()} ; {os.cpu_count() or 'inconnu'} processeur(s) logique(s)."
    return ""
