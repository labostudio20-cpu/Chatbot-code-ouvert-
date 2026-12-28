from .base import AgentSpec
from brainhub.text import normalize
SPEC=AgentSpec("workspace","Tâches et espace de travail","Actions limitées sur les fichiers autorisés.",("fichier","dossier","lire","ecrire","creer","organiser","extraire","modifier","liste","lister","affiche"))
def summarize(agent, question, conversation_id, evidence_count):
    q=normalize(question)
    if ("liste" in q or "affiche" in q or "lister" in q) and ("fichier" in q or "dossier" in q):
        try:
            items=agent.workspace.list_files(".")
            return "Espace de travail : "+(", ".join(items[:20]) if items else "aucun fichier pour le moment")
        except OSError:
            return "Espace de travail : impossible de lire le répertoire autorisé."
    return ""
