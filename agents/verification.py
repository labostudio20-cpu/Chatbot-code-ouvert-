from .base import AgentSpec
SPEC=AgentSpec("verification","Vérification et preuves","Contrôle des affirmations et des incertitudes.",("verifie","preuve","fiable","exact","source","incertain","controle"))
def summarize(agent, question, conversation_id, evidence_count):
    return f"Vérification : {evidence_count} élément(s) documentaire(s) retrouvé(s). Une source interne n'est pas, à elle seule, une confirmation indépendante."
