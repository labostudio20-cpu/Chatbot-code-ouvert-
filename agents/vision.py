from .base import AgentSpec
from brainhub.text import normalize
SPEC=AgentSpec("vision","Vision et documents","Images, OCR et extraction de contenu documentaire.",("image","photo","png","jpg","jpeg","vision","ocr","pdf","capture","photographie","document scanne"))
def summarize(agent, question, conversation_id, evidence_count):
    q=normalize(question)
    if any(w in q for w in ("image","photo","ocr","pdf")):
        return "Vision : POST /vision lit les propriétés d'une image ; Tesseract peut ajouter l'OCR si installé. Cela ne remplace pas un modèle de compréhension générale des scènes."
    return ""
