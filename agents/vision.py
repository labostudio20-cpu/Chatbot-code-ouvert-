from .base import AgentSpec
from brainhub.text import normalize

SPEC = AgentSpec(
    "vision",
    "Vision et documents",
    "Inspection des pixels, régions, coordonnées, OCR et classifieur local entraînable.",
    ("image", "photo", "png", "jpg", "jpeg", "vision", "ocr", "pdf",
     "capture", "photographie", "document scanne", "objet", "region", "pixels"),
)

def summarize(agent, question, conversation_id, evidence_count):
    q = normalize(question)
    if any(word in q for word in ("image", "photo", "ocr", "pdf", "objet", "region", "pixel")):
        return (
            "Vision : POST /vision décode l'image, calcule les couleurs, contours, "
            "régions connexes et coordonnées, fournit des crops séparés et extrait le texte "
            "avec Tesseract si installé. Pour attribuer des noms d'objets, entraîne le petit "
            "CNN local avec python -m brainhub.cli vision-train DATASET. Sans checkpoint "
            "entraîné, le système n'invente pas de classes d'objets. La modération visuelle "
            "reste non classée tant qu'un corpus dédié n'est pas créé."
        )
    return ""
