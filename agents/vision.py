from .base import AgentSpec
from brainhub.text import normalize

SPEC = AgentSpec(
    "vision",
    "Vision et documents",
    "Inspection des pixels, régions, coordonnées, OCR et détection d'objets entraînable localement.",
    ("image", "photo", "png", "jpg", "jpeg", "vision", "ocr", "pdf",
     "capture", "photographie", "document scanne", "objet", "region", "pixels",
     "detecter", "detection", "bounding box", "boite englobante"),
)


def summarize(agent, question, conversation_id, evidence_count):
    q = normalize(question)
    if any(word in q for word in (
        "image", "photo", "ocr", "pdf", "objet", "region", "pixel",
        "detecter", "detection", "boite englobante",
    )):
        return (
            "Vision : POST /vision décode l'image, calcule couleurs, contours et régions "
            "connexes, fournit des coordonnées et crops, et extrait le texte avec Tesseract "
            "si installé. Cela segmente des pixels, pas nécessairement des objets complets. "
            "Pour obtenir des boîtes et des classes d'objets apprises, entraîne le détecteur "
            "local avec scripts/train_vision_detector.py sur des annotations COCO, puis "
            "utilise POST /vision-detect ou scripts/detect_vision_objects.py. Il démarre "
            "avec des paramètres aléatoires : aucun poids préentraîné n'est téléchargé. "
            "Sans dataset et checkpoint validés, les objets restent non classés. "
            "La modération de contenu sensible n'est pas activée par ce détecteur."
        )
    return ""
