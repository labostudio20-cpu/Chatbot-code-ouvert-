from .base import AgentSpec
SPEC=AgentSpec("imagegen","Génération d'images","Coordination des moteurs d'images locaux, sans poids préentraînés.",("dessine","dessiner","genere image","generer image","illustration","dessin","draw","generate image","create image","image de","crée une image","texture","arbre","tree","materiau","metal","bois","wood","marbre","marble"))
def summarize(agent, question, conversation_id, evidence_count):
    return ("Génération d'images : le dossier séparé generation_d_images_agent contient le moteur de scènes, "
            "le moteur artistique procédural adapté de Nova, le moteur fractal, le moteur d'arbres et le générateur de textures matériaux. Ces voies fonctionnent sans "
            "poids. Les transformations Pillow restent distinctes. StyleGAN2-ADA est uniquement un code "
            "d'entraînement facultatif : il exige ensuite un checkpoint local et du matériel adapté.")
