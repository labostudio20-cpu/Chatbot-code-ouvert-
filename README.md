# Chatbot Code Ouvert — Cerveau local multi-agents

Assistant local **sans fournisseur, sans clé API et sans connexion Internet nécessaire** pour ses fonctions principales. Il combine un orchestrateur, treize spécialistes déterministes, une base documentaire SQLite, une mémoire par conversation, des outils mathématiques sûrs, un espace de travail confiné et une interface HTTP locale.

> **Transparence :** cette version n'est pas un LLM génératif comparable à ChatGPT. Elle ne prétend pas posséder des milliards de neurones. Elle répond à partir des connaissances réellement indexées et des outils exécutables ; lorsqu'elle ne trouve pas de preuve, elle le dit. Un nombre de neurones affiché dans une configuration ne crée pas un modèle entraîné.

## Démarrage

Python 3.10 ou plus récent, sans dépendance externe :

```bash
python -m brainhub.cli status
python -m brainhub.cli ask "Explique la différence entre Python et Java"
python -m brainhub.cli serve
```

Puis ouvrir http://127.0.0.1:8765.

Installation développeur :

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

Vision facultative :

```bash
python -m pip install -e ".[vision]"
```

Pour l'OCR, installer également le programme système Tesseract et les langues de données souhaitées (par exemple français et anglais).

## Les treize agents

1. Dialogue et compréhension linguistique
2. Recherche et récupération de connaissances
3. Raisonnement structuré et planification
4. Programmation et analyse de code
5. Mathématiques et sciences
6. Mémoire et contexte conversationnel
7. Vision et documents (OCR et métadonnées)
8. Recherche et comparaison
9. Vérification et qualité des preuves
10. Tâches et espace de travail
11. Systèmes et performance
12. Apprentissage et curation du corpus
13. Génération procédurale d'images (sans modèle ni poids)

Le cerveau dominant sélectionne les spécialistes utiles et l'orchestrateur coordonne leurs résultats. Les treize spécialistes sont des modules logiciels, pas treize LLM indépendants. La génération d'images est une fonction procédurale distincte, sans apprentissage neuronal.

## Capacités incluses

- Recherche locale pondérée dans les documents indexés.
- Corpus de départ en français, extensible en important des fichiers.
- Mémoire SQLite locale, séparée par identifiant de conversation.
- Résolution prudente des suivis courts avec le contexte récent.
- Calculatrice basée sur l'AST Python (aucun eval).
- Conversions d'unités courantes et statistiques de texte.
- Analyse d'images avec Pillow si installé ; OCR avec Tesseract si installé.
- Génération d'illustrations PNG par règles géométriques avec Python standard, sans modèle, poids ou dépendance externe.
- Extraction d'images d'archives ZIP sans extraire les chemins arbitraires.
- API HTTP locale et interface navigateur.
- Lecture/écriture de fichiers confinée à workspace/, avec approbation explicite pour écrire.
- Tests unitaires sans service externe.

## Ajouter des connaissances

```bash
python -m brainhub.cli ingest ./mes_documents
```

Les fichiers texte et code pris en charge sont indexés localement. Les répertoires sensibles, caches, dépendances et fichiers volumineux sont ignorés par sécurité.

## Génération d'images sans poids

Dans le chat, écris par exemple « Dessine une voiture au coucher du soleil ». L'image PNG apparaît directement dans la réponse.

En ligne de commande :

```bash
python -m brainhub.cli generate "Dessine un robot" --output=robot.png --width=512 --height=512
```

API : `POST /generate` avec un corps JSON comme `{"prompt":"Dessine une maison","width":512,"height":512}`. La réponse contient un PNG encodé en base64 et ses métadonnées.

Ce moteur dessine des scènes et des formes prédéfinies. Il ne produit pas de photographies réalistes et ne comprend pas librement toutes les descriptions.

## API locale

- GET /health
- POST /chat — JSON : {"message":"...", "conversation_id":"ma-session"}
- POST /vision — JSON : {"filename":"image.png","image_base64":"..."}
- POST /generate — JSON : {"prompt":"Dessine un robot","width":512,"height":512}
- GET / — interface de chat.

L'API écoute uniquement sur 127.0.0.1 par défaut. Ne l'exposez pas publiquement sans authentification, TLS, limites de débit et revue de sécurité.

## Limites honnêtes

- Pas de compréhension sémantique générale d'image sans modèle de vision entraîné.
- La génération sans poids reste procédurale : formes et scènes stylisées, pas de photoréalisme.
- L'OCR lit le texte visible ; il ne décrit pas à lui seul les objets et la scène.
- Le corpus initial reste limité : la qualité des réponses dépend de la qualité et de la couverture des documents importés.
- La mémoire conserve le contexte, elle ne transforme pas automatiquement les échanges en connaissances fiables.
- Les actions sur fichiers sont limitées à un espace de travail local ; aucune commande système arbitraire n'est exécutée.
- Une IA générale de niveau humain ou ChatGPT exige un modèle entraîné à grande échelle, des données, une évaluation et des ressources de calcul substantielles.

Voir docs/ARCHITECTURE.md, docs/ROADMAP.md et SECURITY.md.
