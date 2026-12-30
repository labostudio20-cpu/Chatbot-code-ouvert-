# Chatbot Code Ouvert — Cerveau local multi-agents

Assistant local **sans fournisseur, sans clé API et sans connexion Internet nécessaire** pour ses fonctions principales. Il combine un orchestrateur, treize spécialistes déterministes, une base documentaire SQLite, une mémoire par conversation, des outils mathématiques sûrs, un espace de travail confiné et une interface HTTP locale.

> **Transparence :** cette version n'est pas un LLM génératif comparable à ChatGPT. Elle ne prétend pas posséder des milliards de neurones. Elle répond à partir des connaissances réellement indexées et des outils exécutables ; lorsqu'elle ne trouve pas de preuve, elle le dit. Un nombre de neurones affiché dans une configuration ne crée pas un modèle entraîné.

## Démarrage

Python 3.10 ou plus récent, Pillow et NumPy (installés automatiquement par le projet). Aucun modèle neuronal ou fichier de poids n'est téléchargé au démarrage :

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

Vision et entraînement facultatifs :

```bash
python -m pip install -e ".[vision]"
python -m pip install -e ".[vision-training]"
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

Les treize profils et leurs gestionnaires dédiés sont désormais visibles dans le dossier racine `agents/` : un module Python par spécialiste, plus le registre central. Le cerveau dominant sélectionne les spécialistes utiles et l'orchestrateur coordonne leurs résultats. Ce sont des modules logiciels spécialisés, pas treize LLM indépendants.

Le dossier racine `generation_d_images_agent/` est un sous-système de génération, pas un 14e agent et pas une entrée supplémentaire dans le registre. Le spécialiste `imagegen` (déjà l'un des treize) l'utilise.

## Capacités incluses

- Recherche locale pondérée dans les documents indexés.
- Corpus de départ en français, extensible en important des fichiers.
- Mémoire SQLite locale, séparée par identifiant de conversation.
- Résolution prudente des suivis courts avec le contexte récent.
- Calculatrice basée sur l'AST Python (aucun eval).
- Conversions d'unités courantes et statistiques de texte.
- Analyse locale d'images : couleurs, contours, régions connexes, rectangles normalisés et aperçus de segments ; OCR avec Tesseract si installé. Sans checkpoint local, aucune catégorie d'objet n'est inventée.
- Petit CNN de régions entraînable depuis une initialisation aléatoire sur des crops étiquetés locaux ; aucun poids préentraîné requis.
- Transformation d'images ordinaires (crayon, aquarelle, pixel art, cartoon, sépia, néon, etc.) par filtres Pillow, sans poids.
- Génération PNG par scènes géométriques, art abstrait, fractales, arbres et textures matériaux : aucun poids préentraîné ; les moteurs supplémentaires utilisent NumPy/Pillow.
- Extraction d'images d'archives ZIP sans extraire les chemins arbitraires.
- API HTTP locale et interface navigateur.
- Lecture/écriture de fichiers confinée à workspace/, avec approbation explicite pour écrire.
- Tests unitaires sans service externe.

## Ajouter des connaissances

```bash
python -m brainhub.cli ingest ./mes_documents
```

Les fichiers texte et code pris en charge sont indexés localement. Les répertoires sensibles, caches, dépendances et fichiers volumineux sont ignorés par sécurité.

## Vision locale et extraction des régions

L'analyse Pillow/NumPy décode l'image, calcule les couleurs dominantes et les contours, segmente des zones colorées connexes et retourne leurs rectangles normalisés. Les grandes régions disposent d'un aperçu PNG distinct. Ces zones sont des segments de pixels, pas la certitude qu'un segment corresponde à un objet entier.

Pour exporter les segments :
```bash
python -m brainhub.cli vision-extract photo.png --output-dir ./vision-crops
```

Pour apprendre des catégories à partir de crops étiquetés, préparer un dossier par classe (par exemple `dataset/chat/`, `dataset/chien/`, `dataset/voiture/`). Placer dans ces dossiers des crops vérifiés manuellement, avec au moins trois images par classe. Puis :
```bash
python -m pip install -e ".[vision-training]"
python -m brainhub.cli vision-train ./dataset --epochs 8
python -m brainhub.cli vision-status
```

Ce petit CNN démarre avec des poids aléatoires et apprend uniquement à partir du dataset local fourni. Il ne devient pas un détecteur universel ; la qualité doit être évaluée sur des images distinctes. Sans checkpoint entraîné, les régions restent sans nom et l'état de modération demeure `not_classified`. Le système ne devine pas si une image appartient à une catégorie sensible quand il ne possède pas de classifieur vérifié.

## Langues locales

Les graines exactes du Cerveau source sont reprises pour le français, l'anglais et le lingala. Elles comportent seulement trois concepts partiellement couverts ; les autres langues sont déclarées mais ne sont pas encore initialisées. Exemple :
```bash
python -m brainhub.cli translate "Bonjour" --to lingala
```
Une phrase générale qui ne figure pas dans le micro-lexique n'est pas traduite par invention.

## Cerveau neuronal local et Reservoir Computing

Le dossier `brainhub/cereau_core/` contient un Transformer causal local inspiré de l'architecture Cerveau V2 : RoPE, RMSNorm, SwiGLU et tokenizer UTF-8 réversible. Il démarre sans checkpoint ; l'entraînement est optionnel et part des poids aléatoires.

```bash
python -m pip install -e ".[neural-training]"
python -m brainhub.cli cereau-train ./mon-corpus --epochs 1 --batch-size 2 --max-steps 200
python -m brainhub.cli cereau-status
```

Le checkpoint existant n'est jamais écrasé par le formateur ; utilise un nouveau chemin avec `--output`. Pour charger un chemin personnalisé, définis `BRAINHUB_CEREAU_CHECKPOINT` avant le lancement. L'activation de génération requiert toujours `BRAINHUB_ENABLE_CEREAU_GENERATION=1`.

Le Transformer ne génère du texte qu'après un entraînement réel et l'activation explicite de `BRAINHUB_ENABLE_CEREAU_GENERATION=1`. Aucun poids de langage n'est téléchargé. Le tokenizer UTF-8 accepte plusieurs alphabets mais ne confère pas de compétence linguistique sans corpus et évaluation.

Le routeur intègre un ESN clairsemé de 512 unités et 4 096 synapses récurrentes pour le classement d'intentions. `reservoir-status` calcule les coûts mémoire pour des réseaux plus grands sans les allouer. Le réservoir n'est pas un générateur de texte.

Voir `docs/CERVEAU_CORE.md` pour les profils, les commandes et les limites.

## Génération d'images sans poids

Dans le chat, écris par exemple « Dessine une voiture au coucher du soleil ». L'image PNG apparaît directement dans la réponse.

En ligne de commande :

```bash
python -m brainhub.cli generate "Dessine un robot" --engine scene --output=robot.png --width=512 --height=512
python -m brainhub.cli generate "art abstrait néon" --engine bloom --seed 42 --output=abstrait.png
python -m brainhub.cli generate "fractale de Mandelbrot" --engine fractal --output=fractale.png
python -m brainhub.cli generate "un cerisier en fleurs au printemps" --engine tree --seed 42 --output=cerisier.png
python -m brainhub.cli generate "texture de bois de noyer" --engine material --seed 42 --output=noyer.png
```

API : `POST /generate` avec un corps JSON comme `{"prompt":"Dessine une maison","width":512,"height":512}`. La réponse contient un PNG encodé en base64 et ses métadonnées.

Le moteur `scene` dessine des sujets géométriques prédéfinis ; `bloom` produit de l'art abstrait déterministe adapté du backend sans poids de Nova (MIT) ; `fractal` calcule Mandelbrot/Julia ; `tree` génère des arbres par croissance stochastique ; `material` crée des textures bois, métal, papier, plastique et marbre. Aucun de ces moteurs n'est un réseau neuronal entraîné : ils ne produisent pas des photographies réalistes ni une compréhension sémantique libre. Les fichiers sont archivés dans `~/.chatbot-code-ouvert/image_gallery/` avec une fiche JSON et un manifeste.

## Image vers image sans poids

Dans l'interface, choisis « Transformer », joins une image et écris un style dans la zone de texte, par exemple « effet crayon » ou « aquarelle ». La transformation applique un traitement local classique aux pixels ; elle ne reconnaît pas sémantiquement les objets et n'ajoute pas de nouveaux objets réalistes.

En ligne de commande :

```bash
python -m brainhub.cli transform photo.jpg "aquarelle" --output=photo-aquarelle.png
```

API : `POST /transform` avec `filename`, `image_base64` et `prompt`. La sortie est un PNG local encodé en base64.

## API locale

- GET /health
- POST /chat — JSON : {"message":"...", "conversation_id":"ma-session"}
- POST /vision — JSON : {"filename":"image.png","image_base64":"..."} ; renvoie les régions et leurs aperçus PNG séparés.
- POST /translate — JSON : {"text":"Bonjour","target_language":"lingala"} ; lexique exact uniquement.
- POST /generate — JSON : {"prompt":"Dessine un robot","width":512,"height":512}
- POST /transform — JSON : {"filename":"photo.jpg","image_base64":"...","prompt":"effet crayon"}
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

## StyleGAN2-ADA facultatif : entraîner ses propres poids

Le code source officiel StyleGAN2-ADA est rangé dans `third_party/stylegan2-ada-pytorch/`, avec sa licence. Les profils Scaling-Up XXL et XXXL ont été ajoutés pour permettre un entraînement depuis une initialisation aléatoire. Aucun checkpoint préentraîné n'est inclus et les URL réseau de poids sont bloquées dans cette copie.

```bash
python -m brainhub.cli stylegan2-train --data ./mon-dataset --outdir ./training-runs --config scaling-up-xxl --gpus 1
```

Après un entraînement réussi, utiliser un checkpoint local :

```bash
python -m brainhub.cli stylegan2-generate --network ./training-runs/mon-run/network-snapshot-000000.pkl --outdir ./sorties --seeds 0-3
python -m brainhub.cli stylegan2-project --network ./training-runs/mon-run/network-snapshot-000000.pkl --target ./photo.jpg --outdir ./projection
```

**Prérequis importants :** PyTorch, CUDA, NVCC et un GPU NVIDIA. Le dépôt officiel recommande au moins 12 Go de VRAM pour ses essais. StyleGAN2 n'est pas un modèle texte-image généraliste : ses échantillons dépendent du dataset d'entraînement. Le code NVIDIA est soumis à une licence non commerciale de recherche/évaluation ; lire `third_party/stylegan2-ada-pytorch/LICENSE.txt` avant toute redistribution ou utilisation.

Le transfert des archives reçues est suivi dans `data/received_archives_manifest.json` et `docs/RECEIVED_ARCHIVES_TRANSFER.md`. Le workflow `Import pinned AI source projects and publish reconstructed archives` importe les dossiers sources exacts dans `third_party/model-sources/` et publie les ZIP reconstruits comme artefact Actions.

Voir docs/ARCHITECTURE.md, docs/ROADMAP.md, docs/CERVEAU_CORE.md, docs/CERVEAU_FUSION.md, docs/REFERENCE_ECOSYSTEM.md, docs/RECEIVED_ARCHIVES_TRANSFER.md, docs/IMAGE_GENERATION.md, docs/IMAGE_GENERATION_SOURCES.md, docs/SCALING_UP_STYLEGAN2.md et SECURITY.md.
