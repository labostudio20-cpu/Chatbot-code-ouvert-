# Vision avancée — détecteur d'objets entraînable depuis zéro

## État réel du pipeline

Le pipeline historique brainhub/vision.py décode les images, applique l'orientation EXIF,
calcule les couleurs et les contours, segmente des composantes de pixels connexes, renvoie
les rectangles normalisés et des aperçus PNG, puis lance l'OCR si Tesseract est installé.
Le classifieur brainhub/vision_training.py peut attribuer une classe à ces crops après
entraînement. Ces composantes colorées ne sont pas nécessairement des objets.

Cette extension ajoute un vrai modèle de détection supervisée : il prédit une classe et une
boîte englobante à partir d'une image. Le réseau est initialisé aléatoirement ; aucun modèle
préentraîné, hub, API ou téléchargement de poids n'est utilisé.

## Architecture et limites

- Entrée RGB letterbox en 128 × 128.
- CNN compact construit avec PyTorch.
- Tête sur grille 16 × 16 : présence, classes, centre et taille de boîte.
- Une boîte cible maximum par cellule ; collisions comptées, annotations concurrentes ignorées.
- Apprentissage à partir d'un fichier d'annotations COCO JSON.
- Inférence locale, seuil de confiance et suppression non maximale (NMS).
- Coordonnées renvoyées dans l'image d'origine, en pixels et normalisées.

Il s'agit d'un détecteur expérimental compact. Les métriques train/validation sont des pertes,
pas une mAP certifiée. Il faut un jeu de test indépendant, des annotations correctes et une
évaluation par classe avant un usage opérationnel important.

## Préparer un dataset COCO

Le répertoire d'images doit contenir les images listées dans images[].file_name.
Le JSON doit avoir les listes standards images, categories et annotations.
Chaque annotation utilise image_id, category_id et bbox: [x, y, largeur, hauteur]
en pixels dans l'image d'origine. Les chemins absolus et les chemins qui sortent du répertoire
d'images sont refusés.

Exemple minimal :

    {
      "images": [
        {"id": 1, "file_name": "image-001.jpg"},
        {"id": 2, "file_name": "image-002.jpg"}
      ],
      "categories": [{"id": 1, "name": "voiture"}],
      "annotations": [
        {"id": 1, "image_id": 1, "category_id": 1, "bbox": [20, 30, 140, 80]}
      ]
    }

En pratique, il faut de nombreuses images diverses par classe, des boîtes vérifiées et une
séparation train/validation/test sans doublons entre les ensembles.

## Entraîner sans poids préentraînés

    python -m pip install -e ".[vision-training]"
    python scripts/train_vision_detector.py --annotations ./dataset/annotations.json --images ./dataset/images --epochs 20

Le checkpoint est enregistré localement sous
~/.chatbot-code-ouvert/vision_models/object_detector_from_scratch.pt.
Un checkpoint existant n'est jamais écrasé automatiquement ; utiliser --output pour créer
une nouvelle expérience.

## Détecter des objets

    python scripts/detect_vision_objects.py ./photo.jpg

Ou appeler POST /vision-detect avec un JSON contenant filename et image_base64.
Chaque détection contient la classe apprise, le score, bbox normalisé, bbox_pixels et le centre.
Quand aucun checkpoint n'existe, la route répond status=not_trained, sans nom d'objet inventé.

## Modération et limites de connaissance

La détection d'objets ordinaires n'est pas un classifieur de contenu sensible. Le champ
content_safety reste not_classified tant qu'un système distinct évalué et activé n'existe pas.
Le moteur ne prétend jamais avoir classé un contenu qu'il n'a pas appris à reconnaître.

Le détecteur ne reconnaît que les classes de son dataset. Il ne comprend pas automatiquement
toutes les images, toutes les scènes ou toutes les catégories d'objets. Aucun modèle neuronal
entraîné ne garantit 100 % de reconnaissance universelle.

## Différence avec les fonctions historiques

La segmentation colorimétrique extrait des régions de pixels ; l'OCR localise du texte ;
le classifieur régional classe les crops ; le nouveau détecteur prédit directement des boîtes
et des catégories apprises. La transformation Pillow change les pixels, et les moteurs
procéduraux dessinent des compositions : ce sont des composants séparés.
