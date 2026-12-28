# Génération et transformation d'images

Le spécialiste enregistré `imagegen` coordonne le sous-système `generation_d_images_agent/`. Ce dossier est volontairement séparé du registre et ne crée pas de 14e spécialiste.

## Moteurs texte vers image sans poids préentraînés

- `scene` : conserve le moteur géométrique existant, avec des formes et des scènes programmées.
- `bloom` : backend artistique procédural adapté de Nova (MIT), avec bruit multi-échelle, dégradés, halos et particules ; il produit de l'art abstrait, pas des objets sémantiquement fidèles.
- `fractal` : calcul mathématique des ensembles de Mandelbrot et Julia.

```bash
python -m brainhub.cli generate "Dessine un robot" --engine scene --output robot.png
python -m brainhub.cli generate "art abstrait néon" --engine bloom --seed 42 --output abstrait.png
python -m brainhub.cli generate "fractale de Mandelbrot" --engine fractal --output fractale.png
```

`--engine auto` sélectionne selon les termes de la consigne. Le moteur `scene` reste le choix par défaut pour un sujet concret. Les moteurs `bloom` et `fractal` acceptent de 64 à 1 024 pixels par côté ; le moteur de scènes existant accepte de 128 à 768 pixels par côté.

Le parseur de prompts pondérés reconnaît les groupes `(mot)`, `[mot]` et `(mot:1.3)`. Les pondérations sont exposées dans les métadonnées ; elles ne transforment pas les moteurs procéduraux en réseaux sémantiques.

Les générations du chat sont archivées en PNG, JSON et manifeste dans `~/.chatbot-code-ouvert/image_gallery/`. Le nom et le seed permettent de retrouver une sortie et de reproduire les moteurs déterministes.

## Image vers image sans poids

L'interface permet de joindre une image puis de choisir « Transformer ». Les filtres disponibles sont crayon, aquarelle, pixel art, cartoon, noir et blanc, sépia, néon, couleurs vives, pastel, netteté et flou.

```bash
python -m brainhub.cli transform photo.jpg "effet crayon" --output photo-crayon.png
```

Pillow applique un traitement classique aux pixels ; il ne reconnaît pas les objets et ne remplace pas un éditeur génératif sémantique.

## StyleGAN2-ADA facultatif

Le code source NVIDIA est conservé dans `third_party/stylegan2-ada-pytorch/`. Deux profils expérimentaux Scaling-Up permettent un entraînement depuis une initialisation aléatoire sur un dataset local :

```bash
python -m brainhub.cli stylegan2-train --data ./mon-dataset --outdir ./training-runs --config scaling-up-xxl --gpus 1
```

Une fois l'entraînement terminé, le réseau peut générer à partir du checkpoint local obtenu. Cela exige PyTorch, CUDA, NVCC et un GPU NVIDIA puissant. Aucun checkpoint préentraîné n'est inclus ni téléchargé. StyleGAN2 n'est pas conditionné par du texte et apprend le domaine de son dataset. La licence NVIDIA dans ce dépôt limite le code à la recherche/évaluation non commerciale.

## Ce que « sans poids » signifie

Un modèle neuronal préentraîné a besoin de ses poids pour produire des résultats appris. Le fait de télécharger le code source ne télécharge pas le réseau entraîné. La contrainte « aucun fichier de poids » permet ici des moteurs procéduraux déterministes, mais pas un modèle texte-image photoréaliste préentraîné. Les modèles open-weight comme les modèles de diffusion ne sont donc pas présentés comme utilisables sans leurs fichiers de poids.

Pour plus de détails et les licences, voir `generation_d_images_agent/README.md` et `generation_d_images_agent/LICENSE-NOVA-MIT.txt`.
