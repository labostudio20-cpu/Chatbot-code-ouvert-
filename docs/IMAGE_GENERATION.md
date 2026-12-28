# Génération et transformation d'images

Le spécialiste `imagegen` expose trois voies locales, sans checkpoint externe obligatoire.

## 1. Texte vers image procédural

Le moteur Python standard analyse une partie des mots-clés de la consigne et choisit des scènes intégrées (voiture, maison, robot, chat, fleur, ville, paysage, abstrait). Il dessine des dégradés et des formes géométriques puis encode un PNG avec `struct` et `zlib`.

```bash
python -m brainhub.cli generate "Dessine un robot" --output=robot.png --width=512 --height=512
```

API : `POST /generate`, JSON `{"prompt":"Dessine une voiture au coucher du soleil","width":512,"height":512}`.

Ce moteur fonctionne immédiatement, sans poids, mais n'est pas un générateur photoréaliste ou un interpréteur libre du langage.

## 2. Image vers image par traitement classique

L'utilisateur joint une image puis choisit « Transformer » dans l'interface. L'instruction peut être : crayon, aquarelle, pixel art, cartoon, noir et blanc, sépia, néon, couleurs vives, pastel, netteté ou flou.

```bash
python -m brainhub.cli transform photo.jpg "effet crayon" --output=photo-crayon.png
```

API : `POST /transform` avec les champs `filename`, `image_base64` et `prompt`. Pillow décode l'image puis applique le filtre choisi. Aucune IA, aucun poids ou service réseau n'est requis. Cette voie transforme les pixels ; elle ne comprend pas la scène et ne peut pas inventer des objets cohérents à la demande.

## 3. StyleGAN2-ADA entraîné localement (facultatif)

Le code officiel est conservé dans `third_party/stylegan2-ada-pytorch/`. Les modifications Scaling-Up apportent deux profils de canaux :

- `scaling-up-xxl` : environ 150 M de paramètres rapportés dans l'article.
- `scaling-up-xxxl` : environ 250 M de paramètres rapportés dans l'article et un espace latent de 1024.

Entraînement depuis une initialisation aléatoire :

```bash
python -m brainhub.cli stylegan2-train --data ./mon-dataset --outdir ./training-runs --config scaling-up-xxl --gpus 1
```

Après l'entraînement, donner un checkpoint local explicite :

```bash
python -m brainhub.cli stylegan2-generate --network ./training-runs/mon-run/network-snapshot-000000.pkl --outdir ./sorties --seeds 0-3
python -m brainhub.cli stylegan2-project --network ./training-runs/mon-run/network-snapshot-000000.pkl --target ./photo.jpg --outdir ./projection
```

Aucun poids préentraîné n'est inclus ou téléchargé. Le réseau apprend à partir du dataset et crée ensuite ses propres checkpoints locaux. Ce processus exige PyTorch, CUDA, NVCC et un GPU NVIDIA puissant. StyleGAN2 génère des échantillons du domaine d'entraînement ; ce n'est pas un modèle texte-image généraliste. La projection d'image exige un checkpoint local.

## Limites fondamentales

- Zéro poids signifie zéro capacité visuelle apprise.
- Le moteur procédural comprend uniquement les règles et catégories programmées.
- Les filtres d'image modifient les pixels, sans connaissance des objets.
- StyleGAN2 peut apprendre un domaine après entraînement, mais un GAN entraîné a besoin de poids locaux pour fonctionner.
- Les profils de paramètres dans cet article sont des configurations expérimentales, pas une garantie de qualité sur n'importe quel dataset.
- La copie NVIDIA est limitée par sa licence à la recherche/évaluation non commerciale. Voir `third_party/stylegan2-ada-pytorch/LICENSE.txt`.
