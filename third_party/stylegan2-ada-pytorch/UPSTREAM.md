# StyleGAN2-ADA vendored source

Source officielle : https://github.com/NVlabs/stylegan2-ada-pytorch

Commit source importé : `d72cc7d041b42ec8e806021a205ed9349f87c6a4` (22 septembre 2023).

Cette copie contient le code d'entraînement, les réseaux Generator/Discriminator, les outils de dataset, de génération et de projection, les métriques, les extensions CUDA/C++ et la licence d'origine. Aucun fichier de poids, checkpoint ou modèle préentraîné n'est inclus.

## Modifications locales

- Deux profils expérimentaux `scaling-up-xxl` et `scaling-up-xxxl` ont été ajoutés à `train.py`.
- `training/networks.py` accepte des tables explicites de canaux par résolution.
- Le chargeur `dnnlib.util.open_url` refuse les URL réseau : seuls les chemins locaux et `file://` sont autorisés.
- Le paramètre `--resume` accepte uniquement un checkpoint local existant.
- Le lanceur Chatbot utilise `--metrics=none` et ne passe jamais `--resume`.

## Entraînement depuis zéro

```bash
python -m brainhub.cli stylegan2-train --data ./dataset-images --outdir ./training-runs --config scaling-up-xxl --gpus 1
```

La commande attend un dossier d'images ou un dataset ZIP compatible avec le format du dépôt. Elle initialise le réseau aléatoirement et écrit les checkpoints issus de ton entraînement dans le dossier de sortie.

Après un entraînement, génération avec un checkpoint présent localement :

```bash
python -m brainhub.cli stylegan2-generate --network ./training-runs/nom-run/network-snapshot-000000.pkl --outdir ./stylegan2-output --seeds 0-3
```

Projection d'une image dans l'espace latent d'un modèle déjà entraîné localement :

```bash
python -m brainhub.cli stylegan2-project --network ./training-runs/nom-run/network-snapshot-000000.pkl --target ./photo.jpg --outdir ./projection
```

## Configuration requise et limites

Le dépôt source annonce un environnement Python/PyTorch/CUDA et des GPU NVIDIA haut de gamme ; il recommande au moins 12 Go de VRAM pour ses essais. Les extensions personnalisées compilent du CUDA/C++. Ce backend n'est donc pas un moteur Android/CPU prêt à l'emploi.

La licence NVIDIA fournie dans `LICENSE.txt` limite le logiciel et ses dérivés à un usage non commercial de recherche ou d'évaluation. Conserver cette licence est obligatoire. Ne pas employer ce code dans une offre commerciale sans autorisation/licence adaptée.

Cette source StyleGAN2 n'est pas conditionnée par du texte : sans encodeur texte entraîné, elle génère des échantillons du domaine d'entraînement à partir de graines aléatoires. Les consignes textuelles du chatbot restent servies par le moteur procédural sans poids.
