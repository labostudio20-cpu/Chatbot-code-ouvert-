# Référence Scaling-Up StyleGAN2

Dépôt de l'auteur : https://github.com/l4rz/scaling-up-stylegan2

## Ce qui se trouve réellement dans le dépôt original

Le dépôt `l4rz/scaling-up-stylegan2` contient un rapport technique `README.md`, le journal `trainlog-xxl.txt` et des images de résultats. Il ne contient pas l'implémentation complète des réseaux, des scripts d'entraînement ni un paquet autonome de checkpoints. L'auteur renvoie à l'implémentation officielle NVidia StyleGAN2-ADA, et décrit les changements de capacité qu'il a appliqués.

Le code qui sert de base à cette intégration est donc importé séparément depuis https://github.com/NVlabs/stylegan2-ada-pytorch, dans `third_party/stylegan2-ada-pytorch/`, en conservant sa licence NVIDIA.

## Profils repris

- `scaling-up-xxl` : environ 150 millions de paramètres rapportés par l'auteur, canaux 768 aux résolutions inférieures, puis 384/192/96 aux résolutions 256/512/1024, dimension latente de 512.
- `scaling-up-xxxl` : environ 250 millions de paramètres rapportés par l'auteur, canaux 1024 aux résolutions 4 à 64, puis 768/384/192/96 aux résolutions 128/256/512/1024, dimension latente de 1024.

Ces chiffres sont ceux rapportés dans l'article. Le dépôt local doit encore être entraîné et évalué sur un dataset précis ; ces nombres ne garantissent pas la qualité du modèle qui sera entraîné ici.

## Pourquoi aucun poids externe n'est téléchargé

Le lanceur de Chatbot Code Ouvert part d'une initialisation aléatoire : il ne fournit pas d'argument `--resume`. Le chargeur source refuse également les URL réseau. L'entraînement génère ses propres snapshots localement, qui deviennent ensuite les seuls checkpoints acceptés par les commandes de génération et de projection.

Il reste impossible d'obtenir les capacités apprises d'un GAN photoréaliste sans entraînement ou sans poids déjà entraînés. La génération sans poids disponible dès le premier démarrage est donc la génération procédurale, et non StyleGAN2.

## Différences entre les deux fonctions image

1. **Texte vers image sans poids** : moteur procédural qui reconnaît un ensemble de scènes, de formes et de règles explicites. Il crée des illustrations géométriques, pas des photographies réalistes.
2. **Image vers image sans poids** : transformations locales Pillow (crayon, aquarelle, pixel art, cartoon, sépia, néon, noir et blanc, etc.). Ces filtres transforment les pixels de l'image fournie ; ils ne comprennent pas sémantiquement son contenu.
3. **Génération StyleGAN2 locale** : réseau entraîné sur un dataset propre à l'utilisateur. Il peut générer des images du domaine appris et projeter des images du même domaine, mais le StyleGAN2 original n'est pas un modèle texte-image généraliste.
