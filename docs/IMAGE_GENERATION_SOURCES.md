# Catalogue des moteurs et dépôts examinés

Ce catalogue distingue les vrais modèles neuronaux, leurs fichiers de poids et les générateurs algorithmiques.

## Intégrés dans le dossier generation_d_images_agent

| Source | Licence | Usage intégré | Poids préentraînés |
|---|---|---|---|
| https://github.com/atharva-awade/nova | MIT | Backend procédural abstrait et parseur de prompts pondérés | Non |
| https://github.com/Nitnaf10/Tree-generator | MIT | Croissance d'arbres stochastique, adaptée et bornée | Non |
| Moteur local material_backend.py | Code du projet | Textures bois, métal, papier, plastique et marbre par bruit et composition | Non |
| Moteur local fractal_backend.py | Code du projet | Ensembles de Mandelbrot et Julia calculés mathématiquement | Non |
| Moteur scene existant | Code du projet | Dessins géométriques à partir des scènes codées | Non |

## Dépôts examinés mais non copiés tels quels

| Dépôt | Licence déclarée | Motif de non-intégration complète |
|---|---|---|
| https://github.com/nmpowell/texture-generator | Apache-2.0 pour le code ; licences distinctes pour certaines données | Demande Python 3.12+, alors que le projet garantit Python 3.10+ ; auteur avertit que le code est expérimental et partiellement généré par IA. Les textures locales sont une implémentation NumPy/Pillow compatible plutôt qu'un import du paquet entier. |
| https://github.com/kendruska/fractotum | MIT | Dépend de Numba, SciPy et Matplotlib et attend un vecteur d'embedding ; le moteur fractal local est autonome. |
| https://github.com/nfactorial/imagegen | Aucune licence exploitable identifiée | Code non copié ni redistribué. |
| https://github.com/AlbertoCentonze/image-dataset-generator | Aucune licence exploitable identifiée | Code non copié ni redistribué. |
| https://github.com/chaudharyvivek1/forge3d | Licence non confirmée (NOASSERTION) | Mélange moteurs de géométrie, logiciels externes et fournisseurs texte-vers-3D ; non redistribué. |
| https://github.com/remohexa/repattern | GPL-3.0 | Licence copyleft non ajoutée au code principal. |

## Pourquoi les poids ne sont pas intégrés

Les réseaux de diffusion, GAN et autres modèles appris stockent leurs paramètres entraînés dans des fichiers de poids. Sans ces paramètres, le code source ne contient pas les connaissances visuelles acquises et ne peut pas produire le résultat du modèle préentraîné. Le projet conserve donc les générateurs procéduraux sans poids. StyleGAN2-ADA reste un code d'entraînement séparé : un checkpoint local est nécessaire après apprentissage.

## Garantie d'architecture

- agents/registry.py reste le registre de treize spécialistes.
- generation_d_images_agent/ est un sous-système technique séparé, pas un quatorzième agent.
- Aucun des moteurs ci-dessus ne télécharge des poids à l'inférence.
- Ne pas augmenter artificiellement la taille du dépôt avec des fichiers vides, duplications, ou poids non utilisés.