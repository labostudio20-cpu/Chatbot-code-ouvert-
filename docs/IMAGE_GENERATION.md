# Génération d'images : guide d'exécution

Le spécialiste imagegen parmi les treize spécialistes route les demandes vers le sous-système generation_d_images_agent/. Ce sous-système n'est pas une entrée du registre et ne crée pas un quatorzième agent.

## Moteurs actifs

- scene : scènes géométriques à partir des règles programmées.
- bloom : art abstrait procédural multi-échelle.
- fractal : fractales de Mandelbrot et Julia.
- tree : arbres par croissance stochastique, espèces et saisons.
- material : textures bois, métal, papier, plastique et marbre.

Tous ces moteurs sont exécutables sans checkpoint préentraîné. Ils ne sont pas des modèles de diffusion neuronale et ne donnent pas une compréhension libre du langage ni un rendu photoréaliste de tout sujet.

## Commandes

```bash
python -m brainhub.cli generate "Dessine une voiture au coucher du soleil" --engine scene --output voiture.png
python -m brainhub.cli generate "art abstrait néon" --engine bloom --seed 42 --output bloom.png
python -m brainhub.cli generate "fractale de Mandelbrot" --engine fractal --output fractale.png
python -m brainhub.cli generate "un bouleau en hiver" --engine tree --seed 42 --output arbre.png
python -m brainhub.cli generate "texture de métal brossé" --engine material --seed 42 --output metal.png
```

Le moteur auto reconnaît les familles de mots-clés pour sélectionner un moteur. Les commandes valident les dimensions propres à chaque moteur avant l'exécution.

## Intégration

- La CLI, l'API POST /generate et le chat utilisent le même point d'entrée.
- L'interface permet de choisir Auto, Scènes, Art abstrait, Fractales, Arbres ou Matériaux.
- Les rendus PNG sont enregistrés avec un JSON de métadonnées et un manifeste dans le dossier local image_gallery.
- Les transformations image-vers-image classiques restent dans brainhub/image_generation/transforms.py.
- Les 13 spécialistes restent dans agents/ ; imagegen appelle le dossier séparé.

## Sources et licences

Consulter docs/IMAGE_GENERATION_SOURCES.md pour le tableau des projets GitHub examinés, leurs licences et les raisons de chaque inclusion ou exclusion. Les moteurs adaptés de Nova et Tree-generator sont accompagnés de leurs notices MIT dans le dossier de génération.

## Limites

Le moteur tree dessine une illustration de croissance et non une photographie botanique. Le moteur material crée des textures, pas des objets de scène. Le moteur scene demeure limité aux catégories codées. Les moteurs bloom et fractal produisent de l'art abstrait/mathématique. Pour un modèle de diffusion préentraîné, il faut ses fichiers de poids ; le code seul ne contient pas le réseau appris.

StyleGAN2-ADA reste une voie séparée pour un entraînement local depuis zéro. L'inférence exige ensuite un checkpoint généré localement, et le code NVIDIA est soumis à une licence de recherche/évaluation non commerciale.