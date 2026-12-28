# Génération d'images agent — moteurs locaux séparés

Ce dossier est un **sous-système d'images**, pas un 14e spécialiste. Le registre `agents/` contient toujours exactement 13 spécialistes. Le spécialiste `imagegen` (déjà compté parmi les 13) appelle les moteurs de ce dossier.

## Moteurs réellement inclus

| Moteur | Entrée | Poids préentraînés | Résultat réel |
|---|---|---:|---|
| `scene` | texte | aucun | Illustrations géométriques de scènes programmées ; objets reconnus limités aux règles existantes |
| `bloom` | texte + seed | aucun | Art abstrait déterministe : bruit fractal, dégradés et particules ; adapté de Nova StubBackend |
| `fractal` | texte + seed | aucun | Fractales de Mandelbrot ou Julia calculées mathématiquement |
| `tree` | texte + seed | aucun | Arbres stochastiques, espèces et saisons, croissance limitée |
| `material` | texte + seed | aucun | Textures bois, métal, papier, plastique et marbre |
| Filtres Pillow | image + style | aucun | Transformations de pixels via `brainhub/image_generation/transforms.py` |

Les moteurs `bloom` et `fractal` sont des générateurs d'images exécutables, mais pas des modèles neuronaux entraînés. Le parseur de prompts pondérés prend en charge la syntaxe `(mot:1.3)`, `(mot)` et `[mot]`. Les poids sont enregistrés dans les métadonnées ; le moteur abstrait ne comprend pas librement les sujets.

## Utilisation

```bash
python -m pip install -e .
python -m brainhub.cli generate "Dessine une maison au coucher du soleil" --engine scene --output maison.png
python -m brainhub.cli generate "art abstrait néon" --engine bloom --seed 42 --output abstrait.png
python -m brainhub.cli generate "fractale de Mandelbrot" --engine fractal --output fractale.png
python -m brainhub.cli generate "un cerisier en fleurs" --engine tree --output cerisier.png
python -m brainhub.cli generate "texture de bois de noyer" --engine material --output noyer.png
```

`auto` choisit selon les mots-clés ; `scene` reste le choix par défaut pour un sujet concret. Les résultats générés depuis le chat sont archivés dans `~/.chatbot-code-ouvert/image_gallery/` avec une fiche JSON et un manifeste.

## Code source externe et licences

Le backend abstrait et le parseur de prompt sont adaptés de [Nova](https://github.com/atharva-awade/nova), licence MIT ; la notice est dans `LICENSE-NOVA-MIT.txt`. Le générateur d'arbres adapte le principe de croissance aléatoire du [Tree-generator](https://github.com/Nitnaf10/Tree-generator), licence MIT ; voir `LICENSE-TREE-GENERATOR-MIT.txt`. Le moteur matériaux est une implémentation locale NumPy/Pillow, compatible avec Python 3.10+. La branche Diffusers/Stable Diffusion, qui charge un modèle externe et ses poids, n'est pas intégrée à ce sous-système.

Un modèle neuronal préentraîné ne peut pas être honnêtement déclaré « prêt sans poids » : le code source d'une architecture n'est pas son réseau entraîné. StyleGAN2-ADA reste séparé comme code d'entraînement depuis zéro ; après apprentissage, il nécessite un checkpoint local et du matériel GPU/CUDA. Aucun fichier de poids n'est inclus.

## Contrats

- Aucun téléchargement réseau à l'inférence.
- Aucun fichier de modèle préentraîné requis pour ces moteurs.
- Dimensions : moteur `scene` de 128 à 768 pixels par côté (limite de son moteur existant) ; moteur `tree` de 128 à 1 024 px ; moteurs `bloom`, `fractal` et `material` de 64 à 1 024 px.
- Sortie PNG reproductible par prompt et seed.
- Ce dossier n'est pas ajouté à `agents/registry.py`.
