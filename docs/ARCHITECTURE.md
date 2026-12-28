# Architecture

## Flux principal

1. La CLI ou l'API reçoit un texte ou une image et un identifiant de conversation.
2. La mémoire fournit un contexte récent limité à cette conversation.
3. Le routeur sélectionne jusqu'à trois spécialistes ; le classifieur neuronal compact contribue au routage.
4. Les spécialistes partagent le même magasin SQLite et la même mémoire locale.
5. L'orchestrateur déduplique les preuves, trie les passages et compose une réponse.
6. La réponse et le message utilisateur sont conservés localement.

## Les treize spécialistes

| ID | Mission |
|---|---|
| dialogue | Intentions et formulation |
| knowledge | Recherche documentaire |
| reasoning | Décomposition et planification |
| software | Programmation et débogage |
| science | Calculs et sciences |
| memory | Continuité des conversations |
| vision | OCR et métadonnées visuelles |
| research | Comparaison |
| verification | Sources et incertitudes |
| workspace | Fichiers dans le workspace |
| systems | Systèmes et performance |
| learning | Curation du corpus |
| imagegen | Dessin procédural, transformations d'image et accès optionnel à StyleGAN2 local |

Les treize profils et gestionnaires sont matérialisés par treize fichiers dans le package racine `agents/` ; `agents/registry.py` assemble le registre chargé par le routeur. Ils sont coordonnés par l'orchestrateur et ne sont pas des modèles neuronaux indépendants. Le dossier racine `generation_d_images_agent/` contient les moteurs image et n'est pas enregistré comme un quatorzième spécialiste. Le profil `imagegen` déjà présent dans les treize appelle ce sous-système. Le classifieur d'intention reste un softmax linéaire compact ; augmenter son nombre de paramètres ne crée pas des milliards de neurones ni un modèle génératif.

## Corpus et récupération

Le corpus est stocké dans SQLite. La recherche actuelle utilise les fréquences de termes, une pondération de type BM25 simplifiée et un bonus pour les titres et étiquettes. La source du document est retournée pour assurer la traçabilité. Une recherche vectorielle locale demanderait un encodeur sémantique entraîné ; elle n'est pas simulée ici.

## Réseau d'intention

OnlineIntentNetwork est un classifieur softmax linéaire appris sur des exemples courts. Il contribue à la sélection des spécialistes. Il est mesurable par son nombre de poids et d'exemples d'entraînement. Il ne prédit pas le prochain token et n'est pas un LLM.

## Mémoire et coordination

SQLite stocke les messages par identifiant de conversation. Les spécialistes utilisent le même magasin documentaire et la même mémoire. Le routeur les sélectionne selon la tâche ; ils ne sont pas tous exécutés à chaque requête. La mémoire ne doit pas être traitée comme une preuve factuelle.

## Vision

Pillow décode les images et calcule des propriétés simples. Pytesseract peut appeler Tesseract pour l'OCR si le programme et les langues sont installés. Cela n'effectue pas une compréhension générale de scène. La vision sémantique demande un modèle entraîné.

## Génération et transformation sans poids

Le package séparé `generation_d_images_agent/` expose cinq moteurs sans poids préentraînés : `scene` (règles et formes), `bloom` (bruit fractal, dégradés et particules, adaptation du StubBackend Nova sous MIT), `fractal` (Mandelbrot/Julia mathématique), `tree` (croissance stochastique d'arbres adaptée du projet MIT Tree-generator) et `material` (textures bois, métal, papier, plastique et marbre par NumPy/Pillow). Il ajoute un parseur de prompts pondérés et une galerie locale JSON/PNG. Ces méthodes sont procédurales et ne sont pas des réseaux neuronaux entraînés ; elles ne donnent pas de compréhension sémantique générale ni de photoréalisme.

Le module de transformation Pillow accepte une image ordinaire et applique des filtres locaux (crayon, aquarelle, pixel art, cartoon, sépia, néon, monochrome, etc.). C'est un traitement de pixels, pas une génération sémantique ou une reconstruction d'objets.

Les routes `POST /generate` et `POST /transform` sont distinctes de `POST /vision`. Le chat affiche les artefacts PNG renvoyés par la génération procédurale.

## Backend StyleGAN2-ADA optionnel

Le code source est conservé dans `third_party/stylegan2-ada-pytorch/` avec la licence NVIDIA. Deux profils expérimentaux `scaling-up-xxl` et `scaling-up-xxxl` reprennent les tables de canaux de l'article Scaling-Up. L'entraînement démarre de poids aléatoires, sur un dataset fourni localement. Le lanceur ne passe pas `--resume`, désactive les métriques qui pourraient télécharger un extracteur et le chargeur de fichiers refuse toute URL réseau.

Les snapshots générés par l'entraînement sont enregistrés localement. La génération StyleGAN2 et la projection d'une photo exigent ensuite ces snapshots locaux. Ce backend nécessite PyTorch/CUDA/NVCC et un GPU NVIDIA ; il ne fait pas partie du démarrage standard, et le StyleGAN2 original n'est pas conditionné par du texte.

## Sécurité

- L'API écoute en loopback.
- Les tailles de requêtes et d'images sont limitées.
- L'import de corpus ne lance jamais les fichiers.
- L'écriture dans l'espace de travail exige une approbation.
- Aucun shell arbitraire ou évaluation de code utilisateur n'est exécuté.
- Le backend StyleGAN2 ne télécharge pas de poids ni de datasets.
