# Architecture

## Flux principal

1. La CLI ou l'API reçoit un texte et un identifiant de conversation.
2. La mémoire fournit un contexte récent limité à cette conversation.
3. Le routeur sélectionne jusqu'à trois spécialistes ; le classifieur neuronal compact contribue au routage.
4. Chaque spécialiste interroge le magasin SQLite.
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
| imagegen | Génération procédurale d'images sans poids |

Les spécialistes sont des modules logiciels coordonnés par le routeur et l'orchestrateur. Ils ne sont pas des modèles neuronaux indépendants. Le classifieur d'intention reste un softmax linéaire compact ; augmenter son nombre de paramètres ne crée pas des milliards de neurones ni un modèle génératif.

## Corpus et récupération

Le corpus est stocké dans SQLite. La recherche actuelle utilise les fréquences de termes, une pondération de type BM25 simplifiée et un bonus pour les titres et étiquettes. La source du document est retournée pour assurer la traçabilité. Une extension possible est une recherche vectorielle locale, mais elle nécessite un encodeur sémantique entraîné et n'est pas simulée ici.

## Réseau d'intention

OnlineIntentNetwork est un classifieur softmax linéaire appris sur des exemples courts. Il contribue à la sélection des spécialistes. Il est mesurable par son nombre de poids et exemples d'entraînement. Il ne prédit pas le prochain token et n'est pas un LLM.

## Mémoire

SQLite stocke les messages par identifiant de conversation. Le stockage est local. Une fonction d'effacement est disponible dans le module mémoire. La mémoire ne doit pas être traitée comme une preuve factuelle.

## Vision

Pillow décode l'image et calcule des propriétés simples. Pytesseract peut appeler Tesseract pour l'OCR si le programme et les langues sont installés. Cela n'effectue pas une compréhension générale de scène. La vision sémantique demande un modèle entraîné.

## Génération d'images sans poids

Le spécialiste `imagegen` est un moteur procédural autonome en Python standard. Il dessine des formes, des aplats, des dégradés et des compositions prédéfinies puis encode directement les pixels en PNG avec `struct` et `zlib`. Il ne charge ni ne télécharge de modèle ou de poids.

Les demandes de création sont détectées avant le classifieur d'intention, afin de ne pas les confondre avec l'analyse d'image. Le chemin Vision reste distinct. La génération est accessible dans le chat, via `POST /generate` et via `python -m brainhub.cli generate`. Les artefacts du chat contiennent le PNG en base64.

Cette méthode permet des illustrations stylisées déterministes, pas des photographies réalistes, une interprétation libre des descriptions ou une capacité d'apprentissage comparable à StyleGAN2. Le dépôt Scaling-Up StyleGAN2 est un rapport d'expériences et non un paquet complet de code source ; les checkpoints cités ne sont pas requis ni intégrés ici.

## Sécurité

- L'API écoute en loopback.
- Les tailles de requêtes et d'images sont limitées.
- L'import de corpus ne lance jamais les fichiers.
- L'écriture exige une approbation.
- Aucun shell arbitraire ou évaluation de code utilisateur n'est exécuté.
