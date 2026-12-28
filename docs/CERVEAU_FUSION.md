# État de fusion — Cerveau IA et Chatbot Code Ouvert

Ce document distingue les sources inspectées, les composants portés et les éléments qui restent à récupérer.

## Archives sources historiques

| Source | Taille compressée | Entrées | Décompressé | État dans cette livraison |
|---|---:|---:|---:|---|
| `cerveau D ai.zip` | 267 044 695 octets | 12 ZIP imbriqués ; 6 306 entrées fichier au total | 270 267 146 octets | Archive contrôlée dans l'espace de travail ; manifeste de 11 dépôts Git source et commits exacts ajouté dans le dépôt principal. |
| `Fichier Zip(1).zip` | 139 778 656 octets | 16 225 | 401 057 111 octets | Référencé par les rapports et manifestes historiques ; le binaire ZIP original n'est pas actuellement disponible dans les fichiers accessibles pour cette fusion. Aucune donnée n'est inventée. |
| `CERVEAU_IA_PYTHON_V3_1_CODE.zip` | 578 209 octets | 321 fichiers | — | Code source inspecté ; l'architecture Transformer V2, le tokenizer octet et les principes du pipeline d'entraînement sont portés dans `brainhub/cereau_core/`. |

Les deux grandes archives représentent historiquement environ 671,3 Mo décompressés ensemble. Cela explique la cible de taille demandée. **Le dépôt GitHub n'a pas encore cette taille** : on ne doit pas créer des fichiers factices pour l'atteindre.

## Ce qui est intégré dans le dépôt Chatbot Code Ouvert

- Le registre `agents/` reste à exactement 13 spécialistes.
- `generation_d_images_agent/` reste séparé et n'est pas un quatorzième agent.
- Vision Pillow/NumPy : couleurs, contours, segmentation en régions connexes, rectangles normalisés, centres et aperçus PNG indépendants.
- OCR Tesseract facultatif avec rectangles de mots.
- CNN régional facultatif entraînable depuis une initialisation aléatoire à partir de crops locaux étiquetés.
- Pont lexical exact FR/EN/Lingala reprenant les graines vérifiées du Cerveau source.
- Cerveau Transformer V2 compact, tokenizer UTF-8 réversible et entraîneur depuis zéro ; PyTorch reste une dépendance optionnelle.
- Reservoir ESN clairsemé de 512 unités et 4 096 connexions récurrentes, utilisé comme signal additionnel de routage.
- Inventaire JSON des onze dépôts code valides, avec commits épinglés, plus un récupérateur qui évite Git LFS et ne lance pas de scripts tiers.

## Ce qui n'est pas prétendu terminé

- L'archive `Fichier Zip(1).zip` et ses 100 fichiers Java de conversations n'ont pas été réimportés car le binaire n'est pas actuellement accessible.
- Les onze dépôts sont répertoriés et récupérables par script ; leurs 6 305 fichiers non vides n'ont pas encore tous été copiés dans le dépôt principal.
- Aucun checkpoint de production DeepSeek, Qwen, TinyLlama ou OLMo n'est présent dans l'archive source inspectée.
- Le Transformer Cerveau du dépôt principal n'a pas encore été entraîné ici ; aucun checkpoint local n'est inclus.
- Le CNN Vision n'a pas encore été entraîné ; les catégories restent inconnues tant qu'un dataset local étiqueté n'est pas fourni et évalué.
- L'OCR dépend de Tesseract installé sur le système et de ses paquets de langues.
- Le pont FR/EN/Lingala commence avec huit formes lexicales et trois concepts ; ce n'est pas une traduction générale de phrases.
- L'ESN est un classifieur de routage, pas un LLM conversationnel.

## Pourquoi on ne fusionne pas les poids par simple copie

Les architectures DeepSeek, OLMo, LLaMA, TinyLlama et les modèles Transformer Cerveau n'ont pas automatiquement les mêmes formes de tenseurs, tokenizers, couches et paramètres. Une fusion de poids est valable seulement quand ces éléments sont compatibles et que des checkpoints réels existent. Ici, les dépôts de référence sont exploités comme code et documentation, tandis que le Transformer local apprend ses propres poids depuis le corpus.

## Prochaine source manquante

Pour restaurer complètement les données historiques, il faudra remettre à disposition le binaire original `Fichier Zip(1).zip`. Son SHA-256 historique attendu est :

`2e93c5793e361380aa190ad1e854106b3f0cb1769cb3ecc162f458a817d6e0b4`

Il sera importé comme archive immuable, puis indexé en vues dérivées sans écraser ni supprimer les originaux.
