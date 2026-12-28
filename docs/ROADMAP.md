# Feuille de route

## Phase 1 — noyau déterministe (présente)
- Orchestration de treize agents, dont le générateur procédural d'images sans poids.
- Mémoire locale.
- Corpus indexé et sources.
- Calculatrice sécurisée.
- API et interface locale.
- Tests unitaires.

## Génération procédurale sans poids (première version)

- Moteur PNG en Python standard, sans modèle, poids ou service externe.
- Routage distinct pour générer une image et analyser une image.
- Affichage de l'artefact dans le chat, ainsi que CLI et API.
- Limite de résolution 128–768 pixels par côté ; scènes géométriques prédéfinies.
- Validation automatique requise dans GitHub Actions avant fusion.

## Phase 2 — corpus de meilleure qualité
- Jeux de questions-réponses validés par domaine.
- Métadonnées de provenance, date et licence.
- Déduplication sémantique et mesure de couverture.
- Évaluations de récupération sur jeu de test tenu à l'écart.

## Phase 3 — apprentissage neuronal mesurable
- Définir les tâches et jeux de données.
- Entraîner un encodeur de texte et un modèle génératif de taille adaptée.
- Publier le nombre exact de paramètres, données, matériel, métriques et limites.
- Évaluer biais, robustesse, sécurité et généralisation.
- Ne pas confondre neurones, paramètres, poids et connexions.

## Phase 4 — vision
- Ajouter un modèle vision entraîné et compatible avec le matériel cible.
- Évaluer descriptions, OCR, détection et questions visuelles.
- Garder le chemin de traitement local et documenter les dépendances.

## Phase 5 — Android et déploiement
- Emballer le noyau comme service local ou bibliothèque.
- Créer une interface Android native.
- Profiler RAM, CPU, stockage, batterie et latence sur les appareils visés.

## Critère de qualité
Aucune capacité ne doit être déclarée terminée sans test reproductible et rapport de validation.
