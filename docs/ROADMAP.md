# Feuille de route

## Phase 1 — noyau déterministe livré
- Orchestration de treize spécialistes.
- Mémoire locale et corpus indexé.
- Calculatrice sécurisée.
- API et interface locales.
- Génération PNG procédurale sans poids.
- Transformation d'images ordinaires par filtres Pillow sans poids.

## Phase 2 — corpus de meilleure qualité
- Jeux de questions-réponses validés par domaine.
- Métadonnées de provenance, date et licence.
- Déduplication et mesure de couverture.
- Évaluations de récupération sur jeu de test tenu à l'écart.

## Phase 3 — entraînement StyleGAN2 local facultatif
- Code source StyleGAN2-ADA conservé dans `third_party/`.
- Profils Scaling-Up XXL et XXXL ajoutés.
- Entraînement depuis zéro sans `--resume` ou poids externes.
- Évaluer d'abord avec un dataset et un GPU adaptés ; aucun modèle entraîné n'est fourni.
- Confirmer les paramètres réels, FID et échantillons après entraînement reproductible.

## Phase 4 — compréhension de scènes
- Améliorer progressivement le parseur de consignes et les compositions procédurales.
- Évaluer la transformation image-vers-image et sa qualité.
- Une compréhension sémantique générale demanderait un modèle entraîné, incompatible avec la contrainte « aucun poids ».

## Phase 5 — Android et déploiement
- Emballer le noyau comme service local ou bibliothèque.
- Créer une interface Android native.
- Profiler RAM, CPU, stockage, batterie et latence sur les appareils visés.

## Critère de qualité
Aucune capacité n'est déclarée terminée sans test reproductible et rapport de validation.
