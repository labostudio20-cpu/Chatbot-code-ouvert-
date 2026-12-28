# Sources de modèles de référence

Ce dossier est réservé aux onze dépôts de code listés dans `data/reference_model_sources.json`. Les répertoires individuels sont créés par le script après vérification de l'origine et du commit.

Depuis la racine :
```bash
python scripts/fetch_model_sources.py
python scripts/fetch_model_sources.py --verify-only
```

Les poids LFS ne sont pas récupérés, aucun script tiers n'est exécuté et les checkpoints de langage ne sont pas requis. Le manifeste et les rôles sont documentés dans `docs/REFERENCE_ECOSYSTEM.md`.
