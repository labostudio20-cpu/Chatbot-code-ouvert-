# Références IA — 6 306 fichiers sources

Le dépôt original `cerveau D ai.zip` a été vérifié octet pour octet : 267 044 695 octets compressés, 12 archives imbriquées, 6 306 entrées de fichiers, dont 6 305 fichiers non vides et 1 entrée QwenDownloads vide et CRC ZIP valide. Le manifeste `data/reference_model_sources.json` donne l'inventaire et les SHA des commits.

La copie source Cerveau V3.1 contient 321 fichiers de code, documentation et scripts. Les sous-systèmes les plus importants sont le Transformer local, l'entraînement et la reprise, la mémoire SQLite, le raisonnement, la réflexion, les agents, la recherche documentaire, les outils contrôlés, l'API et les graines de langue FR/EN/Lingala. Cette archive de code ne contient pas à elle seule les grands poids de production.

## Récupérer les onze dépôts épinglés

Sur une machine avec Git et une connexion Internet :

```bash
python scripts/fetch_model_sources.py
python scripts/fetch_model_sources.py --verify-only
```

Ou récupérer un seul projet :

```bash
python scripts/fetch_model_sources.py --project llama_cpp
```

Le script :
- vérifie les URL HTTPS GitHub et chaque commit SHA ;
- épingle les dépôts exactement aux versions présentes dans l'archive d'origine ;
- n'écrase pas un dossier existant qui n'est pas un dépôt Git ;
- utilise `GIT_LFS_SKIP_SMUDGE=1` pour ne pas récupérer des poids LFS ;
- ne lance aucun script contenu dans les dépôts ;
- ne télécharge aucun checkpoint de langage.

`QwenDownloads.zip` était vide dans l'archive source ; il est conservé dans le manifeste, pas remplacé par un faux contenu.

## Rôle de chaque source

- DeepSeek-V3 : référence d'architecture MoE et de code ; pas de modèle complet dans l'archive.
- gpt-fast : accélération d'inférence PyTorch, quantification, décodage spéculatif.
- LitGPT : entraînement, fine-tuning, conversion et inférence.
- llama.cpp : runtime natif et formats GGUF.
- LLMs-from-scratch, minGPT, nanoGPT, nanochat : construction et entraînement de GPT depuis le code.
- OLMo : écosystème de recherche et entraînement ; les deux fichiers `.pt` vus dans l'archive sont des fixtures de test d'environ 6,6 Mo, pas un checkpoint OLMo de production.
- TinyLlama : scripts d'entraînement d'un modèle 1,1B ; pas de checkpoint complet dans l'archive.
- x-transformers : composants Transformer et variantes Vision Transformer.

Ces dépôts ne sont pas fusionnés comme si leurs tenseurs étaient compatibles. Une fusion de checkpoints exigerait au minimum un checkpoint local, une architecture, des noms/formes de tenseurs et un tokenizer compatibles. Le code d'entraînement, les runtimes et les architectures sont utilisés comme sources distinctes.

## Démarrage sans poids

Le système principal reste utilisable sans ces dépôts et sans poids. Après récupération, les sources servent à la lecture, à l'étude, à la compilation et à la configuration des adaptateurs. Pour exécuter un LLM, il faut ensuite un checkpoint local compatible ou un entraînement local achevé. Aucun modèle de production n'est annoncé comme chargé à partir du seul code.
