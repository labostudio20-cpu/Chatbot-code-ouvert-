# Cerveau local — Transformer, entraînement et Reservoir Computing

Cette intégration réunit trois mécanismes complémentaires sans checkpoint préentraîné :

1. **Le cerveau documentaire** : récupération de passages sourcés, mémoire SQLite, calcul et spécialistes.
2. **Le Transformer Cerveau V2 compact** : architecture causale RoPE/RMSNorm/SwiGLU avec tokenizer UTF-8 réversible. Il est initialisé aléatoirement et ne répond librement qu'après un entraînement local et un chargement explicite de checkpoint.
3. **Le réservoir ESN** : réseau récurrent clairsemé à poids internes fixes, avec une couche de lecture entraînée sur les exemples d'intentions. Il aide au routage, il ne génère pas des phrases.

## Entraîner le Transformer depuis zéro

Installer PyTorch uniquement si l'on choisit d'entraîner le Transformer ou le classifieur d'images :

```bash
python -m pip install -e ".[neural-training]"
```

Préparer un dossier de corpus contenant des documents textuels `.txt`, `.md`, `.csv` ou `.jsonl`. Pour JSONL, les champs `prompt`, `question`, `content`, `response`, `completion` et `answer` sont lus s'ils existent. Les sources originales doivent rester intactes ; utilise une copie de travail si tu dois préparer des partitions.

```bash
python -m brainhub.cli cereau-train ./mon-corpus --epochs 1 --batch-size 2 --max-steps 200
python -m brainhub.cli cereau-status
```

Le profil compact par défaut utilise un Transformer decoder-only à 4 couches, 4 têtes par couche, dimension 128, SwiGLU 384 et contexte 128, avec un vocabulaire de 259 identifiants octet/symboles spéciaux. Le nombre exact de paramètres est calculé depuis l'objet PyTorch au moment de l'entraînement et inscrit dans le rapport du checkpoint. Les pertes train/validation, nombre de fenêtres et étapes sont enregistrés. La validation est bornée à 512 fenêtres par époque dans ce lanceur compact.

`--max-steps 200` borne le passage à 200 mises à jour. Pour parcourir toutes les fenêtres de chaque époque, fournir `--max-steps 0`. Cela peut prendre beaucoup plus longtemps et la mémoire/le temps dépendent de la taille du corpus et de l'appareil.

Le modèle ne télécharge aucun vocabulaire ou poids. Le tokenizer découpe les octets UTF-8 ; il peut encoder les caractères français, anglais, lingala, swahili, tshiluba, arabe, etc. **Encoder une langue ne signifie pas la maîtriser** : la qualité dépend du volume, de l'équilibre, de la justesse et de l'évaluation du corpus dans cette langue.

Après un entraînement réussi, le checkpoint est écrit par défaut dans :

`~/.chatbot-code-ouvert/cereau_core/compact-byte-transformer.pt`

La génération locale reste désactivée par défaut. Pour l'activer explicitement dans le processus qui lance l'application, définir :

Linux/macOS :
```bash
BRAINHUB_ENABLE_CEREAU_GENERATION=1 python -m brainhub.cli serve
```

PowerShell :
```powershell
$env:BRAINHUB_ENABLE_CEREAU_GENERATION="1"
python -m brainhub.cli serve
```

Si ce chemin existe déjà, le formateur refuse de l'écraser ; utilise `--output ./nouveau-checkpoint.pt` pour conserver l'ancien modèle. Pour charger un checkpoint personnalisé, définir `BRAINHUB_CEREAU_CHECKPOINT` vers le chemin exact. Sans checkpoint entraîné, `cereau-status` rapporte `loaded=false` et le cerveau utilise son corpus et ses outils. La génération issue d'un petit corpus peut être répétitive, incorrecte ou mal structurée ; elle doit être évaluée indépendamment avant d'être considérée fiable.

## Reservoir Computing / ESN

Le routeur emploie un réservoir de **512 unités récurrentes réelles** avec une connectivité clairsemée de 8 sorties par unité, soit **4 096 synapses récurrentes**. Les poids d'entrée et récurrents sont initialisés une seule fois ; seule la couche de lecture est apprise sur les exemples de routage. Cela constitue un classifieur d'intentions, pas un LLM.

```bash
python -m brainhub.cli reservoir-status
python -m brainhub.cli reservoir-status --estimate-neurons 1000000
python -m brainhub.cli reservoir-status --estimate-neurons 1000000000
```

La commande d'estimation n'alloue pas le réseau demandé. La construction réelle est limitée à 100 000 unités pour éviter un épuisement de mémoire. Avec 1 milliard d'unités, fanout 8, entrée 96 dimensions et 13 sorties, les seules matrices et buffers estimés dépassent **469 Gio** ; ce n'est pas exécutable sur un téléphone courant. Un milliard de neurones configurés dans un fichier ne devient pas un milliard d'unités réellement calculées.

## Architecture et limite

Le Cerveau Transformer et le réservoir ont des rôles distincts. Le Transformer apprend à prédire le prochain octet/token et peut générer du texte après entraînement. Le réservoir résume des séquences pour le classement d'intentions. Les 13 agents restent des modules applicatifs ; les réseaux neuronaux ne sont pas des agents supplémentaires.

Ce projet n'est pas certifié au niveau humain ou ChatGPT. La qualité ne se déduit ni du nombre d'agents, ni du nombre de synapses, ni du volume d'une archive : elle se mesure par des jeux d'essai indépendants, des taux d'erreur, la diversité des tâches et la robustesse multilingue.
