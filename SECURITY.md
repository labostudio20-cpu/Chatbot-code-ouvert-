# Sécurité

- Le serveur HTTP écoute sur loopback (127.0.0.1) par défaut.
- Les requêtes HTTP sont limitées en taille.
- Les chemins de fichiers sont résolus et vérifiés à l'intérieur du répertoire de travail.
- L'écriture de fichiers exige une approbation explicite.
- Aucun shell, eval, téléchargement distant ou appel à un fournisseur IA n'est exécuté par le noyau.
- Les images sont limitées en taille avant décodage.
- Les documents importés ne sont jamais exécutés.
- Ne placez pas de secrets, mots de passe ou clés API dans le corpus.
- Les bases SQLite et conversations sont stockées localement dans .brainhub/.
