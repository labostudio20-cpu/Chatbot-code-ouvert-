# Génération d'images sans poids

Le spécialiste `imagegen` est un moteur procédural déterministe écrit en Python standard. Il ne télécharge aucun fichier, ne charge aucun modèle neuronal et ne requiert aucun poids préentraîné.

## Fonctionnement

1. Le routeur identifie une consigne comme « Dessine une voiture ».
2. Le moteur choisit une scène intégrée (voiture, maison, robot, chat, fleur, ville, paysage ou abstrait).
3. Un rasteriseur dessine des dégradés, rectangles, cercles, ellipses, lignes et polygones.
4. Un encodeur fondé sur `struct` et `zlib` produit un PNG.
5. Le chat renvoie l'illustration dans le champ `artifacts`.

La graine est dérivée du texte pour rendre le résultat reproductible. Les dimensions sont limitées à 128–768 pixels par côté.

## Utilisation

Dans le chat : « Dessine une voiture au coucher du soleil ».

En ligne de commande :

```bash
python -m brainhub.cli generate "Dessine un robot" --output=robot.png --width=512 --height=512
```

API : `POST /generate`, avec `{"prompt":"Dessine une maison dans une forêt","width":512,"height":512}`. La réponse contient `data_base64` et les métadonnées.

## Limites

Ce n'est pas un GAN, un modèle de diffusion ou un système entraîné. Il produit des illustrations stylisées par règles et compositions géométriques. Il ne sait pas apprendre de nouveaux objets, reproduire librement des styles ou générer des photographies réalistes. L'agent Vision reste séparé.
