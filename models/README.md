# Dossier des Modèles

## Description

Ce dossier contient les modèles entraînés et les visualisations générées pendant l'entraînement.

## Fichiers Générés

Après l'exécution de `main.py`, vous trouverez :

- **meilleur_modele.h5** : Le meilleur modèle sauvegardé pendant l'entraînement (basé sur la précision de validation)
- **courbes_entrainement.png** : Graphiques montrant l'évolution de la précision et de la perte au cours des époques

## Utilisation du Modèle Sauvegardé

Pour charger et utiliser le modèle entraîné :

```python
from tensorflow.keras.models import load_model
from src.evaluate import afficher_prediction

# Charger le modèle
modele = load_model('models/meilleur_modele.h5')

# Faire une prédiction
afficher_prediction(modele, 'chemin/vers/image.jpeg')
```

## Note

Les fichiers de modèles (.h5, .keras) ne sont pas versionnés dans Git pour éviter d'alourdir le dépôt.
