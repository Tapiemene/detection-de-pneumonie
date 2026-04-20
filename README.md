# Détection de Pneumonie par CNN (Réseau de Neurones Convolutionnel)

## 📋 Description

Ce projet implémente un modèle de deep learning basé sur des réseaux de neurones convolutionnels (CNN) pour la détection automatique de pneumonie à partir d'images de radiographies thoraciques.

## 🎓 Projet Académique

**⚠️ IMPORTANT : Les données utilisées dans ce projet ne sont pas accessibles publiquement.**

Ce projet a été développé dans un cadre académique. Le dataset d'images de radiographies thoraciques n'est pas inclus dans ce dépôt et ne peut pas être redistribué pour des raisons de confidentialité et de droits d'auteur.

## 📁 Structure du Projet

```
cancer-detection-cnn/
│
├── 📁 data/                    # Dossier pour les données (non inclus)
│   └── Dataset/
│       ├── Training/           # Images d'entraînement originales
│       ├── Training_split/     # Images d'entraînement (80%)
│       ├── Test_split/         # Images de test (20%)
│       └── Testing/            # Images de test final
│
├── 📁 notebooks/               # Notebooks Jupyter pour l'exploration
│   └── version_01.ipynb        # Notebook original
│
├── 📁 models/                  # Modèles sauvegardés
│   ├── meilleur_modele.h5      # Meilleur modèle entraîné
│   └── courbes_entrainement.png # Visualisations
│
├── 📁 src/                     # Code source
│   ├── __init__.py             # Initialisation du package
│   ├── preprocessing.py        # Prétraitement des données
│   ├── model.py                # Architecture du modèle CNN
│   ├── train.py                # Logique d'entraînement
│   └── evaluate.py             # Évaluation et visualisation
│
├── main.py                     # Script principal
├── requirements.txt            # Dépendances Python
└── README.md                   # Ce fichier
```

## 🧠 Architecture du Modèle

Le modèle CNN est composé de :

- **4 blocs de convolution** :
  - Conv2D (16 filtres) → Conv2D (32 filtres) → MaxPooling
  - Conv2D (32 filtres) → MaxPooling
  - Conv2D (64 filtres) → MaxPooling
  - Conv2D (64 filtres) → MaxPooling

- **Couches de régularisation** :
  - Dropout (0.2) après les convolutions
  - Dropout (0.2) après la première couche dense

- **Couches denses** :
  - Flatten
  - Dense (64 neurones, activation ReLU)
  - Dense (1 neurone, activation Sigmoid)

**Total de paramètres** : 659,713

## 🚀 Installation

### Prérequis

- Python 3.8 ou supérieur
- pip (gestionnaire de paquets Python)

### Installation des dépendances

```bash
pip install -r requirements.txt
```

## 💻 Utilisation

### Lancer l'entraînement complet

```bash
python main.py
```

**Note** : Cette commande nécessite que les données soient présentes dans le dossier `data/`. Sans les données, le script affichera un message d'avertissement.

### Utilisation des modules individuels

```python
from src.preprocessing import generateur_images_entrainement
from src.model import creer_modele_cnn, compiler_modele
from src.train import entrainer_modele, configurer_callbacks
from src.evaluate import afficher_courbes_entrainement

# Créer et compiler le modèle
modele = creer_modele_cnn()
modele = compiler_modele(modele)

# Préparer les données
gen_train = generateur_images_entrainement("chemin/vers/donnees")

# Entraîner
callbacks = configurer_callbacks()
historique = entrainer_modele(modele, gen_train, gen_test, callbacks=callbacks)

# Visualiser
afficher_courbes_entrainement(historique)
```

## 📊 Répartition des Données

Le dataset est divisé comme suit :
- **80%** pour l'entraînement avec augmentation de données
- **20%** pour la validation

### Augmentation de données (entraînement uniquement)

- Zoom aléatoire : ±20%
- Rotation horizontale
- Cisaillement : ±20%
- Normalisation : division par 255

## 🎯 Résultats

Le modèle atteint les performances suivantes (sur le dataset d'origine) :

- **Précision d'entraînement** : ~92%
- **Précision de validation** : ~95%

Les courbes d'apprentissage sont automatiquement sauvegardées dans `models/courbes_entrainement.png`.

## 📦 Dépendances Principales

- TensorFlow/Keras : Deep learning framework
- NumPy : Calculs numériques
- Matplotlib : Visualisation
- Pillow : Traitement d'images

Voir `requirements.txt` pour la liste complète.

## 🔧 Configuration

### Callbacks d'entraînement

- **EarlyStopping** : Arrêt anticipé si pas d'amélioration pendant 3 époques
- **ModelCheckpoint** : Sauvegarde automatique du meilleur modèle

### Hyperparamètres

- Taille d'image : 224x224x3
- Batch size : 32
- Époques maximales : 30
- Optimiseur : Adam
- Fonction de perte : Binary Crossentropy

## 📝 Notes

- Le modèle utilise une classification binaire (NORMAL vs PNEUMONIA)
- Les images sont redimensionnées à 224x224 pixels
- Le format de sauvegarde du modèle est HDF5 (.h5)

## 👨‍💻 Auteur

Projet académique développé dans le cadre d'un cours de deep learning.

## 📄 Licence

Ce projet est destiné à un usage académique uniquement.

## ⚠️ Avertissement

Ce modèle est développé à des fins éducatives et ne doit **PAS** être utilisé pour des diagnostics médicaux réels. Toute décision médicale doit être prise par des professionnels de santé qualifiés.
