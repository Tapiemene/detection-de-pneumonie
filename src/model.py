"""
Module de définition du modèle CNN pour la détection de pneumonie
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPool2D, Dropout, Flatten, Dense,
    BatchNormalization, GlobalAveragePooling2D
)


def creer_modele_cnn():
    """
    Créer et retourner l'architecture du modèle CNN.
    
    Returns:
        Sequential: Modèle Keras compilé
    """
    modele = Sequential()
    
    # Première couche de convolution
    modele.add(Conv2D(16, (3, 3), activation='relu', input_shape=(224, 224, 3)))
    modele.add(Conv2D(32, (3, 3), activation='relu'))
    modele.add(MaxPool2D((2, 2)))
    
    # Deuxième couche de convolution
    modele.add(Conv2D(32, (3, 3), activation='relu'))
    modele.add(MaxPool2D((2, 2)))
    
    # Troisième couche de convolution
    modele.add(Conv2D(64, (3, 3), activation='relu'))
    modele.add(MaxPool2D((2, 2)))
    
    # Quatrième couche de convolution
    modele.add(Conv2D(64, (3, 3), activation='relu'))
    modele.add(MaxPool2D((2, 2)))
    
    # Dropout pour éviter le surapprentissage
    modele.add(Dropout(0.2))
    
    # Aplatissement et couches denses
    modele.add(Flatten())
    modele.add(Dense(64, activation='relu'))
    modele.add(Dropout(0.2))
    modele.add(Dense(1, activation='sigmoid'))
    
    return modele


def compiler_modele(modele):
    """
    Compiler le modèle avec l'optimiseur et la fonction de perte.
    
    Args:
        modele (Sequential): Modèle Keras à compiler
        
    Returns:
        Sequential: Modèle compilé
    """
    modele.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return modele
