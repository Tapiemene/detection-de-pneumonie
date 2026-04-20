"""
Module de prétraitement des données pour la détection de pneumonie
"""

import os
import math
import shutil
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator


def compter_fichiers(dossier):
    """
    Compter le nombre de fichiers dans un dossier.
    
    Args:
        dossier (str): Chemin vers le dossier
        
    Returns:
        int: Nombre de fichiers dans le dossier
    """
    return len(os.listdir(dossier))


def creer_dossier(dossier, split, dossier_source):
    """
    Créer un dossier d'entraînement ou de validation avec répartition des images.
    
    Args:
        dossier (str): Chemin du dossier de destination
        split (int): Pourcentage de données à copier (0-100)
        dossier_source (str): Chemin du dossier source contenant les images
    """
    # Vérifier si le dossier existe déjà
    if not os.path.exists(dossier):
        os.makedirs(dossier)
        
        # Compter les images par classe
        nombre_d_images = {}
        for dir in os.listdir(dossier_source):
            nombre_d_images[dir] = len(os.listdir(os.path.join(dossier_source, dir)))
        
        # Pour chaque classe, créer un dossier et y copier les images
        for dir in os.listdir(dossier_source):
            os.makedirs(os.path.join(dossier, dir))
            
            # Copier les images dans le dossier en fonction du split
            for img in np.random.choice(
                os.listdir(os.path.join(dossier_source, dir)), 
                size=math.floor(split/100 * nombre_d_images[dir]), 
                replace=False
            ):
                shutil.copy(
                    os.path.join(dossier_source, dir, img), 
                    os.path.join(dossier, dir, img)
                )


def generateur_images_entrainement(dossier):
    """
    Générer un générateur d'images pour l'entraînement avec augmentation de données.
    
    Args:
        dossier (str): Chemin vers le dossier contenant les images d'entraînement
        
    Returns:
        DirectoryIterator: Générateur d'images
    """
    datagen = ImageDataGenerator(
        zoom_range=0.2,
        horizontal_flip=True,
        shear_range=0.2,
        rescale=1/255
    )
    
    generateur = datagen.flow_from_directory(
        dossier,
        target_size=(224, 224),
        batch_size=32,
        class_mode='binary'
    )
    
    return generateur


def generateur_images_test(dossier):
    """
    Générer un générateur d'images pour le test sans augmentation.
    
    Args:
        dossier (str): Chemin vers le dossier contenant les images de test
        
    Returns:
        DirectoryIterator: Générateur d'images
    """
    datagen = ImageDataGenerator(rescale=1/255)
    
    generateur = datagen.flow_from_directory(
        dossier,
        target_size=(224, 224),
        batch_size=32,
        class_mode='binary'
    )
    
    return generateur
