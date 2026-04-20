"""
Module d'évaluation et de visualisation des résultats
"""

import numpy as np
import matplotlib.pyplot as plt
from keras.preprocessing.image import load_img, img_to_array


def afficher_courbes_entrainement(historique):
    """
    Afficher les courbes de précision et de perte au cours de l'entraînement.
    
    Args:
        historique: Historique retourné par model.fit()
    """
    histoire = historique.history
    
    # Créer une figure avec 2 sous-graphiques
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Graphique de précision
    axes[0].plot(histoire['accuracy'], label='Précision entraînement')
    axes[0].plot(histoire['val_accuracy'], label='Précision validation')
    axes[0].set_xlabel('Époques')
    axes[0].set_ylabel('Précision')
    axes[0].set_title('Précision au cours des époques')
    axes[0].legend()
    axes[0].grid(True)
    
    # Graphique de perte
    axes[1].plot(histoire['loss'], label='Perte entraînement')
    axes[1].plot(histoire['val_loss'], label='Perte validation')
    axes[1].set_xlabel('Époques')
    axes[1].set_ylabel('Perte')
    axes[1].set_title('Perte au cours des époques')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig('models/courbes_entrainement.png', dpi=300, bbox_inches='tight')
    plt.show()


def predire_image(modele, chemin_image):
    """
    Prédire la classe d'une image donnée.
    
    Args:
        modele: Modèle entraîné
        chemin_image (str): Chemin vers l'image à prédire
        
    Returns:
        tuple: (prediction, image_array)
    """
    # Charger et prétraiter l'image
    image = load_img(chemin_image, target_size=(224, 224))
    image_array = img_to_array(image) / 255.0
    image_array = np.expand_dims(image_array, axis=0)
    
    # Faire la prédiction
    prediction = modele.predict(image_array)
    
    return prediction, image_array


def afficher_prediction(modele, chemin_image):
    """
    Afficher une image avec sa prédiction.
    
    Args:
        modele: Modèle entraîné
        chemin_image (str): Chemin vers l'image à prédire
    """
    prediction, image_array = predire_image(modele, chemin_image)
    
    # Afficher l'image
    plt.imshow(image_array[0])
    plt.axis('off')
    plt.show()
    
    # Afficher la prédiction
    if prediction[0][0] > 0.5:
        print("Le modèle prédit que l'image est une PNEUMONIE")
        print(f"Confiance : {prediction[0][0]*100:.2f}%")
    else:
        print("Le modèle prédit que l'image n'est pas une PNEUMONIE")
        print(f"Confiance : {(1-prediction[0][0])*100:.2f}%")
