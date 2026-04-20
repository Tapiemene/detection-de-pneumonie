"""
Script principal pour entraîner et évaluer le modèle de détection de pneumonie
"""

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import os
import sys

# Ajouter le répertoire src au path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.preprocessing import (
    compter_fichiers,
    creer_dossier,
    generateur_images_entrainement,
    generateur_images_test
)
from src.model import creer_modele_cnn, compiler_modele
from src.train import configurer_callbacks, entrainer_modele
from src.evaluate import afficher_courbes_entrainement, afficher_prediction


def main():
    """
    Fonction principale pour exécuter le pipeline complet.
    """
    print("="*50)
    print("DÉTECTION DE PNEUMONIE PAR CNN")
    print("="*50)
    
    # Configuration des chemins
    DOSSIER_DONNEES = "data/Dataset/Training/"
    DOSSIER_ENTRAINEMENT = "data/Dataset/Training_split"
    DOSSIER_TEST = "data/Dataset/Test_split"
    CHEMIN_MODELE = "models/meilleur_modele.h5"
    
    # Vérifier si les données existent
    if not os.path.exists(DOSSIER_DONNEES):
        print("\n⚠️  ATTENTION : Les données ne sont pas disponibles.")
        print("Ce projet est un projet académique et les données ne sont pas incluses.")
        print("Veuillez vous référer au README.md pour plus d'informations.")
        return
    
    # Étape 1 : Préparation des données
    print("\n[1/5] Préparation des données...")
    print("-" * 50)
    
    # Compter les images par classe
    nombre_d_images = {}
    for dir in os.listdir(DOSSIER_DONNEES):
        nombre_d_images[dir] = compter_fichiers(os.path.join(DOSSIER_DONNEES, dir))
    
    print(f"Nombre d'images par classe : {nombre_d_images}")
    
    # Créer les dossiers d'entraînement et de test
    print("\nCréation du dossier d'entraînement (80%)...")
    creer_dossier(DOSSIER_ENTRAINEMENT, 80, DOSSIER_DONNEES)
    
    print("Création du dossier de test (20%)...")
    creer_dossier(DOSSIER_TEST, 20, DOSSIER_DONNEES)
    
    print(f"\nImages d'entraînement - NORMAL : {compter_fichiers(os.path.join(DOSSIER_ENTRAINEMENT, 'NORMAL'))}")
    print(f"Images d'entraînement - PNEUMONIA : {compter_fichiers(os.path.join(DOSSIER_ENTRAINEMENT, 'PNEUMONIA'))}")
    print(f"Images de test - NORMAL : {compter_fichiers(os.path.join(DOSSIER_TEST, 'NORMAL'))}")
    print(f"Images de test - PNEUMONIA : {compter_fichiers(os.path.join(DOSSIER_TEST, 'PNEUMONIA'))}")
    
    # Étape 2 : Construction du modèle
    print("\n[2/5] Construction du modèle CNN...")
    print("-" * 50)
    
    modele = creer_modele_cnn()
    modele = compiler_modele(modele)
    
    print("Architecture du modèle :")
    modele.summary()
    
    # Étape 3 : Préparation des générateurs
    print("\n[3/5] Préparation des générateurs de données...")
    print("-" * 50)
    
    generateur_entrainement = generateur_images_entrainement(DOSSIER_ENTRAINEMENT)
    generateur_test = generateur_images_test(DOSSIER_TEST)
    
    print(f"Générateur d'entraînement : {generateur_entrainement.samples} images")
    print(f"Générateur de test : {generateur_test.samples} images")
    
    # Étape 4 : Entraînement du modèle
    print("\n[4/5] Entraînement du modèle...")
    print("-" * 50)
    
    # Créer le dossier models s'il n'existe pas
    os.makedirs('models', exist_ok=True)
    
    callbacks = configurer_callbacks(CHEMIN_MODELE)
    
    historique = entrainer_modele(
        modele,
        generateur_entrainement,
        generateur_test,
        epochs=30,
        callbacks=callbacks
    )
    
    # Étape 5 : Visualisation des résultats
    print("\n[5/5] Visualisation des résultats...")
    print("-" * 50)
    
    afficher_courbes_entrainement(historique)
    
    print("\n" + "="*50)
    print("ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS!")
    print("="*50)
    print(f"\nLe meilleur modèle a été sauvegardé dans : {CHEMIN_MODELE}")
    print("Les courbes d'entraînement ont été sauvegardées dans : models/courbes_entrainement.png")
    
    # Test sur une image (si disponible)
    chemin_image_test = "data/Dataset/Testing/PNEUMONIA/person25_virus_59.jpeg"
    if os.path.exists(chemin_image_test):
        print("\nTest de prédiction sur une image...")
        afficher_prediction(modele, chemin_image_test)


if __name__ == "__main__":
    main()
