"""
Module d'entraînement du modèle CNN
"""

from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint


def configurer_callbacks(chemin_sauvegarde='models/meilleur_modele.h5'):
    """
    Configurer les callbacks pour l'entraînement.
    
    Args:
        chemin_sauvegarde (str): Chemin pour sauvegarder le meilleur modèle
        
    Returns:
        list: Liste des callbacks
    """
    arret_anticipe = EarlyStopping(
        monitor='val_accuracy',
        min_delta=0.01,
        patience=3,
        verbose=1,
        mode='auto'
    )
    
    sauvegarde_modele = ModelCheckpoint(
        chemin_sauvegarde,
        monitor='val_accuracy',
        mode='auto',
        verbose=1,
        save_best_only=True
    )
    
    return [arret_anticipe, sauvegarde_modele]


def entrainer_modele(modele, generateur_entrainement, generateur_test, epochs=30, callbacks=None):
    """
    Entraîner le modèle CNN.
    
    Args:
        modele (Sequential): Modèle à entraîner
        generateur_entrainement: Générateur d'images d'entraînement
        generateur_test: Générateur d'images de test
        epochs (int): Nombre d'époques d'entraînement
        callbacks (list): Liste des callbacks
        
    Returns:
        History: Historique de l'entraînement
    """
    # Calculer les steps par epoch
    steps_par_epoch = generateur_entrainement.samples // generateur_entrainement.batch_size
    if generateur_entrainement.samples % generateur_entrainement.batch_size != 0:
        steps_par_epoch += 1
    
    steps_validation = generateur_test.samples // generateur_test.batch_size
    if generateur_test.samples % generateur_test.batch_size != 0:
        steps_validation += 1
    
    # Entraîner le modèle
    historique = modele.fit(
        generateur_entrainement,
        validation_data=generateur_test,
        epochs=epochs,
        steps_per_epoch=steps_par_epoch,
        validation_steps=steps_validation,
        callbacks=callbacks,
        verbose=1
    )
    
    return historique
