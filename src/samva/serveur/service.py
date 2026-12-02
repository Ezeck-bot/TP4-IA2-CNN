"""
Service qui gère le modèle SAMVA : chargement, analyse d'une image, entraînement.

Cette classe ne connaît rien de MCP : on peut la tester avec pytest seule.
Règle importante : AUCUN print() ici. Avec stdio, stdout sert au protocole MCP.

Petit lexique des trucs moins courants utilisés plus bas :
- threading.Lock : une "clé". Un seul thread à la fois peut la tenir.
- with self.verrou: : prend la clé au début du bloc et la rend à la fin, automatiquement.
- try / finally    : le bloc finally s'exécute TOUJOURS, même s'il y a eu une erreur.
- Path.resolve()   : calcule le vrai chemin final (élimine les ".." et les liens symboliques).
"""

import logging
import os
import threading
from pathlib import Path
from typing import Any

# Réduit les messages de TensorFlow. Doit être écrit AVANT l'import de tensorflow.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import tensorflow as tf

from samva.data_loader import NUM_CATEGORIES, preprocess_image
from samva.serveur.categories import CATEGORIES

# logging écrit sur stderr (pas stdout) : c'est ce qu'on veut pour un serveur MCP
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------- constantes
SEUIL_CONFIANCE = 0.80  # en dessous, on dit "incertain"

# Les 4 états possibles du service
ETAT_CHARGEMENT = "chargement"  # le modèle n'est pas encore en mémoire
ETAT_PRET = "prêt"  # on peut analyser et entraîner
ETAT_ENTRAINEMENT = "entraînement"  # les poids du modèle sont en train de changer
ETAT_ERREUR = "erreur"  # le chargement a échoué

# Même message pour "hors du dossier autorisé" et "introuvable" :
# on ne révèle pas ce qui existe ou non sur le disque.
MSG_CHEMIN_REFUSE = "Erreur : image introuvable ou chemin non autorisé."
MSG_IMAGE_ILLISIBLE = (
    "Erreur : l'image ne peut pas être lue."
)


class ServiceModele:
    def __init__(self, chemin_modele: Path, racine_images: Path) -> None:
        self.chemin_modele = chemin_modele
        self.racine = racine_images.resolve()  # le SEUL dossier où on a le droit de lire
        self.etat = ETAT_CHARGEMENT
        self.modele: Any = None  # le modèle Keras, rempli par charger()
        self.verrou = threading.Lock()  # protège self.etat et self.modele

    # ENTRAINEMENT
    def charger(self) -> None:
        """Charge le modèle depuis le disque. Lancé dans un thread à part."""
        try:
            modele = tf.keras.models.load_model(self.chemin_modele)
        except Exception:
            logger.exception("Échec du chargement du modèle")
            with self.verrou:
                self.etat = ETAT_ERREUR
            return

        # prends la clé, fais ce bloc, rends la clé
        with self.verrou:
            self.modele = modele
            self.etat = ETAT_PRET

    # fonction pour check si le chemin de l'image saisis par le client est existante et conforme à notre restriction
    def trouver_image(self, chemin_texte: str) -> Path | None:
        """
        Transforme le texte reçu en chemin sûr.
        Retourne None si le chemin est refusé.
        """
        try:
            # je colle le chemin écrit par mon client à mon dossier racine (src/samva/data + gtrsb/data/...ppm)
            chemin = (self.racine / chemin_texte).resolve()
        except (OSError, ValueError):
            return None

        # je vèrifie que le chemin est dans le dossier autorisé
        if not chemin.is_relative_to(self.racine):
            return None

        # si c est une bonne extension et le fichier existe vraiment
        if chemin.suffix.lower() not in ".ppm":
            return None
        if not chemin.is_file():
            return None

        return chemin

    # ANALYSE
    def predire(self, chemin_texte: str) -> str:
        # On garde la clé pendant toute l'analyse : un entraînement ne peut pas
        with self.verrou:
            if self.etat != ETAT_PRET:
                return f"Service indisponible (état : {self.etat}). Réessayez plus tard."


            # bloquer si le chemin correspond pas au dossier autorisé
            chemin = self.trouver_image(chemin_texte)
            if chemin is None:
                return MSG_CHEMIN_REFUSE

            # appel de notre fonction qui est dans data_loader.py, elle se charge de lire, resize et normaliser une image
            image = preprocess_image(chemin)
            if image is None:
                return MSG_IMAGE_ILLISIBLE

            # image[np.newaxis, ...] : le modèle attend un LOT d'images, pas une seule
            probas = self.modele.predict(image[np.newaxis, ...], verbose=0)[0]

        # Ici la clé est rendue
        index = int(np.argmax(probas))  # numéro de la catégorie la plus probable
        confiance = float(probas[index])
        nom = CATEGORIES[index]

        if confiance < SEUIL_CONFIANCE:
            return (
                f"Panneau incertain : meilleure hypothèse « {nom} » à {confiance * 100:.1f} %, "
                f"sous le seuil de {SEUIL_CONFIANCE * 100:.0f} %. "
                "Ne pas utiliser pour une décision de conduite."
            )
        return f"Panneau détecté : {nom} (catégorie {index}), confiance {confiance * 100:.1f} %."

    # ENTRAINEMENT
    def entrainer(self, chemin_texte: str, categorie: int) -> str:

        # si la categorie est inférieur 0 ou supérieur à 42 on bloque et affiche un message
        if categorie < 0 or categorie >= NUM_CATEGORIES:
            return f"Erreur : catégorie invalide (attendu : entier de 0 à {NUM_CATEGORIES - 1})."

        # vérifier l'état, puis passer ENTRAINEMENT
        with self.verrou:

            # si l'etat courant ets différent de l'etat pret on bloque et informe le client
            if self.etat != ETAT_PRET:
                return f"Service indisponible (état : {self.etat}). Réessayez plus tard."

            # on verifie le chemin avce la fonction trouver_image si elle retourne None on affiche un message 
            chemin = self.trouver_image(chemin_texte)
            if chemin is None:
                return MSG_CHEMIN_REFUSE

            # appel de notre fonction qui est dans data_loader.py, elle se charge de lire, resize et normaliser une image
            image = preprocess_image(chemin)
            if image is None:
                return MSG_IMAGE_ILLISIBLE

            # À partir de maintenant, predire() et entrainer() répondent "indisponible"
            self.etat = ETAT_ENTRAINEMENT

        # Étape B : l'entraînement lui-même. La clé est rendue, donc le serveur
        # reste réactif : un appel d'analyse reçoit tout de suite "indisponible".
        try:
            x = image[np.newaxis, ...]  # un lot d'une seule image
            y = tf.keras.utils.to_categorical([categorie], num_classes=NUM_CATEGORIES)
            historique = self.modele.fit(x, y, epochs=1, verbose=0)
            perte = float(historique.history["loss"][0])
        except Exception:
            logger.exception("Échec de l'entraînement")
            return "Erreur : l'entraînement a échoué."
        finally:
            # remettre l'etat à PRET
            with self.verrou:
                self.etat = ETAT_PRET

        return f"Entraînement effectué sur « {CATEGORIES[categorie]} » (perte : {perte:.4f})."