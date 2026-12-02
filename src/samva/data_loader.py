from pathlib import Path
from typing import Any

import cv2  #le module OpenCV-Python (cv2)
import numpy as np  #pour un tableau multidimensionnel
import numpy.typing as npt

# mes cosntantes
IMG_WIDTH = 30
IMG_HEIGHT = 30
NUM_CATEGORIES = 43
NORMALISE = 1.0


def preprocess_image(chemin: Path) -> npt.NDArray[Any] | None:
    """
    Lit, redimensionne et normalise UNE image.

    Cette fonction est partagée par l'entraînement (load_data) et par le serveur MCP : le prétraitement est ainsi identique des deux côtés.
    Retourne None si l'image ne peut pas être lue.
    """
    # je lis l'image (cv2.imread retourne None si le fichier est illisible)
    image = cv2.imread(str(chemin))
    if image is None:
        return None

    # je resize l'image
    resize_image = cv2.resize(image, (IMG_WIDTH, IMG_HEIGHT))

    # Normalisation valeurs entre 0 et 1
    return cv2.normalize(resize_image, None, alpha=0, beta=NORMALISE, norm_type=cv2.NORM_MINMAX)

#fonction load_data qui retourne les images correspondantes aux étiquettes correspondantes
def load_data(dataset_path: Path) -> tuple[list[np.ndarray], list[int]]:
    """
    Charge les images et les étiquettes depuis le dossier dataset_path
    """

    images: list[npt.NDArray[Any]] = []
    labels: list[int] = []

    # 1. Boucler sur chaque catégorie (dossier 0 à 42)
    for category in range(NUM_CATEGORIES):
        # Construire le chemin vers le dossier de la catégorie
        category_path = Path(dataset_path / str(category))

        # Vérifier si le dossier existe
        if not category_path.is_dir():
            continue

        #je boucle sur chaque fichier dans le dossier et verifie sur le fichier à la bonne extension
        for filename in category_path.iterdir():
            if not filename.name.endswith(".ppm"):
                continue

            image = preprocess_image(filename)
            if image is None:  # fichier illisible : on l'ignore au lieu de planter
                continue

            # on l'ajoute au tableau
            images.append(image)

             # on ajoute l'étiquette
            labels.append(category)
    
    return images, labels