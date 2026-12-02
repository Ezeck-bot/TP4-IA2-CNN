import asyncio
import threading
from pathlib import Path

from fastmcp import FastMCP

from samva.serveur.categories import CATEGORIES
from samva.serveur.service import ServiceModele

DOSSIER_SERVEUR = Path(__file__).resolve().parent  # src/serveur
DOSSIER_SAMVA = DOSSIER_SERVEUR.parents[0]  # dossier samva
RACINE_PROJET = DOSSIER_SAMVA.parents[1] # racine du projet
CHEMIN_MODELE = RACINE_PROJET / "models" / "samva_model.keras"
DOSSIER_IMAGES = DOSSIER_SAMVA / "data"  # seul dossier lisible par les outils

mcp = FastMCP("SAMVA")
service = ServiceModele(CHEMIN_MODELE, DOSSIER_IMAGES)


@mcp.tool
async def analyser_panneau(chemin_image: str) -> str:
    """Identifie un panneau de signalisation allemand (GTSRB) à partir d'une image.

    chemin_image : chemin RELATIF au dossier de données autorisé (ex. "gtsrb/14/00001_00000.ppm").
    Retourne le panneau détecté et la confiance, "Panneau incertain" si la confiance est trop
    faible, ou un message d'erreur.
    """
    # Les appels TensorFlow sont bloquants : on les sort de la boucle d'événements.
    return await asyncio.to_thread(service.predire, chemin_image)


@mcp.tool
async def entrainer_panneau(chemin_image: str, categorie: int) -> str:
    """Améliore le modèle avec UNE image dont la catégorie (0 à 42) est connue.

    chemin_image : chemin relatif au dossier de données autorisé.
    categorie : numéro de la catégorie réelle du panneau (voir la ressource "categories").
    Pendant l'entraînement, l'analyse d'images est refusée.
    """
    return await asyncio.to_thread(service.entrainer, chemin_image, categorie)


@mcp.resource("samva://categories", name="categories", mime_type="application/json")
def categories() -> dict[str, list[str]]:
    """Liste des 43 catégories de panneaux reconnues (l'index = le numéro de catégorie)."""
    return {"categories": list(CATEGORIES)}


def demarrer_chargement() -> None:
    # Le chargement de TensorFlow est lent : on le fait en arrière-plan.
    # Le serveur répond tout de suite ; tant que l'état n'est pas PRET, les outils refusent poliment.
    threading.Thread(target=service.charger, name="chargement-modele", daemon=True).start()

# Lancé dès l'import du module : fonctionne avec uv run, fastmcp dev et VS Code.
demarrer_chargement()

def main() -> None:
    mcp.run()  # stdio


if __name__ == "__main__":
    main()
