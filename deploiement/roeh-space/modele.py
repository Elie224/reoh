"""Charge l'élève. Le premier lancement télécharge ses poids, ensuite tout est local."""
import json
import sys
from pathlib import Path

ICI = Path(__file__).resolve().parent
DEPART = ICI / "modeles" / "yolov8n-oiv7.pt"


def meilleur():
    """(fichier de l'œil, suffixe de ses spécialistes). Une version sert seulement quand elle est complète."""
    m = DEPART.parent
    for v in ("_v3", "_v2"):
        if all((m / f).exists() for f in (f"iris{v}.pt", f"iris{v}_calibration.json", f"iris_specialistes{v}.pt", f"iris_relations{v}.pt")):
            return m / f"iris{v}.pt", v
    return m / "iris_v1.pt", ""


def version_demandee(arguments):
    """« --v3 » -> « _v3 »."""
    return next((f"_{a[2:]}" for a in arguments if a in ("--v2", "--v3")), "")


def taille_image(version):
    """Côté de l'image donnée à l'œil."""
    f = DEPART.parent / f"iris{version}.json"
    return json.loads(f.read_text()).get("taille", 640) if f.exists() else 640


def charger(chemin=None):
    import torch
    from ultralytics import YOLO, settings

    settings.update({"sync": False})  # aucune statistique envoyée à Ultralytics
    DEPART.parent.mkdir(exist_ok=True)
    carte = 0 if torch.cuda.is_available() else "cpu"
    if carte == "cpu":
        print("Attention : carte graphique non détectée, Roeh tourne sur le processeur.", file=sys.stderr)
    return YOLO(str(chemin or DEPART)), carte
