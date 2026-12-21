"""Version 1 : moyenne des poids de l'élève avant et après la leçon 2.

La leçon apprend du neuf mais fait oublier un peu d'ancien ; la moyenne garde les deux.
Part choisie (50 %) sur les photos de contrôle, puis confirmée sur l'examen.
"""
from lecon1 import specialiser
from modele import DEPART

MODELES = DEPART.parent
PART = 0.5


def fusionner(avant, apres, sortie, part=PART):
    from ultralytics import YOLO

    m = specialiser(avant, "iris_s_165.pt")
    a, b = m.model.float().state_dict(), YOLO(str(apres)).model.float().state_dict()
    m.model.load_state_dict({k: a[k] * (1 - part) + b[k] * part if a[k].is_floating_point() else b[k] for k in a})
    m.ckpt = {}
    m.save(str(sortie))


if __name__ == "__main__":
    fusionner(MODELES / "yolov8s-oiv7.pt", MODELES / "iris_lecon2.pt", MODELES / "iris_v1.pt")
    print("Modèle enregistré :", MODELES / "iris_v1.pt")
