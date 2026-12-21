"""Leçon 2 : mieux voir les gens, avec un cerveau plus gros.

1. Ajoute des photos de personnes à celles de la leçon 1.
2. Un grand modèle (YOLOv8x) ajoute les personnes oubliées dans les annotations.
3. Entraîne un élève plus grand (YOLOv8s), puis lui fait passer l'examen.

Relancer la même commande après une interruption reprend là où elle s'est arrêtée.
"""
import argparse
import gc
import json
import os
import shutil
import subprocess
import sys

import lecon1
from lecon1 import ecrire_cours, lire_annotations, reunir, specialiser
from modele import ICI, charger
from noms import PERSONNES
from scene import extraire, iou

COURS = ICI / "donnees" / "lecon2"
SUIVI = ICI / "resultats" / "lecon2"
MODELES = ICI / "modeles"
SORTIE = MODELES / "iris_lecon2.pt"


def dedans(a, b):
    """Part de a qui se trouve dans b."""
    l = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0, l) * max(0, h) / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))


def oubliees(vus, boites):
    """Personnes vues par le professeur (coordonnées de 0 à 1) et absentes des annotations."""
    connues = [b[1:] for b in boites if b[0] in PERSONNES]
    return [(v.classe, *v.boite) for v in vus
            if all(iou(v.boite, c) < 0.5 and dedans(v.boite, c) < 0.7 and dedans(c, v.boite) < 0.7
                   for c in connues)]


def corriger(choix, idents, professeur):
    """Le professeur relit chaque photo. Son travail est gardé au fur et à mesure."""
    memo = COURS / "corrections.jsonl"
    ajouts = {}
    if memo.exists():
        for ligne in memo.read_text().splitlines():
            try:
                ident, boites = json.loads(ligne)
                ajouts[ident] = boites
            except ValueError:
                pass  # ligne coupée par une interruption
    reste = [i for i in idents if i not in ajouts]
    if reste:
        import torch

        maitre, carte = charger(professeur)
        with open(memo, "a") as f:
            f.write("\n")
            for n in range(0, len(reste), 8):
                lot = reste[n:n + 8]
                fichiers = [str(COURS / "images" / f"{i}.jpg") for i in lot]
                for ident, r in zip(lot, maitre.predict(fichiers, conf=0.5, device=carte, verbose=False)):
                    h, l = r.orig_shape
                    # seuil=2 : les objets sont ignorés, seules les personnes comptent ici
                    vus = extraire(r, seuil=2, seuil_personnes=0.5)
                    for v in vus:
                        x1, y1, x2, y2 = v.boite
                        v.boite = (x1 / l, y1 / h, x2 / l, y2 / h)
                    ajouts[ident] = oubliees(vus, choix[ident])
                    f.write(json.dumps([ident, ajouts[ident]]) + "\n")
                f.flush()
                print(f"\rRelecture par le professeur : {min(n + 8, len(reste))}/{len(reste)}", end="", flush=True)
        print()
        del maitre
        gc.collect()
        torch.cuda.empty_cache()
    print(f"Personnes oubliées ajoutées : {sum(len(ajouts[i]) for i in idents)}, "
          f"sur {sum(bool(ajouts[i]) for i in idents)} photos.")
    return {i: choix[i] + ajouts.get(i, []) for i in choix}


def preparer(professeur, personnes):
    if (COURS / "pret").exists():
        return COURS / "cours.yaml"
    anciennes = json.loads((lecon1.COURS / "choix.json").read_text())
    choix = lire_annotations(COURS, lambda c: personnes if c in PERSONNES else 150, deja=anciennes)
    (COURS / "images").mkdir(exist_ok=True)
    for ident in anciennes:  # même fichier sur le disque : aucune place perdue
        source, cible = (d / "images" / f"{ident}.jpg" for d in (lecon1.COURS, COURS))
        if source.exists() and not cible.exists():
            os.link(source, cible)
    bonnes = reunir(choix, COURS)
    # Mêmes photos de contrôle qu'à la leçon 1, avec leurs annotations d'origine.
    controle = {p.replace("\\", "/").rsplit("/", 1)[-1][:-4]
                for p in (lecon1.COURS / "val.txt").read_text(encoding="utf-8").split("\n") if p.strip()}
    cours = [i for i in bonnes if i not in controle]
    choix = corriger(choix, cours, professeur)
    fiche = ecrire_cours(choix, {"train": cours, "val": [i for i in bonnes if i in controle]}, COURS)
    (COURS / "pret").touch()
    return fiche


def entrainer(fiche, eleve, epoques, lot, taille):
    from ultralytics import YOLO

    poids = SUIVI / "weights"
    if (poids / "last.pt").exists():
        print("Je reprends l'entraînement interrompu.")
        YOLO(str(poids / "last.pt")).train(resume=True)
    else:
        m = specialiser(eleve, "iris_s_165.pt")
        _, carte = charger(eleve)
        depart = m.val(data=str(fiche), device=carte, workers=0, batch=8, plots=False, verbose=False,
                       project=str(SUIVI.parent), name="val", exist_ok=True)
        print(f"\nNote de contrôle du nouvel élève avant la leçon : {depart.box.map50 * 100:.1f}\n")
        YOLO(str(MODELES / "iris_s_165.pt")).train(
            data=str(fiche), epochs=epoques, batch=lot, imgsz=taille, device=carte, workers=4,
            optimizer="AdamW", lr0=0.0001, lrf=0.05, cos_lr=True, warmup_epochs=2, warmup_bias_lr=0.0,
            close_mosaic=3, patience=6, seed=7,
            project=str(SUIVI.parent), name=SUIVI.name, exist_ok=True)
    shutil.copy(poids / "best.pt", SORTIE)
    (SUIVI / "termine").touch()
    print("\nLeçon terminée :", SORTIE)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epoques", type=int, default=15)
    p.add_argument("--lot", type=int, default=16, help="8 si la carte manque de mémoire")
    p.add_argument("--personnes", type=int, default=3500, help="photos visées par classe de personnes")
    a = p.parse_args()
    if not (SUIVI / "termine").exists():
        fiche = preparer(MODELES / "yolov8x-oiv7.pt", a.personnes)
        entrainer(fiche, MODELES / "yolov8s-oiv7.pt", a.epoques, a.lot, 640)
    print("Place à l'examen.")
    sys.exit(subprocess.call([sys.executable, str(ICI / "examen.py"), "--modele", str(SORTIE)]))
