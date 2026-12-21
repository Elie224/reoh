"""Leçon 1 : mieux voir. Réunit les photos de cours, puis entraîne Roeh.

Relancer la même commande après une interruption reprend là où elle s'est arrêtée.
Les photos viennent de la partie « train » d'Open Images, jamais de l'examen.
"""
import argparse
import csv
import io
import json
import shutil
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from PIL import Image

from examen import BASE as EXAMEN
from examen import CSV, choisir, telecharger
from modele import DEPART, ICI, charger
from noms import PERSONNES, TOUT

COURS = ICI / "donnees" / "lecon1"
SUIVI = ICI / "resultats" / "lecon1b"
SORTIE = ICI / "modeles" / "iris_lecon1b.pt"
ANNOTATIONS = "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv"
PHOTOS = "https://open-images-dataset.s3.amazonaws.com/train/"
CLASSES = list(TOUT)


def telecharger_gros(url, cible):
    """Reprend un gros téléchargement là où il s'est coupé."""
    partiel = cible.with_suffix(".partiel")
    for _ in range(30):
        deja = partiel.stat().st_size if partiel.exists() else 0
        try:
            demande = urllib.request.Request(url, headers={"Range": f"bytes={deja}-"})
            with urllib.request.urlopen(demande, timeout=60) as r:
                if r.status != 206:
                    deja = 0
                total = deja + int(r.headers["Content-Length"])
                with open(partiel, "ab" if deja else "wb") as f:
                    while bloc := r.read(1 << 22):
                        f.write(bloc)
                        print(f"\rAnnotations : {f.tell() / total:.0%}", end="", flush=True)
            if partiel.stat().st_size == total:
                print()
                partiel.replace(cible)
                return
        except OSError as e:
            print("\nCoupure, je reprends :", e)
    raise SystemExit("Téléchargement des annotations impossible.")


def lire_annotations(dossier, objectif, deja=()):
    """Garde seulement les photos utiles, puis efface le fichier de 2 Go."""
    memo = dossier / "choix.json"
    if memo.exists():
        return json.loads(memo.read_text())
    dossier.mkdir(parents=True, exist_ok=True)
    descriptions = EXAMEN / "class-descriptions-boxable.csv"
    if not telecharger(CSV + descriptions.name, descriptions):
        raise SystemExit("Liste des classes introuvable.")
    with open(descriptions, encoding="utf-8") as f:
        code = {c: n for c, n in csv.reader(f) if n in TOUT}
    brut = dossier / "annotations.csv"
    if not brut.exists():
        telecharger_gros(ANNOTATIONS, brut)
    print("Lecture des annotations (quelques minutes)...")
    boites, groupes = defaultdict(list), set()
    with open(brut, encoding="utf-8", newline="") as f:
        lignes = csv.reader(f)
        col = {n: i for i, n in enumerate(next(lignes))}
        ident, label, groupe = col["ImageID"], col["LabelName"], col["IsGroupOf"]
        cotes = [col[k] for k in ("XMin", "YMin", "XMax", "YMax")]
        for r in lignes:
            classe = code.get(r[label])
            if classe is None:
                continue
            if r[groupe] == "1":
                groupes.add(r[ident])  # « un tas de... » : trop flou pour apprendre à compter
            else:
                boites[r[ident]].append((classe, *(float(r[i]) for i in cotes)))
    for i in groupes:
        boites.pop(i, None)
    choisies = choisir(boites, objectif, deja=deja)
    choix = {i: boites[i] for i in choisies}
    memo.write_text(json.dumps(choix))
    brut.unlink()
    return choix


def recuperer(ident, dossier, source=PHOTOS):
    """Télécharge une photo et la réduit à 640 pixels : 4 fois moins de place."""
    cible = dossier / "images" / f"{ident}.jpg"
    if cible.exists():
        return True
    for _ in range(3):
        try:
            with urllib.request.urlopen(f"{source}{ident}.jpg", timeout=60) as r:
                image = Image.open(io.BytesIO(r.read()))
            image.draft("RGB", (640, 640))
            image = image.convert("RGB")
            image.thumbnail((640, 640))
            partiel = cible.with_suffix(".partiel")
            image.save(partiel, "JPEG", quality=90)
            partiel.replace(cible)
            return True
        except OSError:
            pass
    return False


def reunir(choix, dossier, source=PHOTOS, minimum=0.9):
    (dossier / "images").mkdir(exist_ok=True)
    print(f"{len(choix)} photos à réunir...")
    bonnes = []
    with ThreadPoolExecutor(16) as ex:
        for n, (ident, ok) in enumerate(zip(choix, ex.map(lambda i: recuperer(i, dossier, source), choix)), 1):
            if ok:
                bonnes.append(ident)
            if n % 100 == 0 or n == len(choix):
                print(f"\rPhotos : {n}/{len(choix)}", end="", flush=True)
    print()
    if len(bonnes) < minimum * len(choix):
        raise SystemExit("Trop de photos manquent : vérifie ta connexion et relance la même commande.")
    return bonnes


def ecrire_cours(choix, listes, dossier):
    (dossier / "labels").mkdir(exist_ok=True)
    (dossier / "labels.cache").unlink(missing_ok=True)
    numero = {c: i for i, c in enumerate(CLASSES)}
    for ident in [i for l in listes.values() for i in l]:
        (dossier / "labels" / f"{ident}.txt").write_text("\n".join(
            f"{numero[c]} {(x1+x2)/2:.6f} {(y1+y2)/2:.6f} {x2-x1:.6f} {y2-y1:.6f}"
            for c, x1, y1, x2, y2 in choix[ident]))
    for nom, idents in listes.items():
        (dossier / f"{nom}.txt").write_text(
            "\n".join((dossier / "images" / f"{i}.jpg").as_posix() for i in idents), encoding="utf-8")
    fiche = dossier / "cours.yaml"
    fiche.write_text(yaml.safe_dump({"path": dossier.as_posix(), "train": "train.txt", "val": "val.txt",
                                     "names": dict(enumerate(CLASSES))}, allow_unicode=True), encoding="utf-8")
    return fiche


def preparer():
    choix = lire_annotations(COURS, lambda c: 1200 if c in PERSONNES else 150)
    bonnes = reunir(choix, COURS)
    # Une photo sur 20 sert de contrôle pendant l'entraînement.
    return ecrire_cours(choix, {"train": [i for n, i in enumerate(bonnes) if n % 20], "val": bonnes[::20]}, COURS)


def specialiser(depart=None, sortie="iris_165.pt"):
    """Passe de 601 à 165 classes en gardant tout ce que le modèle sait déjà sur elles."""
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel

    ancien, _ = charger(depart)
    source = ancien.model.float()
    place = {n: i for i, n in source.names.items()}
    garde = [place[c] for c in CLASSES]
    neuf = DetectionModel({**source.yaml, "nc": len(CLASSES)}, nc=len(CLASSES), verbose=False)
    poids = source.state_dict()
    for cle, cible in neuf.state_dict().items():
        if poids[cle].shape != cible.shape:
            poids[cle] = poids[cle][garde]
    neuf.load_state_dict(poids)
    neuf.names = dict(enumerate(CLASSES))
    ancien.model = neuf
    ancien.ckpt = {}
    chemin = DEPART.parent / sortie
    ancien.save(str(chemin))
    return YOLO(str(chemin))


def entrainer(fiche, epoques, lot, taille, depart=None):
    from ultralytics import YOLO

    poids = SUIVI / "weights"
    if (SUIVI / "termine").exists():
        raise SystemExit(f"La leçon 1 est déjà terminée : {SORTIE}")
    if (poids / "last.pt").exists():
        print("Je reprends l'entraînement interrompu.")
        YOLO(str(poids / "last.pt")).train(resume=True)
    else:
        _, carte = charger(depart)
        specialiser(depart).train(
            data=str(fiche), epochs=epoques, batch=lot, imgsz=taille, device=carte, workers=4,
            # Réglages doux : avec lr0=0.0005 et warmup_bias_lr=0.1 (premier essai), la note
            # de contrôle tombait de 46 à 21 dès la première époque, et les personnes reculaient.
            optimizer="AdamW", lr0=0.0001, lrf=0.05, cos_lr=True, warmup_epochs=2, warmup_bias_lr=0.0,
            close_mosaic=5, patience=8, seed=7,
            project=str(SUIVI.parent), name=SUIVI.name, exist_ok=True)
    shutil.copy(poids / "best.pt", SORTIE)
    (SUIVI / "termine").touch()
    print("\nLeçon terminée :", SORTIE)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epoques", type=int, default=30)
    p.add_argument("--lot", type=int, default=16, help="8 si la carte manque de mémoire")
    p.add_argument("--taille", type=int, default=640)
    p.add_argument("--photos-seulement", action="store_true")
    a = p.parse_args()
    fiche = preparer()
    if not a.photos_seulement:
        entrainer(fiche, a.epoques, a.lot, a.taille)
