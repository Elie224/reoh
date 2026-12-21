"""Leçon 9 : corriger les points faibles de l'œil.

1. Essaie un œil plus gros (YOLOv8m) ; garde la taille actuelle si le gain est faible.
2. Le grand professeur ajoute les objets et animaux oubliés dans les annotations.
3. Des photos abîmées exprès : sombres, floues, granuleuses, petites, tournées.
4. Les photos de choses que Roeh confond reviennent plus souvent.
5. Moyenne des poids avant et après, pour ne rien oublier.

La version 2 n'est gardée que si elle bat la version 1 à l'examen.
Relancer la même commande reprend là où elle s'est arrêtée.
"""
import argparse
import gc
import json
import os
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

import examen
from lecon1 import CLASSES, specialiser
from modele import ICI, charger
from noms import TOUT, famille
from scene import Vu, fusionner, iou

SOURCE = ICI / "donnees" / "lecon2"
COURS = ICI / "donnees" / "lecon9"
MODELES = ICI / "modeles"
RESULTATS = ICI / "resultats"
SUIVI = RESULTATS / "lecon9"
SORTIE = MODELES / "iris_v2.pt"
ABIMEES = 9000
GAIN_MINIMUM = 3.0  # points au contrôle pour justifier un œil deux fois plus gros
CONFUS = {"Bull", "Cattle", "Doll", "Goose", "Duck", "Swan", "Microwave oven", "Oven", "Whale", "Dolphin", "Shark",
          "Leopard", "Cheetah", "Tortoise", "Sea turtle", "Goat", "Deer", "Turkey", "Fox"}
# Le moins de fausses annonces acceptable par famille ; au-delà, on cherche à en trouver le plus possible.
PRECISIONS = {"Personnes": 0.75, "Animaux": 0.77, "Objets": 0.67}


def ouvrir(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)


def abimer(im, rng):
    """(photo abîmée, quarts de tour). Les dégâts sont ceux d'un téléphone : nuit, bougé, zoom, mauvais sens."""
    alea = np.random.default_rng(rng.randrange(2 ** 32))
    h, l = im.shape[:2]
    quoi = rng.choice(["nuit", "nuit", "flou", "bouge", "petite", "petite", "claire", "compressee", "grise", "tournee", "tournee", "grain"])
    tours = 0
    if quoi == "nuit":
        im = np.clip(im * rng.uniform(0.08, 0.4) + alea.normal(0, rng.uniform(2, 12), im.shape), 0, 255).astype(np.uint8)
    elif quoi == "grain":
        im = np.clip(im + alea.normal(0, rng.uniform(12, 45), im.shape), 0, 255).astype(np.uint8)
    elif quoi == "flou":
        im = cv2.GaussianBlur(im, (0, 0), max(h, l) * rng.uniform(0.002, 0.009))
    elif quoi == "bouge":
        n = max(3, int(max(h, l) * rng.uniform(0.01, 0.035)))
        trace = np.zeros((n, n), np.float32)
        trace[n // 2] = 1 / n
        trace = cv2.warpAffine(trace, cv2.getRotationMatrix2D((n / 2 - 0.5, n / 2 - 0.5), rng.uniform(0, 180), 1), (n, n))
        im = cv2.filter2D(im, -1, trace / max(1e-6, trace.sum()))
    elif quoi == "petite":
        e = rng.uniform(80, 260) / max(h, l)
        im = cv2.resize(cv2.resize(im, None, fx=e, fy=e, interpolation=cv2.INTER_AREA), (l, h))
    elif quoi == "claire":
        im = np.clip(im.astype(np.float32) * rng.uniform(1.5, 2.6), 0, 255).astype(np.uint8)
    elif quoi == "compressee":
        im = cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(6, 25)])[1], 1)
    elif quoi == "grise":
        im = cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    else:
        tours = rng.choice([1, 1, 2, 3, 3])
        im = np.ascontiguousarray(np.rot90(im, tours))
    return im, tours


def tourner(ligne, tours):
    """Suit la photo : np.rot90 tourne dans le sens inverse des aiguilles d'une montre."""
    c, x, y, l, h = ligne.split()
    x, y = float(x), float(y)
    for _ in range(tours):
        x, y, l, h = y, 1 - x, h, l
    return f"{c} {x:.6f} {y:.6f} {l} {h}"


def photos(nom):
    return [Path(p.strip()).name[:-4] if "\\" not in p else p.strip().rsplit("\\", 1)[-1][:-4]
            for p in (SOURCE / nom).read_text(encoding="utf-8").splitlines() if p.strip()]


def etiquettes(i):
    return [l for l in (SOURCE / "labels" / f"{i}.txt").read_text().splitlines() if l.strip()]


def completer(idents, professeur):
    """Objets et animaux vus par le professeur et absents des annotations. {photo: [lignes]}"""
    memo = COURS / "corrections.jsonl"
    ajouts = {}
    if memo.exists():
        for l in memo.read_text().splitlines():
            try:
                i, v = json.loads(l)
                ajouts[i] = v
            except ValueError:
                pass
    reste = [i for i in idents if i not in ajouts]
    if reste:
        maitre, carte = charger(professeur)
        with open(memo, "a") as f:
            f.write("\n")
            for n in range(0, len(reste), 8):
                lot = reste[n:n + 8]
                for i, r in zip(lot, maitre.predict([str(SOURCE / "images" / f"{x}.jpg") for x in lot], conf=0.5,
                                                    device=carte, verbose=False)):
                    h, l = r.orig_shape
                    vus = [Vu(r.names[int(c)], p, (b[0] / l, b[1] / h, b[2] / l, b[3] / h)) for b, p, c in
                           zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()) if r.names[int(c)] in TOUT]
                    connues = []
                    for e in etiquettes(i):
                        c, x, y, a, b = (float(v) for v in e.split())
                        connues.append((famille(CLASSES[int(c)]), (x - a / 2, y - b / 2, x + a / 2, y + b / 2)))
                    # Même endroit et même famille : l'annotation humaine garde le dernier mot.
                    neufs = [v for v in fusionner(vus) if famille(v.classe) != "Personnes"
                             and all(f2 != famille(v.classe) or iou(v.boite, b) < 0.45 for f2, b in connues)]
                    ajouts[i] = [f"{CLASSES.index(v.classe)} {(v.boite[0] + v.boite[2]) / 2:.6f} {(v.boite[1] + v.boite[3]) / 2:.6f} "
                                 f"{v.boite[2] - v.boite[0]:.6f} {v.boite[3] - v.boite[1]:.6f}" for v in neufs]
                    f.write(json.dumps([i, ajouts[i]]) + "\n")
                f.flush()
                print(f"\rRelecture par le professeur : {min(n + 8, len(reste))}/{len(reste)}", end="", flush=True)
        print()
        del maitre
        gc.collect()
        torch.cuda.empty_cache()
    print(f"Objets et animaux ajoutés : {sum(len(ajouts[i]) for i in idents)}, sur {sum(bool(ajouts[i]) for i in idents)} photos.")
    return ajouts


def ecrire(dossier, nom, im):
    cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(dossier / "images" / f"{nom}.jpg")


def fiche(nom, liste):
    (COURS / f"{nom}.txt").write_text("\n".join(liste), encoding="utf-8")


def preparer(professeur):
    if (COURS / "pret").exists():
        return
    for d in ("cours", "controle_abime"):
        (COURS / d / "images").mkdir(parents=True, exist_ok=True)
        (COURS / d / "labels").mkdir(exist_ok=True)
    cours, controle = photos("train.txt"), photos("val.txt")
    ajouts = completer(cours, professeur)
    chemin = lambda d, n: (COURS / d / "images" / f"{n}.jpg").as_posix()
    liste = []
    for i in cours:
        cible = COURS / "cours" / "images" / f"{i}.jpg"
        if not cible.exists():
            os.link(SOURCE / "images" / f"{i}.jpg", cible)
        lignes = etiquettes(i) + ajouts[i]
        (COURS / "cours" / "labels" / f"{i}.txt").write_text("\n".join(lignes))
        liste.append(chemin("cours", i))
        if any(CLASSES[int(l.split()[0])] in CONFUS for l in lignes):
            liste.append(chemin("cours", i))
    rng = random.Random(9)
    for n, i in enumerate(rng.sample(cours, min(ABIMEES, len(cours))), 1):
        nom = f"{i}_abime"
        im, tours = abimer(ouvrir(SOURCE / "images" / f"{i}.jpg"), rng)
        if not (COURS / "cours" / "images" / f"{nom}.jpg").exists():
            ecrire(COURS / "cours", nom, im)
        lignes = etiquettes(i) + ajouts[i]
        (COURS / "cours" / "labels" / f"{nom}.txt").write_text("\n".join(tourner(l, tours) for l in lignes))
        liste.append(chemin("cours", nom))
        if n % 200 == 0:
            print(f"\rPhotos abîmées : {n}", end="", flush=True)
    print()
    rng = random.Random(10)
    for i in controle:  # les annotations humaines d'origine, sans ajout
        im, tours = abimer(ouvrir(SOURCE / "images" / f"{i}.jpg"), rng)
        ecrire(COURS / "controle_abime", i, im)
        (COURS / "controle_abime" / "labels" / f"{i}.txt").write_text("\n".join(tourner(l, tours) for l in etiquettes(i)))
    fiche("train", liste)
    fiche("val", [(SOURCE / "images" / f"{i}.jpg").as_posix() for i in controle])
    fiche("abime", [chemin("controle_abime", i) for i in controle])
    for nom, val in (("cours", "val.txt"), ("abime", "abime.txt")):
        (COURS / f"{nom}.yaml").write_text(yaml.safe_dump(
            {"path": COURS.as_posix(), "train": "train.txt", "val": val, "names": dict(enumerate(CLASSES))},
            allow_unicode=True), encoding="utf-8")
    print(f"{len(liste)} photos de cours, répétitions comprises.")
    (COURS / "pret").touch()


def noter(m, carte, nom="cours"):
    r = m.val(data=str(COURS / f"{nom}.yaml"), device=carte, workers=0, batch=8, plots=False, verbose=False,
              project=str(RESULTATS), name="val", exist_ok=True)
    return r.box.map50 * 100


def choisir_eleve(m_possible):
    """Nom du modèle de départ. Le choix est gardé pour pouvoir reprendre après une coupure."""
    memo = COURS / "eleve.json"
    if memo.exists():
        return json.loads(memo.read_text())
    from ultralytics import YOLO

    specialiser(MODELES / "yolov8s-oiv7.pt", "iris_s_165.pt")
    specialiser(m_possible, "iris_m_165.pt")
    _, carte = charger(MODELES / "iris_v1.pt")
    notes = {n: noter(YOLO(str(MODELES / f)), carte) for n, f in
             (("s", "iris_s_165.pt"), ("m", "iris_m_165.pt"), ("v1", "iris_v1.pt"))}
    gros = notes["m"] >= notes["s"] + GAIN_MINIMUM
    choix = {"depart": "iris_m_165.pt" if gros else "iris_v1.pt", "lot": 8 if gros else 16,
             "taille": "26 millions de paramètres" if gros else "11 millions de paramètres", "notes": notes}
    print("Avant la leçon, au contrôle :", {k: round(v, 1) for k, v in notes.items()}, "->", choix["depart"])
    memo.write_text(json.dumps(choix))
    return choix


def entrainer(eleve, epoques):
    from ultralytics import YOLO

    poids = SUIVI / "weights"
    if (SUIVI / "termine").exists():
        return poids / "last.pt"
    if (poids / "last.pt").exists():
        print("Je reprends l'entraînement interrompu.")
        YOLO(str(poids / "last.pt")).train(resume=True)
    else:
        _, carte = charger(MODELES / eleve["depart"])
        YOLO(str(MODELES / eleve["depart"])).train(
            data=str(COURS / "cours.yaml"), epochs=epoques, batch=eleve["lot"], imgsz=640, device=carte, workers=4,
            optimizer="AdamW", lr0=0.0001, lrf=0.05, cos_lr=True, warmup_epochs=1, warmup_bias_lr=0.0,
            close_mosaic=2, patience=0, seed=9, degrees=8.0, plots=False,
            project=str(SUIVI.parent), name=SUIVI.name, exist_ok=True)
    (SUIVI / "termine").touch()
    return poids / "last.pt"


def moyenne(avant, apres, part, sortie):
    from ultralytics import YOLO

    m = YOLO(str(avant))
    a, b = m.model.float().state_dict(), YOLO(str(apres)).model.float().state_dict()
    m.model.load_state_dict({k: a[k] * (1 - part) + b[k] * part if a[k].is_floating_point() else b[k] for k in a})
    m.ckpt = {}
    m.save(str(sortie))


def depart_de(eleve):
    """Poids d'avant la leçon (l'assemblage relit ce fichier ; il a pu être mis de côté pendant l'entraînement)."""
    f = MODELES / eleve["depart"]
    cote = f.with_name(f.stem + "_avant.pt")
    if not f.exists() and cote.exists():
        cote.rename(f)
    return f


def melanger(eleve, apres):
    """Choisit le dosage sur le contrôle, photos normales (deux tiers de la note) et abîmées (un tiers).

    Les petites parts comptent : l'élève seul oublie beaucoup de ce que savait le modèle de départ.
    Part 0 = le modèle de départ, si la leçon n'apporte rien."""
    from ultralytics import YOLO

    avant = depart_de(eleve)
    _, carte = charger(MODELES / "iris_v1.pt")
    essais = {}
    for part in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 1.0):
        f = COURS / "essai.pt"
        moyenne(avant, apres, part, f)
        n, a = noter(YOLO(str(f)), carte), noter(YOLO(str(f)), carte, "abime")
        essais[part] = (2 * n + a) / 3
        print(f"Part du cours {part:.0%} : normales {n:.1f}, abîmées {a:.1f}")
    part = max(essais, key=essais.get)
    moyenne(avant, apres, part, COURS / "candidat.pt")
    return part


def relever(m, carte, idents, dossier, boites, conf=0.08):
    """[(vus, vrais)] pour régler les seuils et compter."""
    sortie = []
    for i in idents:
        r = m.predict(ouvrir(dossier / f"{i}.jpg"), conf=conf, device=carte, verbose=False)[0]
        h, l = r.orig_shape
        vus = [Vu(r.names[int(c)], p, tuple(b)) for b, p, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())
               if r.names[int(c)] in TOUT]
        sortie.append((vus, [(c, (x1 * l, y1 * h, x2 * l, y2 * h)) for c, x1, y1, x2, y2 in boites[i]]))
    return sortie


def compter_justes(releve, fam, seuil):
    """(annoncés, justes, attendus). Pour les gens, voir la personne suffit ; on ne compte que les photos où
    les humains ont annoté cette famille."""
    annonces = justes = attendus = 0
    for vus, vrais in releve:
        vrais = [x for x in vrais if famille(x[0]) == fam]
        if not vrais:
            continue
        pris = set()
        for v in fusionner([v for v in vus if famille(v.classe) == fam and v.score >= seuil]):
            annonces += 1
            k = next((k for k, (c, b) in enumerate(vrais) if k not in pris and (fam == "Personnes" or c == v.classe)
                      and iou(v.boite, b) >= 0.5), None)
            if k is not None:
                pris.add(k)
                justes += 1
        attendus += len(vrais)
    return annonces, justes, attendus


def regler(m, carte):
    """Pour chaque famille, le seuil le plus bas qui garde la précision demandée."""
    idents = photos("val.txt")
    boites = defaultdict(list)
    for i in idents:
        for e in etiquettes(i):
            c, x, y, l, h = (float(v) for v in e.split())
            boites[i].append((CLASSES[int(c)], x - l / 2, y - h / 2, x + l / 2, y + h / 2))
    releve = relever(m, carte, idents, SOURCE / "images", boites)
    seuils = {}
    for fam, visee in PRECISIONS.items():
        for s in [x / 100 for x in range(10, 61, 2)]:
            a, j, _ = compter_justes(releve, fam, s)
            if a and j / a >= visee:
                break
        seuils[fam] = s
    return seuils


def faire_examen(chemin, seuils):
    """Mêmes photos d'examen que pour les autres versions, normales puis abîmées."""
    m, carte = charger(chemin)
    f, idents, boites = examen.preparer(m.names, 15)
    r = m.val(data=str(f), classes=[k for k, n in m.names.items() if n in TOUT], device=carte, workers=0, batch=8,
              plots=False, verbose=False, project=str(RESULTATS), name="val", exist_ok=True)
    notes = {m.names[int(c)]: float(x) * 100 for c, x in zip(r.box.ap_class_index, r.box.ap50)}
    moy = lambda fam: np.mean([x for c, x in notes.items() if fam in (None, famille(c))])
    d = {"Ensemble": moy(None), **{fam: moy(fam) for fam in PRECISIONS}}
    normales = relever(m, carte, idents, examen.BASE / "images", boites)
    for fam in PRECISIONS:
        a, j, t = compter_justes(normales, fam, seuils[fam])
        d[f"{fam} : trouve"], d[f"{fam} : a raison"] = 100 * j / t, 100 * j / max(1, a)
    abimees, rng = COURS / "examen_abime", random.Random(11)
    abimees.mkdir(exist_ok=True)
    tri, tournees = idents[::3], {}
    for i in tri:
        im, tours = abimer(ouvrir(examen.BASE / "images" / f"{i}.jpg"), rng)
        cv2.imencode(".jpg", im)[1].tofile(abimees / f"{i}.jpg")
        l = []
        for c, x1, y1, x2, y2 in boites[i]:
            for _ in range(tours):
                x1, y1, x2, y2 = y1, 1 - x2, y2, 1 - x1
            l.append((c, x1, y1, x2, y2))
        tournees[i] = l
    total = np.sum([compter_justes(releve, fam, seuils[fam]) for releve in [relever(m, carte, tri, abimees, tournees)]
                    for fam in PRECISIONS], 0)
    d["Photos abîmées : trouve"], d["Photos abîmées : a raison"] = 100 * total[1] / total[2], 100 * total[1] / max(1, total[0])
    gens = [(sum(famille(c) == "Personnes" for c, _ in vrais),
             sum(v.classe in examen.PERSONNES for v in fusionner([v for v in vus if famille(v.classe) == "Personnes" and v.score >= seuils["Personnes"]])))
            for vus, vrais in normales]
    d["Compte juste avec 1 à 3 personnes"] = 100 * np.mean([a == b for a, b in gens if 1 <= a <= 3])
    return {k: float(v) for k, v in d.items()}


def main(epoques):
    from scene import SEUILS

    COURS.mkdir(parents=True, exist_ok=True)
    preparer(MODELES / "yolov8x-oiv7.pt")
    eleve = choisir_eleve(MODELES / "yolov8m-oiv7.pt")
    apres = entrainer(eleve, epoques)
    part = melanger(eleve, apres)
    candidat = COURS / "candidat.pt"
    m, carte = charger(candidat)
    seuils = regler(m, carte)
    print("Seuils :", seuils)
    avant, maintenant = faire_examen(MODELES / "iris_v1.pt", SEUILS), faire_examen(candidat, seuils)
    garde = maintenant["Ensemble"] > avant["Ensemble"] and maintenant["Personnes"] >= avant["Personnes"] - 1
    s = ["# Bulletin de la leçon 9 : corriger les points faibles", "",
         f"Œil : {eleve['taille']}, {candidat.stat().st_size / 1e6:.0f} Mo. Part du cours dans la moyenne : {part:.0%}.", "",
         "| Mesure, sur les photos d'examen | Roeh v1 | Roeh v2 | Écart |", "|---|---|---|---|"]
    s += [f"| {k} | {avant[k]:.1f} | {maintenant[k]:.1f} | {maintenant[k] - avant[k]:+.1f} |" for k in avant]
    s += ["", "Décision : **la version 2 est gardée.**" if garde else "Décision : **la version 1 reste en place.**"]
    texte = "\n".join(s) + "\n"
    print(texte)
    if garde:
        shutil.copy(candidat, SORTIE)
        (MODELES / "iris_v2.json").write_text(json.dumps(seuils))
    (RESULTATS / "bulletin_lecon9.md").write_text(texte, encoding="utf-8")
    if not garde:
        raise SystemExit(1)  # inutile de refaire les spécialistes pour un œil refusé


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epoques", type=int, default=8)
    sys.exit(main(p.parse_args().epoques))
