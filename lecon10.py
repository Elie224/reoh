"""Leçon 10 : les petits objets du quotidien (sacs, vaisselle, livres...).

Pourquoi Roeh les rate : Open Images ne signale pas tous les objets d'une photo. Une tasse
non signalée apprend à l'élève que « ceci n'est rien ».

1. Des photos COCO, où ces objets sont tous encadrés par des humains.
2. Deux professeurs complètent les oublis : l'un connaît COCO, l'autre Open Images.
3. Une image plus grande si elle aide : 800 points au lieu de 640.
4. Mélange des poids avant et après, puis nouvelle calibration de la confiance.

La version 3 n'est gardée que si les personnes et les animaux ne reculent pas.
Les photos de l'examen externe ne servent ni au cours, ni aux réglages.
"""
import argparse
import gc
import json
import os
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import yaml

import examen
import externe
import lecon9
from calibrer import FAMILLES, PLANCHER, ajuster, exemples
from lecon1 import CLASSES, telecharger_gros
from lecon9 import etiquettes, moyenne, ouvrir, photos
from modele import ICI, charger
from noms import PERSONNES, TOUT, famille
from scene import AFFIRMER, Vu, calibrer, iou

COURS = ICI / "donnees" / "lecon10"
MODELES, RESULTATS = ICI / "modeles", ICI / "resultats"
SUIVI = RESULTATS / "lecon10"
DEPART, SORTIE = MODELES / "iris_v2.pt", MODELES / "iris_v3.pt"
NB_COCO, NB_OPEN, NB_ABIMEES, NB_CONTROLE = 14000, 14000, 3000, 1000
TAILLE = 800
QUOTIDIEN = {"backpack", "handbag", "suitcase", "umbrella", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "book",
             "cell phone", "remote", "mouse", "keyboard", "laptop", "tv", "clock", "vase", "scissors", "toothbrush", "microwave", "oven",
             "toaster", "sink", "refrigerator", "potted plant", "chair", "couch", "dining table", "teddy bear", "bench", "sports ball"}
# Le nom par défaut d'un objet COCO ; un professeur le précise parfois (« personne » devient « femme »).
DIRECT = {"cow": "Cattle", "bear": "Brown bear", "sports ball": "Ball", "cup": "Mug", "potted plant": "Houseplant", "dining table": "Table",
          "tv": "Television", "mouse": "Computer mouse", "remote": "Remote control", "keyboard": "Computer keyboard",
          "cell phone": "Mobile phone", "microwave": "Microwave oven"}


def traduire(noms_coco):
    """{classe COCO: notre classe}, pour celles que Roeh connaît."""
    notres = {c.lower(): c for c in TOUT}
    return {n: DIRECT.get(n) or notres[n] for n in noms_coco if n in DIRECT or n in notres}


def table_inverse(noms_coco):
    """{notre classe: classes COCO acceptées}, la même qu'à l'examen externe."""
    minuscules = {c.lower(): c for c in noms_coco}
    t = {c: externe.VERS.get(c) or ({minuscules[c.lower()]} if c.lower() in minuscules else None) for c in TOUT}
    t["Mouse"] = None
    return {c: v for c, v in t.items() if v}


def choisir_coco():
    """Photos du cours et du contrôle, prises dans la partie « train » de COCO : l'examen externe vient de « val »."""
    memo = COURS / "coco.json"
    if memo.exists():
        return json.loads(memo.read_text())
    archive = COURS / "annotations.zip"
    if not archive.exists():
        telecharger_gros(externe.SOURCE + "annotations/annotations_trainval2017.zip", archive)
    print("Lecture des annotations COCO...")
    with zipfile.ZipFile(archive) as z:
        d = json.loads(z.read("annotations/instances_train2017.json"))
    nom = {c["id"]: c["name"] for c in d["categories"]}
    par, foules = defaultdict(list), set()
    for a in d["annotations"]:
        if a["iscrowd"]:
            foules.add(a["image_id"])
        else:
            x, y, l, h = a["bbox"]
            if l >= 4 and h >= 4:
                par[a["image_id"]].append((nom[a["category_id"]], [x, y, x + l, y + h]))
    fichier = {i["id"]: i["file_name"] for i in d["images"]}
    ordre = sorted(set(par) - foules)
    random.Random(10).shuffle(ordre)
    controle, reste = ordre[:NB_CONTROLE], ordre[NB_CONTROLE:]
    compte, cours = Counter(), []
    for objectif in (400, 800, 1400, 2500):  # de plus en plus souple, pour que chaque objet rare soit servi d'abord
        for i in reste:
            if len(cours) >= NB_COCO:
                break
            classes = {c for c, _ in par[i]}
            if any(compte[c] < objectif * (1 if c in QUOTIDIEN else 0.3) for c in classes):
                cours.append(i)
                compte.update(classes)
        pris = set(cours)
        reste = [i for i in reste if i not in pris]
    choix = {"classes": sorted(nom.values()), "cours": {fichier[i]: par[i] for i in cours}, "controle": {fichier[i]: par[i] for i in controle}}
    memo.write_text(json.dumps(choix))
    archive.unlink(missing_ok=True)
    print(len(cours), "photos COCO choisies. Exemples :", {c: compte[c] for c in ("handbag", "backpack", "cup", "bowl", "knife", "book")})
    return choix


def telecharger(fichiers):
    from urllib.request import urlopen

    dossier = COURS / "coco"
    dossier.mkdir(exist_ok=True)

    def un(f):
        for _ in range(4):
            if (dossier / f).exists():
                return True
            try:
                with urlopen(f"{externe.SOURCE}train2017/{f}", timeout=30) as r:
                    octets = r.read()
                if cv2.imdecode(np.frombuffer(octets, np.uint8), 1) is not None:
                    (dossier / f).write_bytes(octets)
            except OSError:
                pass
        return False

    bons = set()
    with ThreadPoolExecutor(16) as ex:
        for n, (f, ok) in enumerate(zip(fichiers, ex.map(un, fichiers)), 1):
            if ok:
                bons.add(f)
            if n % 500 == 0:
                print(f"\rPhotos COCO : {n}/{len(fichiers)}", end="", flush=True)
    print()
    if len(bons) < 0.95 * len(fichiers):
        raise SystemExit("Trop de photos manquent : vérifie la connexion.")
    return bons


def relire(nom, professeur, chemins, conf):
    """{photo: [(classe du professeur, confiance, boîte de 0 à 1)]}, gardé au fur et à mesure."""
    memo, vus = COURS / f"relu_{nom}.jsonl", {}
    if memo.exists():
        for l in memo.read_text().splitlines():
            try:
                i, v = json.loads(l)
                vus[i] = v
            except ValueError:
                pass
    reste = [c for c in chemins if c.name not in vus]
    if reste:
        maitre, carte = charger(professeur)
        with open(memo, "a") as f:
            f.write("\n")
            for n in range(0, len(reste), 8):
                lot = reste[n:n + 8]
                for c, r in zip(lot, maitre.predict([str(x) for x in lot], conf=conf, device=carte, verbose=False)):
                    vus[c.name] = [(r.names[int(k)], round(s, 3), [round(x, 5) for x in b]) for k, s, b in
                                   zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxyn.tolist())]
                    f.write(json.dumps([c.name, vus[c.name]]) + "\n")
                f.flush()
                if n % 200 == 0:
                    print(f"\rProfesseur {nom} : {n}/{len(reste)}", end="", flush=True)
        print()
        del maitre
        gc.collect()
        torch.cuda.empty_cache()
    return vus


def ligne(classe, b):
    return f"{CLASSES.index(classe)} {(b[0] + b[2]) / 2:.6f} {(b[1] + b[3]) / 2:.6f} {b[2] - b[0]:.6f} {b[3] - b[1]:.6f}"


def etiqueter_coco(reponses, vus, vers, inverse):
    """Réponses humaines de COCO, précisées et complétées par le professeur Open Images."""
    lignes, boites = [], []
    for c, b in reponses:
        if c not in vers:
            continue
        classe = vers[c]
        proches = [(s, k) for k, s, bv in vus if iou(b, bv) >= 0.5 and s >= 0.4 and c in inverse.get(k, ()) and k not in ("Person", "Bird")]
        if proches:
            classe = max(proches)[1]
        lignes.append(ligne(classe, b))
        boites.append(b)
    # Ce que COCO ne connaît pas : arbre, fenêtre, lunettes...
    lignes += [ligne(k, b) for k, s, b in vus if k in TOUT and k not in inverse and s >= 0.5]
    return lignes


def completer_open(lignes, vus, vers):
    """Objets que le professeur COCO voit et que personne n'avait signalés. Les gens ont déjà été complétés (leçon 2)."""
    boites = []
    for l in lignes:
        _, x, y, a, h = (float(v) for v in l.split())
        boites.append((x - a / 2, y - h / 2, x + a / 2, y + h / 2))
    neufs = []
    for c, s, b in vus:
        classe = vers.get(c)
        if classe and famille(classe) == "Objets" and s >= 0.5 and all(iou(b, x) < 0.5 for x in boites):
            neufs.append(ligne(classe, b))
            boites.append(b)
    return neufs


def choisir_open():
    """Photos Open Images : d'abord de quoi servir chaque classe, puis au hasard."""
    ordre = photos("train.txt")
    random.Random(11).shuffle(ordre)
    compte, gardees, autres = Counter(), [], []
    for i in ordre:
        classes = {l.split()[0] for l in etiquettes(i)}
        if any(compte[c] < 150 for c in classes):
            gardees.append(i)
            compte.update(classes)
        else:
            autres.append(i)
    return (gardees + autres)[:NB_OPEN]


def preparer():
    if (COURS / "pret").exists():
        return json.loads((COURS / "coco.json").read_text())
    for d in ("cours", "controle_coco"):
        (COURS / d / "images").mkdir(parents=True, exist_ok=True)
        (COURS / d / "labels").mkdir(exist_ok=True)
    coco = choisir_coco()
    vers, inverse = traduire(coco["classes"]), table_inverse(coco["classes"])
    bons = telecharger([*coco["cours"], *coco["controle"]])
    chemins = {f: COURS / "coco" / f for f in bons}
    vus = relire("open", MODELES / "yolov8x-oiv7.pt", [chemins[f] for f in bons], 0.4)
    ancien = lecon9.COURS / "cours"
    ouvertes = choisir_open()
    abimees = [f"{i}_abime" for i in ouvertes if (ancien / "images" / f"{i}_abime.jpg").exists()][:NB_ABIMEES]
    vus_coco = relire("coco", MODELES / "yolov8x.pt", [ancien / "images" / f"{i}.jpg" for i in [*ouvertes, *abimees]], 0.5)

    def poser(dossier, source, lignes):
        cible = COURS / dossier / "images" / source.name
        if not cible.exists():
            os.link(source, cible)
        (COURS / dossier / "labels" / f"{source.stem}.txt").write_text("\n".join(lignes))
        return cible.as_posix()

    listes, ajouts = {"cours": [], "controle_coco": []}, 0
    for partie, dossier in (("cours", "cours"), ("controle", "controle_coco")):
        for f, reponses in coco[partie].items():
            if f not in bons:
                continue
            h, l = ouvrir(chemins[f]).shape[:2]
            relatives = [(c, (b[0] / l, b[1] / h, b[2] / l, b[3] / h)) for c, b in reponses]
            listes[dossier].append(poser(dossier, chemins[f], etiqueter_coco(relatives, vus[f], vers, inverse)))
    for i in [*ouvertes, *abimees]:
        lignes = [l for l in (ancien / "labels" / f"{i}.txt").read_text().splitlines() if l.strip()]
        neufs = completer_open(lignes, vus_coco[f"{i}.jpg"], vers)
        ajouts += len(neufs)
        listes["cours"].append(poser("cours", ancien / "images" / f"{i}.jpg", lignes + neufs))
    print(f"{len(listes['cours'])} photos de cours. Objets oubliés ajoutés aux photos Open Images : {ajouts}")
    for nom, l in listes.items():
        (COURS / f"{nom}.txt").write_text("\n".join(l), encoding="utf-8")
    fiches = {"open": (lecon9.COURS / "val.txt").as_posix(), "coco": (COURS / "controle_coco.txt").as_posix(),
              "abime": (lecon9.COURS / "abime.txt").as_posix()}
    for nom, val in fiches.items():
        (COURS / f"{nom}.yaml").write_text(yaml.safe_dump(
            {"path": COURS.as_posix(), "train": (COURS / "cours.txt").as_posix(), "val": val, "names": dict(enumerate(CLASSES))},
            allow_unicode=True), encoding="utf-8")
    (COURS / "pret").touch()
    return coco


def entrainer(epoques, lot):
    from ultralytics import YOLO

    poids = SUIVI / "weights"
    if (SUIVI / "termine").exists():
        return poids / "last.pt"
    if (poids / "last.pt").exists():
        print("Je reprends l'entraînement interrompu.")
        YOLO(str(poids / "last.pt")).train(resume=True)
    else:
        _, carte = charger(DEPART)
        YOLO(str(DEPART)).train(
            data=str(COURS / "coco.yaml"), epochs=epoques, batch=lot, imgsz=TAILLE, device=carte,
            workers=2, val=False,  # à 800 points, douze lecteurs de photos épuisent la mémoire de Windows
            optimizer="AdamW", lr0=0.00005, lrf=0.05, cos_lr=True, warmup_epochs=1, warmup_bias_lr=0.0,
            close_mosaic=2, patience=0, seed=10, degrees=5.0, plots=False,
            project=str(SUIVI.parent), name=SUIVI.name, exist_ok=True)
    (SUIVI / "termine").touch()
    return poids / "last.pt"


def melanger(apres, coco):
    """(part, taille) choisies sur trois contrôles : Open Images, COCO (objets et animaux), photos abîmées."""
    from ultralytics import YOLO

    memo = COURS / "melange.json"
    if memo.exists() and (COURS / "candidat.pt").exists():
        return json.loads(memo.read_text())
    _, carte = charger(DEPART)
    communes = [CLASSES.index(c) for c in table_inverse(coco["classes"]) if c not in PERSONNES]
    f, essais = COURS / "essai.pt", {}
    for part in (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0):
        moyenne(DEPART, apres, part, f)
        for taille in (640, TAILLE):
            notes = [YOLO(str(f)).val(data=str(COURS / f"{nom}.yaml"), device=carte, workers=0, batch=8, imgsz=taille, plots=False,
                                      verbose=False, project=str(RESULTATS), name="val", exist_ok=True, classes=classes).box.map50 * 100
                     for nom, classes in (("open", None), ("coco", communes), ("abime", None))]
            essais[part, taille] = notes
            print(f"Part {part:.0%}, image {taille} : Open Images {notes[0]:.1f}, COCO {notes[1]:.1f}, abîmées {notes[2]:.1f}", flush=True)
    repere = essais[0.0, 640][0] - 1
    note = lambda k: 0.4 * essais[k][0] + 0.4 * essais[k][1] + 0.2 * essais[k][2]
    part, taille = max((k for k in essais if essais[k][0] >= repere), key=note)
    moyenne(DEPART, apres, part, COURS / "candidat.pt")
    memo.write_text(json.dumps([part, taille]))
    return part, taille


def lire_boites(idents, dossier):
    """{photo: [(classe, boîte de 0 à 1)]} d'après les étiquettes humaines."""
    d = {}
    for i in idents:
        d[i] = []
        for e in (dossier / f"{i}.txt").read_text().splitlines():
            if e.strip():
                c, x, y, l, h = (float(v) for v in e.split())
                d[i].append((CLASSES[int(c)], (x - l / 2, y - h / 2, x + l / 2, y + h / 2)))
    return d


class Essai:
    """Un œil, sa taille d'image et sa calibration."""

    def __init__(self, chemin, taille, calibration=None):
        self.m, self.carte = charger(chemin)
        self.taille, self.calibration = taille, calibration

    def brut(self, chemin):
        return self.m.predict(ouvrir(chemin) if not isinstance(chemin, np.ndarray) else chemin, conf=PLANCHER, imgsz=self.taille,
                              device=self.carte, verbose=False)[0]

    def relatifs(self, chemin):
        r = self.brut(chemin)
        return [Vu(r.names[int(c)], s, tuple(b)) for b, s, c in zip(r.boxes.xyxyn.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]

    def voir(self, image):
        return calibrer(self.brut(image), self.calibration)[0]


def bilan(liste, attendus, calibration):
    """{famille: (trouve, a raison, F1)} quand Roeh affirme ce qui a plus d'une chance sur deux."""
    from calibrer import NOMS
    from scene import probabilite

    d = {}
    for k, f in enumerate(FAMILLES):
        ok = [juste for n, c, s, juste in liste if n == k and probabilite(s, NOMS[c], calibration) >= AFFIRMER]
        t, p = sum(ok) / max(1, attendus[f]), sum(ok) / max(1, len(ok))
        d[f] = (100 * t, 100 * p, 200 * t * p / max(1e-9, t + p))
    return d


def compter(reponses):
    return Counter(famille(c) for v in reponses.values() for c, _ in v)


def controles(coco):
    """Les deux contrôles : [(réponses, chemin d'une photo, règle d'accord, classes jugées)]."""
    inverse = table_inverse(coco["classes"])
    vers = traduire(coco["classes"])
    ouvert = lire_boites(photos("val.txt"), lecon9.SOURCE / "labels")
    autre = {}
    for f, reponses in coco["controle"].items():
        if (COURS / "coco" / f).exists():
            h, l = ouvrir(COURS / "coco" / f).shape[:2]
            autre[f] = [(vers[c], (b[0] / l, b[1] / h, b[2] / l, b[3] / h)) for c, b in reponses if c in vers]
    retour = {v: k for k, v in vers.items()}
    return [(ouvert, lambda i: lecon9.SOURCE / "images" / f"{i}.jpg", None, set(TOUT)),
            (autre, lambda i: COURS / "coco" / i, lambda vue, vraie: retour[vraie] in inverse.get(vue, ()), set(inverse))]


def juger(essai, jeux):
    """Exemples et nombre d'éléments attendus, sur tous les contrôles réunis."""
    liste, total = [], Counter()
    for reponses, chemin, accord, jugees in jeux:
        liste += exemples(lambda i: [v for v in essai.relatifs(chemin(i)) if v.classe in jugees], reponses, accord)
        total += compter(reponses)
    return liste, total


def examiner(essais):
    """Les deux examens, pour l'ancienne et la nouvelle version."""
    lignes = []
    m = next(iter(essais.values())).m
    fiche, idents, boites = examen.preparer(m.names, 15)
    reponses = {i: [(c, (x1, y1, x2, y2)) for c, x1, y1, x2, y2 in boites[i]] for i in idents}
    cartes = {}
    for nom, e in essais.items():
        r = e.m.val(data=str(fiche), classes=[k for k, n in e.m.names.items() if n in TOUT], device=e.carte, workers=0, batch=8, imgsz=e.taille,
                    plots=False, verbose=False, project=str(RESULTATS), name="val", exist_ok=True).box.map50 * 100
        cartes[nom] = (r, bilan(*[exemples(lambda i, e=e: e.relatifs(examen.BASE / "images" / f"{i}.jpg"), reponses), compter(reponses)], e.calibration))
    lignes += ["## Photos Open Images", "", "| | " + " | ".join(essais) + " |", "|---|" + "---|" * len(essais),
               "| Note de l'œil (mAP50) | " + " | ".join(f"{cartes[n][0]:.1f}" for n in essais) + " |"]
    for f in FAMILLES:
        lignes.append(f"| {f} : trouve / a raison | " + " | ".join("{:.0f} % / {:.0f} %".format(*cartes[n][1][f][:2]) for n in essais) + " |")
    ph, table = externe.preparer()
    notes = {n: externe.noter(e.voir, ph, table) for n, e in essais.items()}
    lignes += ["", f"## Examen externe : {len(ph)} photos COCO jamais vues", "", "| | " + " | ".join(essais) + " |", "|---|" + "---|" * len(essais)]
    for f in FAMILLES:
        v = []
        for an, ju, at, tr, _, fam in notes.values():
            v.append(f"{100 * sum(x for c, x in tr.items() if fam[c] == f) / sum(x for c, x in at.items() if fam[c] == f):.0f} % / {100 * ju[f] / max(1, an[f]):.0f} %")
        lignes.append(f"| {f} : trouve / a raison | " + " | ".join(v) + " |")
    for c in ("backpack", "handbag", "cup", "bowl", "knife", "spoon", "book", "bottle", "chair", "cell phone"):
        lignes.append(f"| {c} : trouve | " + " | ".join(f"{100 * x[3][c] / max(1, x[2][c]):.0f} %" for x in notes.values()) + " |")
    for n in (1, 2, 3):
        v = [[b == n for a, b in x[4] if a == n] for x in notes.values()]
        lignes.append(f"| Compte juste, {n} personne{'s' * (n > 1)} | " + " | ".join(f"{100 * sum(x) / max(1, len(x)):.0f} %" for x in v) + " |")
    return lignes


def main(epoques, lot):
    COURS.mkdir(parents=True, exist_ok=True)
    coco = preparer()
    apres = entrainer(epoques, lot)
    part, taille = melanger(apres, coco)
    jeux = controles(coco)
    avant = Essai(DEPART, 640, json.loads((MODELES / "iris_v2_calibration.json").read_text()))
    neuf = Essai(COURS / "candidat.pt", taille)
    liste, total = juger(neuf, jeux)
    neuf.calibration = ajuster(liste)
    ancien = bilan(*juger(avant, jeux), avant.calibration)
    nouveau = bilan(liste, total, neuf.calibration)
    garde = (nouveau["Objets"][2] > ancien["Objets"][2] + 1 and all(nouveau[f][2] >= ancien[f][2] - 1 for f in ("Personnes", "Animaux")))
    s = ["# Bulletin de la leçon 10 : les petits objets", "",
         f"Part du cours dans la moyenne : {part:.0%}. Image de {taille} points. L'œil pèse {(COURS / 'candidat.pt').stat().st_size / 1e6:.0f} Mo.", "",
         "## Contrôles réunis, qui décident", "", "| Trouve / a raison | Version 2 | Version 3 |", "|---|---|---|"]
    s += [f"| {f} | " + " | ".join("{:.0f} % / {:.0f} %".format(*x[f][:2]) for x in (ancien, nouveau)) + " |" for f in FAMILLES]
    s += ["", "Décision : **la version 3 est gardée.**" if garde else "Décision : **la version 2 reste en place.**", ""]
    s += examiner({"Version 2": avant, "Version 3": neuf})
    texte = "\n".join(s) + "\n"
    print(texte)
    if garde:
        shutil.copy(COURS / "candidat.pt", SORTIE)
        (MODELES / "iris_v3_calibration.json").write_text(json.dumps(neuf.calibration))
        (MODELES / "iris_v3.json").write_text(json.dumps({"taille": taille}))
    (RESULTATS / "bulletin_lecon10.md").write_text(texte, encoding="utf-8")
    if not garde:
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epoques", type=int, default=6)
    p.add_argument("--lot", type=int, default=8)
    a = p.parse_args()
    main(a.epoques, a.lot)
