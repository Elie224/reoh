"""Leçon 11 : un second petit œil, et l'art d'écouter deux avis.

YOLOv8s, déjà entraîné sur COCO, connaît les sacs, les tasses, les livres et les couteaux, mais seulement
80 sortes de choses : devant un renard, il dit « chien ». On n'entraîne aucun œil ; on apprend quand croire
chacun, selon qu'ils sont d'accord, que l'un se tait ou qu'ils se contredisent.

Apprentissage : 1 200 photos COCO que les deux yeux n'ont pas apprises et la moitié des photos de contrôle
Open Images. Le reste de ces photos vérifie que le second œil vaut la peine. L'examen confirme.
"""
import json
import random
import shutil
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen

import cv2
import numpy as np
import torch

import examen
import externe
import lecon9
from calibrer import FAMILLES, FREIN, NOMS
from lecon1 import telecharger_gros
from lecon10 import lire_boites, table_inverse, traduire
from modele import ICI, charger
from noms import PERSONNES, famille
from scene import AFFIRMER, CAS, PLANCHER, bruts, calibrer, croiser, iou, trancher, trier

COURS = ICI / "donnees" / "lecon11"
MODELES, RESULTATS = ICI / "modeles", ICI / "resultats"
NOMBRE = 1800
RECUL = 2.5  # points que les personnes ou les animaux peuvent perdre, pour au moins 3 gagnés sur les objets
QUOTIDIEN = ("backpack", "handbag", "cup", "bowl", "knife", "spoon", "fork", "book", "bottle", "chair", "cell phone", "remote", "toothbrush")


def preparer():
    """{photo: [(classe COCO, boîte, foule ?)]}"""
    memo = COURS / "reponses.json"
    if not memo.exists():
        archive = COURS / "annotations.zip"
        if not archive.exists():
            telecharger_gros(externe.SOURCE + "annotations/annotations_trainval2017.zip", archive)
        with zipfile.ZipFile(archive) as z:
            d = json.loads(z.read("annotations/instances_val2017.json"))
        nom, fichier = {c["id"]: c["name"] for c in d["categories"]}, {i["id"]: i["file_name"] for i in d["images"]}
        interdites = set(json.loads((externe.DOSSIER / "reponses.json").read_text())["photos"])
        libres = sorted(set(fichier.values()) - interdites)
        par = {f: [] for f in random.Random(23).sample(libres, min(NOMBRE, len(libres)))}
        for a in d["annotations"]:
            f = fichier[a["image_id"]]
            if f in par:
                x, y, l, h = a["bbox"]
                par[f].append((nom[a["category_id"]], (x, y, x + l, y + h), a["iscrowd"]))
        memo.write_text(json.dumps({"classes": sorted(nom.values()), "photos": par}))
        archive.unlink()
    d = json.loads(memo.read_text())
    (COURS / "images").mkdir(exist_ok=True)

    def un(f):
        cible = COURS / "images" / f
        for _ in range(4):
            if cible.exists():
                return True
            try:
                with urlopen(f"{externe.SOURCE}val2017/{f}", timeout=30) as r:
                    octets = r.read()
                if cv2.imdecode(np.frombuffer(octets, np.uint8), 1) is not None:
                    cible.write_bytes(octets)
            except OSError:
                time.sleep(1)
        return False

    with ThreadPoolExecutor(16) as ex:
        bons = dict(zip(d["photos"], ex.map(un, d["photos"])))
    print(f"{sum(bons.values())} photos prêtes.")
    if sum(bons.values()) < 0.95 * len(bons):
        raise SystemExit("Trop de photos manquent : vérifie la connexion.")
    return d["classes"], {f: v for f, v in d["photos"].items() if bons[f]}


class Yeux:
    def __init__(self, classes):
        self.un, self.carte = charger(MODELES / "iris_v3.pt")
        self.deux, _ = charger(MODELES / "yolov8s.pt")
        self.c1 = json.loads((MODELES / "iris_v3_calibration.json").read_text())
        self.noms = {c: n for c, n in traduire(classes).items() if c != "bear"}  # « ours » ne dit pas lequel
        self.table = table_inverse(classes)

    def regarder(self, chemin):
        image = lecon9.ouvrir(chemin)
        sortie = [m.predict(image, conf=PLANCHER, imgsz=640, device=self.carte, quantize=16, verbose=False)[0].cpu() for m in (self.un, self.deux)]
        for r in sortie:
            r.orig_img = None  # on garde des milliers de résultats : pas les photos avec
        return sortie

    def croises(self, couple):
        return croiser(bruts(couple[0]), bruts(couple[1], self.noms), self.table)

    def voir(self, couple, regles):
        """Ce que Roeh affirme. regles=None : le premier œil seul."""
        return trier(trancher(self.croises(couple), regles), limites=dict.fromkeys(FAMILLES, AFFIRMER))[0] if regles else calibrer(couple[0], self.c1)[0]


def annoter_coco(croises, reponses, table):
    """[(élément de croiser, juste ?)] ; COCO encadre tout ce qu'il connaît, donc tout y est jugé."""
    vrais = [(c, b) for c, b, foule in reponses if not foule]
    foules = [(c, b) for c, b, foule in reponses if foule]
    sortie, pris = [], set()
    for x in sorted(croises, key=lambda x: -max(x[2] if x[0] != 3 else -9, x[3] if x[0] in (2, 3, 4) else -9)):
        v = x[1]
        if v.classe not in table:
            continue
        r, k = max(((iou(v.boite, b), k) for k, (c, b) in enumerate(vrais) if k not in pris and c in table[v.classe]), default=(0, None))
        if r >= 0.5:
            pris.add(k)
        elif any(c in table[v.classe] and iou(v.boite, b) > 0.1 for c, b in foules):
            continue
        sortie.append((x, r >= 0.5))
    return sortie


def annoter_open(croises, vrais, table):
    """Open Images oublie beaucoup d'objets courants : sur ceux que COCO juge mieux, on n'en tire aucune leçon."""
    familles, sortie, pris = {famille(c) for c, _ in vrais}, [], set()
    for x in sorted(croises, key=lambda x: -max(x[2] if x[0] != 3 else -9, x[3] if x[0] in (2, 3, 4) else -9)):
        v = x[1]
        f = famille(v.classe)
        if f not in familles or f == "Objets" and v.classe in table and x[0] in (0, 2, 3):
            continue
        r, k = max(((iou(v.boite, b), k) for k, (c, b) in enumerate(vrais) if k not in pris
                    and (c == v.classe or f == "Personnes" and c in PERSONNES)), default=(0, None))
        if r >= 0.5:
            pris.add(k)
        sortie.append((x, r >= 0.5))
    return sortie


def apprendre(exemples):
    """Une petite régression : par famille et par cas, le poids de chaque avis ; plus un écart par classe."""
    groupe = torch.tensor([FAMILLES.index(famille(x[1].classe)) * len(CAS) + x[0] for x, _ in exemples])
    classe = torch.tensor([NOMS.index(x[1].classe) * 2 + (x[0] in (3, 4)) for x, _ in exemples])
    un, deux = (torch.tensor([x[n] for x, _ in exemples]) for n in (2, 3))
    y = torch.tensor([float(ok) for _, ok in exemples])
    poids, ecart = torch.zeros(len(FAMILLES) * len(CAS), 3, requires_grad=True), torch.zeros(len(NOMS) * 2, requires_grad=True)
    opt = torch.optim.LBFGS([poids, ecart], max_iter=400)

    def perte():
        opt.zero_grad()
        z = poids[groupe, 0] + poids[groupe, 1] * un + poids[groupe, 2] * deux + ecart[classe]
        p = torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="sum")
        p = p + FREIN * (ecart ** 2).sum() + 0.5 * (poids[:, 1:] ** 2).sum() + 0.05 * (poids[:, 0] ** 2).sum()
        p.backward()
        return p

    opt.step(perte)
    w, e = poids.tolist(), [round(v, 3) for v in ecart.tolist()]
    return {"cas": {f: [[round(v, 4) for v in w[n * len(CAS) + c]] for c in range(len(CAS))] for n, f in enumerate(FAMILLES)},
            "premier": {c: e[2 * n] for n, c in enumerate(NOMS) if e[2 * n]}, "second": {c: e[2 * n + 1] for n, c in enumerate(NOMS) if e[2 * n + 1]}}


def mesurer(couples, photos, yeux, regles):
    """{famille: (trouve, a raison)}, part des photos de 1 à 3 personnes bien comptées, part trouvée des objets du quotidien."""
    an, ju, at, tr, gens, fam = externe.noter_vus(((couples[f], photos[f]) for f in photos), lambda c: yeux.voir(c, regles), yeux.table)
    d = {f: (100 * sum(v for c, v in tr.items() if fam[c] == f) / max(1, sum(v for c, v in at.items() if fam[c] == f)),
             100 * ju[f] / max(1, an[f])) for f in FAMILLES}
    compte = [a == b for a, b in gens if 1 <= a <= 3]
    return d, 100 * sum(compte) / max(1, len(compte)), {c: 100 * tr[c] / max(1, at[c]) for c in QUOTIDIEN}


def mesurer_open(couples, reponses, yeux, regles):
    x = defaultdict(lambda: [0, 0, 0])
    for i, vrais in reponses.items():
        vus = yeux.voir(couples[i], regles)
        for f in FAMILLES:
            attendus, pris = [v for v in vrais if famille(v[0]) == f], set()
            if not attendus:
                continue
            x[f][2] += len(attendus)
            for v in (v for v in vus if famille(v.classe) == f):
                x[f][0] += 1
                k = next((k for k, (c, b) in enumerate(attendus) if k not in pris and (f == "Personnes" or c == v.classe)
                          and iou(v.boite, b) >= 0.5), None)
                if k is not None:
                    pris.add(k)
                    x[f][1] += 1
    return {f: (100 * x[f][1] / max(1, x[f][2]), 100 * x[f][1] / max(1, x[f][0])) for f in FAMILLES}


def relire(yeux, chemins):
    d = {}
    for n, (i, c) in enumerate(chemins.items(), 1):
        d[i] = yeux.regarder(c)
        if n % 100 == 0:
            print(f"\r{n}/{len(chemins)}", end="", flush=True)
    print()
    return d


def agrandir(relatives, couples):
    """Boîtes de 0 à 1 -> en points."""
    sortie = {}
    for i, v in relatives.items():
        h, l = couples[i][0].orig_shape
        sortie[i] = [(c, (b[0] * l, b[1] * h, b[2] * l, b[3] * h)) for c, b in v]
    return sortie


def tableau(titre, un, deux, compte=None):
    ecrire = lambda d, f: "{:.0f} % / {:.0f} %".format(*d[f])
    s = ["", titre, "", "| Trouve / a raison | Un œil | Deux yeux |", "|---|---|---|"]
    s += [f"| {f} | {ecrire(un, f)} | {ecrire(deux, f)} |" for f in FAMILLES]
    return s + ([f"| Compte juste, 1 à 3 personnes | {compte[0]:.0f} % | {compte[1]:.0f} % |"] if compte else [])


def main():
    COURS.mkdir(parents=True, exist_ok=True)
    classes, photos = preparer()
    yeux = Yeux(classes)
    ordre = sorted(photos)
    random.Random(24).shuffle(ordre)
    lecon, verif = ordre[:2 * len(ordre) // 3], ordre[2 * len(ordre) // 3:]
    vus = relire(yeux, {f: COURS / "images" / f for f in ordre})
    ouvertes = sorted(lecon9.photos("val.txt"))
    vus_open = relire(yeux, {i: lecon9.SOURCE / "images" / f"{i}.jpg" for i in ouvertes})
    open_ = agrandir(lire_boites(ouvertes, lecon9.SOURCE / "labels"), vus_open)
    ex_coco = lambda l: [e for f in l for e in annoter_coco(yeux.croises(vus[f]), photos[f], yeux.table)]
    ex_open = lambda l: [e for i in l for e in annoter_open(yeux.croises(vus_open[i]), open_[i], yeux.table)]
    regles = apprendre(ex_coco(lecon) + ex_open(ouvertes[::2]))
    partie, partie_open = {f: photos[f] for f in verif}, {i: open_[i] for i in ouvertes[1::2]}
    c1, c2 = (mesurer(vus, partie, yeux, r) for r in (None, regles))
    o1, o2 = (mesurer_open(vus_open, partie_open, yeux, r) for r in (None, regles))
    s = ["# Bulletin de la leçon 11 : deux yeux, deux avis", "", "Photos de vérification, qui décident."]
    s += tableau(f"## {len(partie)} photos COCO", c1[0], c2[0], (c1[1], c2[1])) + tableau(f"## {len(partie_open)} photos Open Images", o1, o2)
    f1 = lambda p: 2 * p[0] * p[1] / max(1, p[0] + p[1])
    garde = f1(c2[0]["Objets"]) >= f1(c1[0]["Objets"]) + 3 and all(
        f1(b[f]) >= f1(a[f]) - RECUL for a, b in ((c1[0], c2[0]), (o1, o2)) for f in ("Personnes", "Animaux"))
    s += ["", "Décision : **second œil gardé.**" if garde else "Décision : **un seul œil suffit.**"]
    if garde:
        regles = apprendre(ex_coco(ordre) + ex_open(ouvertes))  # tout sert maintenant ; l'examen reste à part
        ph, _ = externe.preparer()
        vus = relire(yeux, {f: externe.DOSSIER / "images" / f for f in ph})
        n1, n2 = (mesurer(vus, ph, yeux, r) for r in (None, regles))
        s += tableau(f"## Examen externe : {len(ph)} autres photos COCO", n1[0], n2[0], (n1[1], n2[1]))
        s += [f"| {c} : trouve | {n1[2][c]:.0f} % | {n2[2][c]:.0f} % |" for c in QUOTIDIEN]
        _, idents, boites = examen.preparer(yeux.un.names, 15)
        vus = relire(yeux, {i: examen.BASE / "images" / f"{i}.jpg" for i in idents})
        rep = agrandir({i: [(b[0], b[1:]) for b in boites[i]] for i in idents}, vus)
        s += tableau(f"## Examen Open Images : {len(idents)} photos", *(mesurer_open(vus, rep, yeux, r) for r in (None, regles)))
        shutil.copyfile(MODELES / "yolov8s.pt", MODELES / "second.pt")
        (MODELES / "fusion.json").write_text(json.dumps({"noms": yeux.noms, "communes": sorted(yeux.table), "regles": regles}, ensure_ascii=False))
    texte = "\n".join(s) + "\n"
    print(texte)
    (RESULTATS / "bulletin_lecon11_fusion.md").write_text(texte, encoding="utf-8")
    if not garde:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
