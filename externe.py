"""Examen externe : des photos COCO, d'une autre origine que les leçons de l'œil, et la vitesse réelle.

À passer une seule fois par version : les réglages ne doivent jamais être refaits d'après cet examen.
"""
import json
import random
import statistics
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen

import cv2
import numpy as np

from lecon1 import telecharger_gros
from modele import ICI, charger
from mots import NEUFS, ancetres
from noms import PERSONNES, TOUT, famille
from recit import Roeh
from scene import SEUILS, extraire, iou

DOSSIER = ICI / "donnees" / "externe"
MODELES, RESULTATS = ICI / "modeles", ICI / "resultats"
SOURCE = "http://images.cocodataset.org/"
NOMBRE = 2000
# Nos classes -> celles de COCO, qui range par exemple les camionnettes tantôt en voiture, tantôt en camion.
VERS = {**{c: {"person"} for c in PERSONNES}, "Cattle": {"cow"}, "Bull": {"cow"}, "Brown bear": {"bear"}, "Polar bear": {"bear"},
        "Couch": {"couch"}, "Table": {"dining table"}, "Desk": {"dining table"}, "Houseplant": {"potted plant"}, "Mug": {"cup"},
        "Computer mouse": {"mouse"}, "Computer keyboard": {"keyboard"}, "Mobile phone": {"cell phone"}, "Television": {"tv"},
        "Computer monitor": {"tv"}, "Remote control": {"remote"}, "Microwave oven": {"microwave"}, "Van": {"car", "truck", "bus"},
        "Car": {"car", "truck"}, "Truck": {"truck", "car"}, "Football": {"sports ball"}, "Ball": {"sports ball"}, "Stool": {"chair"},
        **{c: {"bird"} for c in ("Bird", "Duck", "Goose", "Swan", "Eagle", "Owl", "Parrot", "Penguin", "Ostrich", "Chicken", "Turkey")}}


def preparer():
    """{photo: [(classe COCO, boîte, foule ?)]} et la table de nos classes."""
    DOSSIER.mkdir(parents=True, exist_ok=True)
    memo = DOSSIER / "reponses.json"
    if not memo.exists():
        archive = DOSSIER / "annotations.zip"
        if not archive.exists():
            telecharger_gros(SOURCE + "annotations/annotations_trainval2017.zip", archive)
        with zipfile.ZipFile(archive) as z:
            d = json.loads(z.read("annotations/instances_val2017.json"))
        nom = {c["id"]: c["name"] for c in d["categories"]}
        choix = random.Random(17).sample(sorted(i["file_name"] for i in d["images"]), NOMBRE)
        fichier = {i["id"]: i["file_name"] for i in d["images"]}
        par = {f: [] for f in choix}
        for a in d["annotations"]:
            f = fichier[a["image_id"]]
            if f in par:
                x, y, l, h = a["bbox"]
                par[f].append((nom[a["category_id"]], (x, y, x + l, y + h), a["iscrowd"]))
        memo.write_text(json.dumps({"classes": sorted(nom.values()), "photos": par}))
        archive.write_bytes(b"")  # 240 Mo devenus inutiles
    d = json.loads(memo.read_text())
    photos = DOSSIER / "images"
    photos.mkdir(exist_ok=True)

    def recuperer(f):
        for _ in range(4):
            if (photos / f).exists():
                return True
            try:
                with urlopen(f"{SOURCE}val2017/{f}", timeout=30) as r:
                    octets = r.read()
                if cv2.imdecode(np.frombuffer(octets, np.uint8), 1) is not None:
                    (photos / f).write_bytes(octets)
            except OSError:
                time.sleep(1)
        return False

    with ThreadPoolExecutor(16) as ex:
        bons = dict(zip(d["photos"], ex.map(recuperer, d["photos"])))
    print(f"{sum(bons.values())} photos prêtes.")
    if sum(bons.values()) < 0.95 * len(bons):
        raise SystemExit("Trop de photos manquent : vérifie la connexion.")
    minuscules = {c.lower(): c for c in d["classes"]}
    table = {c: VERS.get(c) or ({minuscules[c.lower()]} if c.lower() in minuscules else None) for c in TOUT}
    table["Mouse"] = None  # la souris animale ; COCO ne connaît que celle de l'ordinateur
    for n in NEUFS:  # un « voilier » vaut « boat » ; les mots que COCO ne connaît pas ne sont pas jugés
        table[n] = next((table[a] for a in sorted(ancetres(n)) if table.get(a)), None)
    return {f: v for f, v in d["photos"].items() if bons[f]}, {c: v for c, v in table.items() if v}


def noter(regarder, photos, table):
    """Ce que voit Roeh sur ces photos, comparé aux réponses humaines."""
    return noter_vus(((cv2.imread(str(DOSSIER / "images" / f)), v) for f, v in photos.items()), regarder, table, len(photos))


def noter_vus(couples, regarder, table, total=0):
    """Compteurs par famille et par classe COCO, et nombre de personnes."""
    annonces, justes, attendus, trouves, gens = Counter(), Counter(), Counter(), Counter(), []
    fam = {c: famille(k) for k, v in table.items() if k in TOUT for c in v}
    for n, (image, reponses) in enumerate(couples, 1):
        vus = regarder(image)
        vrais = [(c, b) for c, b, foule in reponses if not foule and c in fam]
        foules = [(c, b) for c, b, foule in reponses if foule]
        for c, _ in vrais:
            attendus[c] += 1
        pris = set()
        for v in sorted(vus, key=lambda v: -v.score):
            if v.classe not in table:
                continue
            possibles = [(iou(v.boite, b), k) for k, (c, b) in enumerate(vrais) if k not in pris and c in table[v.classe]]
            mieux = max(possibles, default=(0, None))
            if mieux[0] < 0.5 and any(c in table[v.classe] and iou(v.boite, b) > 0.1 for c, b in foules):
                continue  # dans une foule non détaillée, on ne peut pas juger
            annonces[famille(v.classe)] += 1
            if mieux[0] >= 0.5:
                pris.add(mieux[1])
                justes[famille(v.classe)] += 1
                trouves[vrais[mieux[1]][0]] += 1
        if not any(c == "person" for c, _ in foules):
            gens.append((sum(c == "person" for c, _ in vrais), sum(v.classe in PERSONNES for v in vus)))
        if total and n % 100 == 0:
            print(f"\r{n}/{total}", end="", flush=True)
    if total:
        print()
    return annonces, justes, attendus, trouves, gens, fam


def vitesse(roeh, photos):
    """Millisecondes par photo, spécialistes compris, une photo à la fois."""
    ims = [cv2.imread(str(DOSSIER / "images" / f)) for f in list(photos)[:220]]
    temps = []
    for im in ims:
        t = time.perf_counter()
        roeh.regarder(im)
        temps.append((time.perf_counter() - t) * 1000)
    temps = sorted(temps[20:])  # les premières chauffent la carte
    return statistics.median(temps), temps[int(0.95 * len(temps))]


def detail(roeh, photos):
    """Où passe le temps : moyenne par étape, en millisecondes."""
    import subprocess

    total = Counter()

    def chronometrer(objet, nom, etape):
        f = getattr(objet, nom)

        def mesure(*a, **k):
            t = time.perf_counter()
            r = f(*a, **k)
            total[etape] += (time.perf_counter() - t) * 1000
            return r

        setattr(objet, nom, mesure)

    chronometrer(roeh.oeil, "regarder", "premier œil")
    if roeh.second:
        chronometrer(roeh.second, "predict", "second œil")
    chronometrer(roeh, "voir", "les yeux et leur accord")
    chronometrer(roeh.special, "dire_lieu", "lieu")
    chronometrer(roeh.special, "dire_postures", "postures")
    chronometrer(roeh, "donner_ages", "visages et âges")
    chronometrer(roeh.couleur, "dire", "couleurs")
    chronometrer(roeh, "relier", "relations")
    ims = [cv2.imread(str(DOSSIER / "images" / f)) for f in list(photos)[:120]]
    for n, im in enumerate(ims):
        if n == 20:
            total.clear()
        roeh.regarder(im)
    texte = ", ".join(f"{k} {v / 100:.0f}" for k, v in total.most_common())
    try:
        etat = subprocess.run(["nvidia-smi", "--query-gpu=pstate,clocks.sm,clocks.max.sm,power.draw,utilization.gpu", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except OSError:
        etat = "inconnu"
    return f"Moyenne par étape, en ms : {texte}. État de la carte juste après : {etat}."


def main():
    import torch

    photos, table = preparer()
    roeh = Roeh(MODELES / "roeh")
    v1, carte = charger(MODELES / "iris_v1.pt")
    essais = {"Première version": lambda im: extraire(v1.predict(im, conf=0.1, device=carte, verbose=False)[0], seuils=SEUILS),
              f"Roeh {roeh.fiche['version']}": lambda im: roeh.voir(im)[0]}
    notes = {nom: noter(f, photos, table) for nom, f in essais.items()}
    mediane, lente = vitesse(roeh, photos)
    roeh_lit = Roeh(MODELES / "roeh", lire=True)
    avec = vitesse(roeh_lit, photos)[0] if roeh_lit.lecteur else None
    pc = lambda a, b: f"{a / b:.0%}" if b else "-"
    s = ["# Examen externe", "", f"{len(photos)} photos COCO (validation 2017), annotées par d'autres humains. L'œil n'a jamais appris dessus. "
         "Seules les classes communes comptent. Aucun réglage n'a été fait d'après ces photos.", "",
         "| Famille | Version | Trouve | A raison quand il annonce |", "|---|---|---|---|"]
    for fa in ("Personnes", "Animaux", "Objets"):
        for nom, (an, ju, at, tr, _, fam) in notes.items():
            t = sum(v for c, v in at.items() if fam[c] == fa)
            s.append(f"| {fa} | {nom} | {pc(sum(v for c, v in tr.items() if fam[c] == fa), t)} de {t} | {pc(ju[fa], an[fa])} |")
    s += ["", "COCO compte aussi les personnes et objets minuscules au fond de la photo, ce qui baisse la part trouvée.", "",
          "| Personnes sur la photo | " + " | ".join(f"Compte juste, {n}" for n in notes) + " |", "|---|" + "---|" * len(notes)]
    for n in (0, 1, 2, 3):
        s.append(f"| {n} | " + " | ".join(pc(sum(b == n for a, b in x[4] if a == n), sum(a == n for a, _ in x[4])) for x in notes.values()) + " |")
    _, _, at, tr, _, _ = list(notes.values())[-1]
    rang = sorted((tr[c] / at[c], c) for c in at if at[c] >= 15)
    s += ["", "Le mieux trouvé : " + ", ".join(f"{c} {x:.0%}" for x, c in rang[::-1][:8]) + ".",
          "Le moins bien trouvé : " + ", ".join(f"{c} {x:.0%}" for x, c in rang[:8]) + ".", "",
          "## Vitesse", "", f"Sur {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'processeur'}, tous les spécialistes compris, une photo à la fois :", "",
          f"- la moitié des photos en moins de {mediane:.0f} ms, 95 % en moins de {lente:.0f} ms ;"]
    s += ["- " + detail(roeh, photos)]
    s += [f"- avec la lecture des textes : {avec:.0f} ms." if avec else "- lecture des textes non mesurée."]
    texte = "\n".join(s) + "\n"
    print(texte)
    (RESULTATS / f"bulletin_externe{'' if roeh.fiche['version'] == '0.9.1' else '_' + roeh.fiche['version']}.md").write_text(texte, encoding="utf-8")


if __name__ == "__main__":
    main()
