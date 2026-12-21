"""Examen d'entrée : note l'élève sur des photos Open Images de validation.

Les mêmes photos sont reprises à chaque examen : on compare donc avant et après.
"""
import argparse
import csv
import json
import random
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import yaml

from modele import charger
from noms import PERSONNES, TOUT, famille
from scene import SEUIL_PERSONNES, extraire, iou

ICI = Path(__file__).resolve().parent
BASE = ICI / "donnees" / "examen"
RESULTATS = ICI / "resultats"
CSV = "https://storage.googleapis.com/openimages/v5/"
PHOTOS = "https://open-images-dataset.s3.amazonaws.com/validation/"


def telecharger(url, cible):
    if cible.exists():
        return True
    cible.parent.mkdir(parents=True, exist_ok=True)
    partiel = cible.with_suffix(".partiel")
    for essai in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(partiel, "wb") as f:
                while bloc := r.read(1 << 20):
                    f.write(bloc)
            partiel.replace(cible)
            return True
        except OSError as e:
            erreur = e
    print("Échec :", url, erreur)
    return False


def choisir(boites, objectif, graine=7, deja=()):
    """objectif(classe) photos par classe, pour ne pas favoriser les classes fréquentes."""
    par = defaultdict(set)
    for image, lignes in boites.items():
        for classe, *_ in lignes:
            par[classe].add(image)
    rng, choisies = random.Random(graine), set(deja)
    for classe in sorted(par, key=lambda c: (len(par[c]), c)):
        manque = objectif(classe) - len(par[classe] & choisies)
        reste = sorted(par[classe] - choisies)
        rng.shuffle(reste)
        choisies.update(reste[:max(0, manque)])
    return sorted(choisies)


def preparer(noms_modele, par_classe):
    for f in ("class-descriptions-boxable.csv", "validation-annotations-bbox.csv"):
        if not telecharger(CSV + f, BASE / f):
            raise SystemExit("Téléchargement des annotations impossible.")
    with open(BASE / "class-descriptions-boxable.csv", encoding="utf-8") as f:
        code = {c: n for c, n in csv.reader(f)}
    boites = defaultdict(list)
    with open(BASE / "validation-annotations-bbox.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            classe = code.get(r["LabelName"])
            if classe in TOUT and r["IsGroupOf"] != "1":
                boites[r["ImageID"]].append(
                    (classe, *(float(r[k]) for k in ("XMin", "YMin", "XMax", "YMax"))))
    # Plus de personnes : avec 19 garçons, un pourcentage ne veut pas dire grand-chose.
    choisies = choisir(boites, lambda c: 100 if c in PERSONNES else par_classe)
    print(f"{len(choisies)} photos d'examen à réunir...")
    with ThreadPoolExecutor(8) as ex:
        ok = list(ex.map(lambda i: telecharger(f"{PHOTOS}{i}.jpg", BASE / "images" / f"{i}.jpg"), choisies))
    choisies = [i for i, bon in zip(choisies, ok) if bon]
    if not choisies:
        raise SystemExit("Aucune photo téléchargée.")
    numero = {n: i for i, n in noms_modele.items()}
    (BASE / "labels").mkdir(exist_ok=True)
    (BASE / "labels.cache").unlink(missing_ok=True)  # les numéros de classe changent selon le modèle
    for i in choisies:
        lignes = [f"{numero[c]} {(x1+x2)/2:.6f} {(y1+y2)/2:.6f} {x2-x1:.6f} {y2-y1:.6f}"
                  for c, x1, y1, x2, y2 in boites[i]]
        (BASE / "labels" / f"{i}.txt").write_text("\n".join(lignes), encoding="utf-8")
    liste = BASE / "photos.txt"
    liste.write_text("\n".join((BASE / "images" / f"{i}.jpg").as_posix() for i in choisies), encoding="utf-8")
    fiche = BASE / "examen.yaml"
    fiche.write_text(yaml.safe_dump({"path": BASE.as_posix(), "train": "photos.txt", "val": "photos.txt",
                                     "names": dict(noms_modele)}, allow_unicode=True), encoding="utf-8")
    return fiche, choisies, boites


def noter_personnes(modele, carte, images, boites):
    """Pour chaque vraie personne : que dit Roeh ?"""
    table = defaultdict(Counter)
    for i in images:
        vraies = [b for b in boites[i] if b[0] in PERSONNES and b[0] != "Person"]
        if not vraies:
            continue
        r = modele.predict(str(BASE / "images" / f"{i}.jpg"), conf=SEUIL_PERSONNES, device=carte, verbose=False)[0]
        h, l = r.orig_shape
        vus = [v for v in extraire(r) if v.classe in PERSONNES]
        for classe, x1, y1, x2, y2 in vraies:
            cadre = (x1 * l, y1 * h, x2 * l, y2 * h)
            proche = max(vus, key=lambda v: iou(v.boite, cadre), default=None)
            trouve = proche is not None and iou(proche.boite, cadre) >= 0.5
            table[classe][proche.classe if trouve else "non vu"] += 1
    return table


def bulletin(nom, notes, table, nombre, avant=None):
    par = defaultdict(list)
    for classe, note in notes.items():
        par[famille(classe)].append(classe)
    par["**Ensemble**"] = list(notes)
    moyenne = lambda classes, n: sum(n.get(c, 0) for c in classes) / len(classes)
    s = [f"# Bulletin de Roeh : {nom}", "",
         f"{datetime.now():%d/%m/%Y %H:%M}, {nombre} photos. Note : mAP50 sur 100 (trouver, bien encadrer et bien nommer).", ""]
    s += ["| Matière | Départ | Maintenant | Progrès |", "|---|---|---|---|"] if avant else ["| Matière | Note |", "|---|---|"]
    for f in ("Personnes", "Animaux", "Objets", "**Ensemble**"):
        if par[f]:
            x = moyenne(par[f], notes)
            s.append(f"| {f} | {moyenne(par[f], avant[0]):.1f} | {x:.1f} | {x - moyenne(par[f], avant[0]):+.1f} |"
                     if avant else f"| {f} | {x:.1f} |")
    if avant:
        ecarts = sorted((x - avant[0].get(c, 0), c) for c, x in notes.items())
        s += ["", "## Plus gros progrès", ""] + [f"- {TOUT[c][0]} : {e:+.1f}" for e, c in ecarts[:-11:-1]]
        s += ["", "## Plus gros reculs", ""] + [f"- {TOUT[c][0]} : {e:+.1f}" for e, c in ecarts[:10]]
    s += ["", "## Points faibles", ""] + [f"- {TOUT[c][0]} : {notes[c]:.1f}" for c in sorted(notes, key=notes.get)[:15]]
    for titre, t in ([("au départ", avant[1])] if avant else []) + [("maintenant" if avant else "", table)]:
        s += ["", f"## Personnes : ce que Roeh répond {titre}".rstrip(), ""] + tableau(t)
    s += ["", "« personne » : Roeh a hésité et n'a pas deviné. Le genre et l'âge sont ceux que les annotateurs ont perçus."]
    return "\n".join(s) + "\n"


def tableau(table):
    colonnes = ["Man", "Woman", "Boy", "Girl", "Person", "non vu"]
    titres = [PERSONNES[c][0] if c in PERSONNES else c for c in colonnes]
    s = ["| En réalité | " + " | ".join(titres) + " |", "|---" * 7 + "|"]
    for c in colonnes[:4]:
        total = sum(table.get(c, {}).values())
        if total:
            s.append(f"| {PERSONNES[c][0]} ({total}) | " +
                     " | ".join(f"{table[c].get(k, 0) / total:.0%}" for k in colonnes) + " |")
    return s


def evaluer(chemin, par_classe):
    """Note un modèle et garde ses notes dans resultats/, pour les comparaisons suivantes."""
    m, carte = charger(chemin)
    fiche, images, boites = preparer(m.names, par_classe)
    ids = [i for i, n in m.names.items() if n in TOUT]
    r = m.val(data=str(fiche), classes=ids, device=carte, workers=0, batch=8, plots=False,
              verbose=False, project=str(RESULTATS), name="val", exist_ok=True)
    notes = {m.names[int(c)]: float(x) * 100 for c, x in zip(r.box.ap_class_index, r.box.ap50)}
    if not notes:
        raise SystemExit("Aucune classe n'a pu être notée.")
    return notes, noter_personnes(m, carte, images, boites), len(images)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--modele", help="modèle entraîné à comparer au niveau de départ")
    p.add_argument("--par-classe", type=int, default=15)
    a = p.parse_args()
    memo = RESULTATS / f"notes_depart_{a.par_classe}.json"
    RESULTATS.mkdir(exist_ok=True)
    if a.modele and memo.exists():
        depart = json.loads(memo.read_text(encoding="utf-8"))
    else:
        depart = evaluer(None, a.par_classe)
        memo.write_text(json.dumps(depart, ensure_ascii=False), encoding="utf-8")
    if a.modele:
        nom = Path(a.modele).stem
        texte = bulletin(nom, *evaluer(a.modele, a.par_classe), avant=depart)
    else:
        nom = "depart"
        texte = bulletin("niveau de départ", *depart)
    sortie = RESULTATS / f"bulletin_{nom}_{datetime.now():%Y-%m-%d_%Hh%M}.md"
    sortie.write_text(texte, encoding="utf-8")
    print(texte, "\nEnregistré :", sortie)
