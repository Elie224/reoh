"""Leçon 8 : lire. Le lecteur existe déjà, on lui fait seulement passer un examen.

Réponses humaines de TextOCR (CC BY 4.0), sur des photos Open Images.
"""
import json
import random
import sys
import time
import unicodedata
from collections import defaultdict

import cv2
import numpy as np

from lecon1 import telecharger_gros
from lecture import HAUTEUR_MINIMUM, LETTRES_MINIMUM, SEUIL, Lecteur
from modele import ICI

DOSSIER = ICI / "donnees" / "lecon8"
MOTS = "https://dl.fbaipublicfiles.com/textvqa/data/textocr/TextOCR_0.1_val.json"
PHOTOS = "https://open-images-dataset.s3.amazonaws.com/{}/{}.jpg"
NOMBRE = 400


def simple(t):
    """Compare sans tenir compte des majuscules, des accents et de la ponctuation."""
    t = unicodedata.normalize("NFD", t.lower())
    return "".join(c for c in t if c.isalnum())


def photo(i):
    """Les photos de TextOCR viennent des trois parties d'Open Images."""
    cible = DOSSIER / "images" / f"{i}.jpg"
    return cible.exists() or any(telecharger_discret(PHOTOS.format(p, i), cible) for p in ("train", "test", "validation"))


def telecharger_discret(url, cible):
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=40) as r:
            cible.write_bytes(r.read())
        return True
    except OSError:
        return False


def main():
    from concurrent.futures import ThreadPoolExecutor

    (DOSSIER / "images").mkdir(parents=True, exist_ok=True)
    if not (DOSSIER / "mots.json").exists():
        telecharger_gros(MOTS, DOSSIER / "mots.json")
    d = json.loads((DOSSIER / "mots.json").read_text(encoding="utf-8"))
    par = defaultdict(list)
    for a in d["anns"].values():
        par[a["image_id"]].append(a)
    idents = random.Random(7).sample(sorted(par), min(NOMBRE, len(par)))
    with ThreadPoolExecutor(8) as ex:
        idents = [i for i, ok in zip(idents, ex.map(photo, idents)) if ok]
    print(f"{len(idents)} photos d'examen")
    if len(idents) < 50:
        raise SystemExit("Trop peu de photos disponibles.")
    lecteur = Lecteur(ICI / "modeles" / "lecture")
    a_lire = lus = cites = justes = avec_texte = 0
    duree, exemples = 0, []
    for i in idents:
        im = cv2.imdecode(np.fromfile(DOSSIER / "images" / f"{i}.jpg", dtype=np.uint8), cv2.IMREAD_COLOR)
        h, l = im.shape[:2]
        echelle = h / d["imgs"][i]["height"]
        vrais = [(simple(a["utf8_string"]), a["bbox"][3] * echelle) for a in par[i]]
        tous = {m for m, _ in vrais if m}
        grands = [m for m, t in vrais if t >= HAUTEUR_MINIMUM * h and sum(c.isalpha() for c in m) >= LETTRES_MINIMUM]
        debut = time.time()
        textes = lecteur.lire(im)
        duree += time.time() - debut
        tout = "".join(simple(t) for t, s, _ in lecteur.lignes(im) if s >= SEUIL)
        a_lire += len(grands)
        lus += sum(m in tout for m in grands)
        mots = [simple(m) for t in textes for m in t.split()]
        mots = [m for m in mots if sum(c.isalpha() for c in m) >= LETTRES_MINIMUM]
        cites += len(mots)
        justes += sum(any(m == v or (len(m) > 4 and m in v) for v in tous) for m in mots)
        avec_texte += bool(textes)
        if textes and len(exemples) < 12:
            exemples.append(" / ".join(textes))
    s = ["# Bulletin de la leçon 8 : lire", "",
         f"{len(idents)} photos contenant du texte (TextOCR). Réponses de référence : humains.", "",
         f"- Mots assez grands lus correctement : {lus / max(1, a_lire):.0%} ({a_lire} mots)",
         f"- Quand Roeh cite un mot, il est exact : {justes / max(1, cites):.0%} ({cites} mots)",
         f"- Elle cite un texte sur {avec_texte / len(idents):.0%} de ces photos",
         f"- Temps moyen : {duree / len(idents) * 1000:.0f} ms par photo, sur le processeur", "",
         "Exemples de textes cités :", ""] + [f"- « {e} »" for e in exemples]
    texte = "\n".join(s) + "\n"
    print(texte)
    (ICI / "resultats" / "bulletin_lecon8.md").write_text(texte, encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
