"""Roeh regarde et raconte.

  python roeh.py                 webcam (Espace : décrire, V : voix, Q : quitter)
  python roeh.py --photo a.jpg   une photo (--json : pour un programme, --lire : textes visibles)
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from modele import ICI
from noms import LEXIQUE, famille
from recit import Roeh, donnees, raconter
from scene import Memoire, phrase, recenser
from voix import Voix

COULEURS = {"Personnes": (255, 176, 59), "Animaux": (94, 214, 140), "Objets": (110, 180, 255)}


def police(taille):
    for nom in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(nom, taille)
        except OSError:
            pass
    return ImageFont.load_default()


def dessiner(image, vus, texte=""):
    toile = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(toile)
    f = police(max(14, toile.height // 32))
    for v in vus:
        couleur = COULEURS[famille(v.classe)]
        d.rectangle(v.boite, outline=couleur, width=3)
        etiquette = f"{LEXIQUE[v.classe][0]} {v.score:.0%}"
        x, y = v.boite[0], max(0, v.boite[1] - f.size - 8)
        d.rectangle(d.textbbox((x + 4, y + 2), etiquette, font=f), fill=couleur)
        d.text((x + 4, y + 2), etiquette, fill="black", font=f)
    if texte:
        d.rectangle((0, toile.height - f.size - 16, toile.width, toile.height), fill="black")
        d.text((10, toile.height - f.size - 10), texte, fill="white", font=f)
    return cv2.cvtColor(np.array(toile), cv2.COLOR_RGB2BGR)


def photo(roeh, chemin, seuil, voix, en_json):
    chemin = Path(chemin)
    if not chemin.is_file():
        raise SystemExit(f"Photo introuvable : {chemin}")
    # imdecode : accepte les accents dans les chemins Windows, contrairement à imread
    octets = np.fromfile(chemin, dtype=np.uint8)
    image = cv2.imdecode(octets, cv2.IMREAD_COLOR) if len(octets) else None
    if image is None:
        raise SystemExit(f"Ce fichier n'est pas une image lisible : {chemin}")
    vus, *reste = roeh.regarder(image, seuil)
    if en_json:
        print(json.dumps(donnees(vus, *reste), ensure_ascii=False, indent=1))
        return
    texte = raconter(vus, *reste)
    sortie = chemin.with_name(chemin.stem + "_roeh.jpg")
    cv2.imencode(".jpg", dessiner(image, vus, texte))[1].tofile(sortie)
    voix.dire(texte)
    voix.attendre()
    print("Image annotée :", sortie)


def webcam(roeh, numero, seuil, voix, pause):
    camera = cv2.VideoCapture(numero)
    if not camera.isOpened():
        raise SystemExit("Webcam introuvable. Essaie --camera 1, ou ferme l'application qui l'utilise.")
    memoire, dernier, moment = Memoire(), None, 0.0
    try:
        while True:
            ok, image = camera.read()
            if not ok:
                print("La webcam ne répond plus.")
                break
            vus = roeh.voir(image, seuil)[0]
            compte = memoire.ajouter(recenser(vus, image.shape[1]))
            texte = phrase(compte)
            cv2.imshow("Roeh", dessiner(image, vus, texte))
            touche = cv2.waitKey(1) & 0xFF
            if touche in (ord("q"), 27):
                break
            if touche == ord("v"):
                voix.active = not voix.active
            change = compte and texte != dernier and time.time() - moment > pause
            if not voix.occupee() and (touche == ord(" ") or change):
                voix.dire(texte)
                dernier, moment = texte, time.time()
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Roeh regarde et raconte.")
    p.add_argument("--photo")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--lire", action="store_true", help="cite aussi les textes visibles (plus lent)")
    p.add_argument("--json", action="store_true", help="rend les données au lieu de la phrase seule")
    p.add_argument("--seuil", type=float, help="pour les animaux et objets ; plus haut = plus prudent")
    p.add_argument("--pause", type=float, default=4, help="secondes entre deux annonces")
    p.add_argument("--muet", action="store_true")
    a = p.parse_args()
    roeh = Roeh(ICI / "modeles" / "roeh", a.lire)
    v = Voix(not a.muet)
    if a.photo:
        photo(roeh, a.photo, a.seuil, v, a.json)
    else:
        webcam(roeh, a.camera, a.seuil, v, a.pause)
