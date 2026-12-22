"""Roeh : une photo, une description en français. Version Streamlit Community Cloud (gratuite).

Téléversez une image ou prenez une photo. Rien n'est enregistré.
"""
import sys
from pathlib import Path

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI))  # Streamlit peut lancer l'application depuis la racine du dépôt

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402
from PIL import Image, ImageDraw, ImageFont, ImageOps  # noqa: E402

from noms import LEXIQUE, famille  # noqa: E402
from recit import Roeh, donnees, raconter  # noqa: E402

COULEURS = {"Personnes": (59, 176, 255), "Animaux": (140, 214, 94), "Objets": (255, 180, 110)}
COTE_MAX = 1600  # au-delà, Roeh ne voit pas mieux et la mémoire gratuite est comptée

st.set_page_config(page_title="Roeh", page_icon="👁️", layout="centered")


@st.cache_resource(show_spinner="Roeh se réveille...")
def roeh():
    return Roeh(ICI / "modeles" / "roeh")


def police(taille):
    for nom in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(nom, taille)
        except OSError:
            pass
    return ImageFont.load_default()


def dessiner(toile, elements):
    d = ImageDraw.Draw(toile)
    f = police(max(14, toile.height // 36))
    for e in elements:
        couleur = COULEURS[famille(e.classe)]
        d.rectangle(e.boite, outline=couleur, width=max(2, toile.height // 300))
        etiquette = LEXIQUE[e.classe][0]
        x, y = e.boite[0], max(0, e.boite[1] - f.size - 8)
        d.rectangle(d.textbbox((x + 4, y + 2), etiquette, font=f), fill=couleur)
        d.text((x + 4, y + 2), etiquette, fill="black", font=f)
    return toile


def decrire(fichier):
    try:
        photo = ImageOps.exif_transpose(Image.open(fichier)).convert("RGB")  # photos de téléphone souvent couchées
    except Exception:
        st.error("Ce fichier n'est pas une image lisible.")
        return
    photo.thumbnail((COTE_MAX, COTE_MAX))
    with st.spinner("Roeh regarde..."):
        elements, lieu, doutes, textes = roeh().regarder(cv2.cvtColor(np.asarray(photo), cv2.COLOR_RGB2BGR))
    st.subheader(raconter(elements, lieu, doutes, textes))
    st.image(dessiner(photo.copy(), elements), width="stretch")
    with st.expander("Détails pour les développeurs (JSON)"):
        st.json(donnees(elements, lieu, doutes, textes))


st.title("Roeh · le voyant")
st.caption(f"Une photo, une description en français. Version {roeh().fiche['version']}, moins de 100 Mo.")

televerser, camera = st.tabs(["Téléverser une image", "Prendre une photo"])
with televerser:
    fichier = st.file_uploader("Choisir une image", type=["jpg", "jpeg", "png", "webp", "bmp"])
    if fichier:
        decrire(fichier)
with camera:
    cliche = st.camera_input("Prendre une photo")
    if cliche:
        decrire(cliche)

st.divider()
st.markdown("""**Ce que Roeh fait :** il repère des personnes, des animaux et environ 160 sortes d'objets, et décrit la photo en français.
Le genre et l'âge sont une **apparence estimée**, pas une identité. Roeh ne reconnaît pas qui est une personne
et ne doit pas servir à surveiller ou suivre quelqu'un. Il peut se tromper : quand il doute, il le dit.
Les photos ne sont pas conservées. Code : [github.com/Elie224/reoh](https://github.com/Elie224/reoh), licence AGPL-3.0.""")
