"""Roeh : une photo, une description en français.

Téléversez une image ou prenez une photo. Rien n'est enregistré.
"""
from pathlib import Path

try:  # sur Hugging Face, ZeroGPU prête une carte graphique le temps d'une photo ; « spaces » doit venir avant torch
    import spaces

    carte_graphique = spaces.GPU(duration=30)
except ImportError:  # sur un PC : rien à faire
    carte_graphique = lambda f: f

import cv2
import gradio as gr
import numpy as np
from PIL import ImageDraw, ImageFont, ImageOps

from noms import LEXIQUE, famille
from recit import Roeh, donnees, raconter

ICI = Path(__file__).resolve().parent
ROEH = Roeh(ICI / "modeles" / "roeh")
VERSION = ROEH.fiche["version"]
COULEURS = {"Personnes": (59, 176, 255), "Animaux": (140, 214, 94), "Objets": (255, 180, 110)}
COTE_MAX = 2048  # au-delà, Roeh ne voit pas mieux et l'envoi est plus lent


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


@carte_graphique
def decrire(photo):
    if photo is None:
        return None, "Téléversez une image ou prenez une photo.", None
    photo = ImageOps.exif_transpose(photo).convert("RGB")  # les photos de téléphone arrivent souvent couchées
    photo.thumbnail((COTE_MAX, COTE_MAX))
    image = cv2.cvtColor(np.asarray(photo), cv2.COLOR_RGB2BGR)
    elements, lieu, doutes, textes = ROEH.regarder(image)
    return dessiner(photo.copy(), elements), raconter(elements, lieu, doutes, textes), donnees(elements, lieu, doutes, textes)


AVERTISSEMENT = """**Ce que Roeh fait :** il repère des personnes, des animaux et environ 160 sortes d'objets, et décrit la photo en français.
Le genre et l'âge sont une **apparence estimée**, pas une identité. Roeh ne reconnaît pas qui est une personne
et ne doit pas servir à surveiller ou suivre quelqu'un. Il peut se tromper : quand il doute, il le dit.
Les photos ne sont pas conservées."""

with gr.Blocks(title="Roeh") as demo:
    gr.Markdown(f"# Roeh · le voyant\nUne photo, une description en français. Version {VERSION}, moins de 100 Mo.")
    with gr.Row():
        with gr.Column():
            entree = gr.Image(type="pil", sources=["upload", "webcam"], label="Téléverser une image ou prendre une photo",
                              webcam_options=gr.WebcamOptions(mirror=False))
            bouton = gr.Button("Décrire", variant="primary")
        with gr.Column():
            texte = gr.Textbox(label="Ce que voit Roeh", lines=3)
            vue = gr.Image(label="Ce qu'il a repéré", interactive=False)
            with gr.Accordion("Détails pour les développeurs (JSON)", open=False):
                details = gr.JSON()
    gr.Markdown(AVERTISSEMENT)
    bouton.click(decrire, entree, [vue, texte, details])
    entree.upload(decrire, entree, [vue, texte, details])

if __name__ == "__main__":
    demo.queue(max_size=16).launch()
