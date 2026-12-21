"""Essai avant la leçon 12 : et si un autre spécialiste donnait le nom ?

Aujourd'hui l'œil fait deux métiers : trouver les choses et les nommer. Ici on lui laisse le premier.
Un grand modèle (SigLIP 2, déjà sur cet ordinateur) choisit le nom parmi toutes les classes précises
d'Open Images. S'il nomme beaucoup mieux que Roeh, il méritera d'être le professeur d'un petit nommeur.
Rien n'est entraîné, rien n'est changé dans Roeh.
"""
import csv
import random
from collections import Counter, defaultdict

import cv2
import numpy as np
import torch
from PIL import Image

import assistant as A
import examen
from modele import ICI
from noms import PERSONNES, TOUT
from scene import iou

PAR_CLASSE, SURFACE = 8, 0.02
RESULTATS = ICI / "resultats"
# Trop vagues pour être un nom : un humain a dit « mammifère » quand il ne savait pas mieux.
VAGUES = set("""Tableware Furniture Carnivore Mammal Animal Vehicle Fruit Shelf Watercraft Food Toy Plant Tire Wheel Dessert Vegetable Drink
Clothing Footwear Invertebrate Insect Reptile Tool Weapon Container Building House Seafood Snack Shellfish Cosmetics Tree Person Aircraft""".split()) | {
    "Land vehicle", "Kitchen appliance", "Kitchen utensil", "Home appliance", "Baked goods", "Office supplies", "Luggage and bags",
    "Sports equipment", "Fashion accessory", "Marine mammal", "Musical instrument", "Traffic sign", "Fast food", "Medical equipment",
    "Auto part", "Bathroom accessory", "Personal care", "Marine invertebrates", "Plumbing fixture", "Dairy Product", "Cooking spray",
    "Vehicle registration plate", "Moths and butterflies", "Window blind", "Bicycle wheel"}
# Deux mots pour la même chose : l'un vaut l'autre.
PAREILS = {"Studio couch": "Couch", "Sofa bed": "Couch", "Loveseat": "Couch", "Coffee cup": "Mug", "Coffee table": "Table",
           "Kitchen & dining room table": "Table", "Desk": "Table", "Gas stove": "Oven", "Alarm clock": "Clock", "Digital clock": "Clock",
           "Wall clock": "Clock", "Kitchen knife": "Knife", "Dagger": "Knife", "Computer monitor": "Television", "Mule": "Horse",
           "Canoe": "Boat", "Sombrero": "Hat", "Cowboy hat": "Hat", "Sun hat": "Hat", "Fedora": "Hat", "Stool": "Chair", "Infant bed": "Bed",
           "Taxi": "Car", "Limousine": "Car", "Goldfish": "Fish", "Raven": "Bird", "Cabinetry": "Cupboard"}
SEIZE = ["a28137165f2a150c", "ba2ce56c4a558b46", "efb4560e129ba18d", "c0818fa38d34f5cd", "2601272daf82eec5", "b87bb9d6db36a333", "93121159f9779350", "1b8b495f818a78f2",
         "95f8d4aec3da2a72", "4e50705a3aecb1be", "5bf6cc2abac82238", "bb9ff06441cbac74", "6425dde0e29af70c", "5415533b238cce4c", "fe74db66cfd0590b", "08d25117a9cc0d10"]


# Des noms qu'Open Images n'a pas : ajouter un mot au nommeur ne demande aucun entraînement.
EN_PLUS = {"Eggplant", "Parsnip", "Ferret", "Great grey owl", "Barn owl", "Eagle owl", "Handheld game console", "Computer printer", "Table lamp"}
PAREILS |= {"Great grey owl": "Owl", "Barn owl": "Owl", "Eagle owl": "Owl", "Computer printer": "Printer", "Table lamp": "Lamp"}
# (photo, ce que c'est, boîte) : choses que personne n'a encadrées
A_LA_MAIN = [(5, "Eggplant", (0.11, 0.03, 0.55, 0.75)), (5, "Parsnip", (0.46, 0.07, 0.70, 0.66)), (16, "Handheld game console", (0.18, 0.06, 0.72, 0.98))]


def meme(a, b):
    return PAREILS.get(a, a) == PAREILS.get(b, b)


def annotations():
    with open(examen.BASE / "class-descriptions-boxable.csv", encoding="utf-8") as f:
        code = {c: n for c, n in csv.reader(f)}
    ou = {p.stem: p for d in (A.DOSSIER, examen.BASE) for p in (d / "images").glob("*.jpg")}
    par = defaultdict(list)
    with open(examen.BASE / "validation-annotations-bbox.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            n = code[r["LabelName"]]
            if r["ImageID"] in ou and r["IsGroupOf"] != "1" and n not in VAGUES and n not in PERSONNES and not n.startswith("Human"):
                b = tuple(float(r[k]) for k in ("XMin", "YMin", "XMax", "YMax"))
                if (b[2] - b[0]) * (b[3] - b[1]) >= SURFACE:
                    par[r["ImageID"]].append((n, b))
    noms = sorted(n for n in {*code.values(), *EN_PLUS} if n not in VAGUES and n not in PERSONNES and not n.startswith("Human"))
    return ou, par, noms


class Nommeur:
    """Les noms sont traduits en nombres une seule fois ; ensuite, seule l'image compte."""

    def __init__(self, noms):
        self.a, self.noms = A.Assistant(), noms
        textes = [f"a photo of a {n.lower().replace(' (ball)', '').replace(' (plant)', ' plant')}." for n in noms]
        with torch.no_grad():
            self.t = torch.cat([self._net(self.a.m.get_text_features(**self.a.p(
                text=textes[k:k + 64], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(self.a.carte)))
                for k in range(0, len(textes), 64)])

    @staticmethod
    def _net(x):
        x = getattr(x, "pooler_output", x).float()  # selon la version de transformers
        return x / x.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def classer(self, vignettes):
        e = self.a.p(images=vignettes, return_tensors="pt").to(self.a.carte)
        z = self._net(self.a.m.get_image_features(pixel_values=e["pixel_values"].to(self.a.m.dtype))) @ self.t.T
        return [[self.noms[k] for k in l] for l in z.topk(5).indices.tolist()]


def main():
    from recit import Roeh

    ou, par, noms = annotations()
    cas = [(i, n, b) for i, l in par.items() for n, b in l]
    random.Random(12).shuffle(cas)
    compte, choix = Counter(), []
    for c in cas:
        if compte[c[1]] < PAR_CLASSE:
            compte[c[1]] += 1
            choix.append(c)
    print(f"{len(choix)} objets et animaux encadrés par des humains, {len(compte)} noms ; choix parmi {len(noms)} noms.")
    roeh, reponses = Roeh(ICI / "modeles" / "roeh"), {}
    ouvrir = lambda i: cv2.imdecode(np.fromfile(ou[i], np.uint8), 1)
    for k, i in enumerate(sorted({c[0] for c in choix}), 1):
        im = ouvrir(i)
        h, l = im.shape[:2]
        surs, doutes = roeh.voir(im)
        reponses[i] = [(v.classe, (v.boite[0] / l, v.boite[1] / h, v.boite[2] / l, v.boite[3] / h), sur) for s, sur in ((surs, True), (doutes, False)) for v in s]
        if k % 100 == 0:
            print(f"\rRoeh : {k}", end="", flush=True)
    print()
    nommeur = Nommeur(noms)

    def vignette(i, b):
        return A.decouper(Image.fromarray(ouvrir(i)[:, :, ::-1]), b)

    avis = []
    for k in range(0, len(choix), 16):
        avis += nommeur.classer([vignette(i, b) for i, _, b in choix[k:k + 16]])
        print(f"\rNommeur : {len(avis)}/{len(choix)}", end="", flush=True)
    print()
    notes = defaultdict(Counter)
    for (i, n, b), rep in zip(choix, avis):
        la = max(((iou(b, x), c, sur) for c, x, sur in reponses[i] if c not in PERSONNES), default=(0, None, False))
        roe = "se tait" if la[0] < 0.5 or not la[2] else "juste" if meme(la[1], n) else "faux"
        for g in ("tous", "mots connus de Roeh" if n in TOUT else "mots inconnus de Roeh"):
            notes[g]["n"] += 1
            notes[g]["roeh " + roe] += 1
            notes[g]["1er"] += meme(rep[0], n)
            notes[g]["3 premiers"] += any(meme(r, n) for r in rep[:3])
    pc = lambda a, b: f"{a / max(1, b):.0%}"
    s = ["# Essai du nommeur", "", f"Même boîte, deux façons de nommer. Le nommeur choisit parmi {len(noms)} noms, sans jamais se taire.", "",
         "| Objets et animaux | Combien | Roeh : juste | Roeh : faux | Roeh se tait | Nommeur : juste | Dans ses 3 premiers |", "|---|---|---|---|---|---|---|"]
    for g, x in notes.items():
        s.append(f"| {g} | {x['n']} | {pc(x['roeh juste'], x['n'])} | {pc(x['roeh faux'], x['n'])} | {pc(x['roeh se tait'], x['n'])} | "
                 f"{pc(x['1er'], x['n'])} | {pc(x['3 premiers'], x['n'])} |")
    # Les 16 photos déjà montrées
    s += ["", "## Les 16 photos du test", "", "| Photo | Ce que les humains ont encadré | Les 3 noms du nommeur |", "|---|---|---|"]
    for k, i in enumerate(SEIZE, 1):
        for n, b in par.get(i, [])[:4] + [(n, b) for p, n, b in A_LA_MAIN if p == k]:
            s.append(f"| {k} | {n} | {', '.join(nommeur.classer([vignette(i, b)])[0][:3])} |")
    texte = "\n".join(s) + "\n"
    print(texte)
    (RESULTATS / "bulletin_essai_nommeur.md").write_text(texte, encoding="utf-8")


if __name__ == "__main__":
    main()
