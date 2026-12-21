"""Transforme la confiance brute de l'œil en vraie probabilité : « 70 % » doit être juste 7 fois sur 10.

L'œil est trop sûr de lui pour certaines classes (oiseau, boîte) et trop timide pour d'autres (valise, four).
Réglé sur les photos de contrôle, jamais sur celles d'examen.
"""
import json

import torch

from lecon9 import ICI, SOURCE, etiquettes, ouvrir, photos
from lecon1 import CLASSES
from modele import charger, meilleur
from noms import TOUT, famille
from scene import Vu, fusionner, iou

FAMILLES, NOMS = ["Personnes", "Animaux", "Objets"], list(TOUT)
PLANCHER, FREIN = 0.03, 2.0  # frein choisi par validation croisée sur le contrôle : une classe rare s'écarte peu de sa famille


def exemples(regarder, reponses, accord=None):
    """[(famille, classe, confiance, juste ?)] ; on ne juge une famille que là où les humains l'ont annotée.

    accord(vue, vraie) : quand les deux jeux ne nomment pas les choses pareil."""
    accord = accord or (lambda vue, vraie: vue == vraie)
    sortie = []
    for i, vrais in reponses.items():
        vus = regarder(i)
        for f in FAMILLES:
            attendus = [x for x in vrais if famille(x[0]) == f]
            pris = set()
            for v in sorted(fusionner([v for v in vus if famille(v.classe) == f]), key=lambda v: -v.score) if attendus else ():
                k = next((k for k, (c, b) in enumerate(attendus) if k not in pris and (f == "Personnes" or accord(v.classe, c))
                          and iou(v.boite, b) >= 0.5), None)
                if k is not None:
                    pris.add(k)
                sortie.append((FAMILLES.index(f), NOMS.index(v.classe), v.score, k is not None))
    return sortie


def ajuster(liste):
    f, c = (torch.tensor([x[n] for x in liste]) for n in (0, 1))
    z = torch.logit(torch.tensor([x[2] for x in liste]).clamp(0.01, 0.99))
    y = torch.tensor([float(x[3]) for x in liste])
    pente, base, ecart = torch.ones(3, requires_grad=True), torch.zeros(3, requires_grad=True), torch.zeros(len(NOMS), requires_grad=True)
    opt = torch.optim.LBFGS([pente, base, ecart], max_iter=300)

    def perte():
        opt.zero_grad()
        p = torch.nn.functional.binary_cross_entropy_with_logits(pente[f] * z + base[f] + ecart[c], y, reduction="sum")
        p = p + FREIN * (ecart ** 2).sum()
        p.backward()
        return p

    opt.step(perte)
    arrondi = lambda noms, t: {n: round(v, 3) for n, v in zip(noms, t.tolist())}
    return {"pente": arrondi(FAMILLES, pente), "base": arrondi(FAMILLES, base), "classe": arrondi(NOMS, ecart)}


if __name__ == "__main__":
    oeil, _ = meilleur()
    m, carte = charger(oeil)
    reponses = {}

    def regarder(i):
        r = m.predict(ouvrir(SOURCE / "images" / f"{i}.jpg"), conf=PLANCHER, device=carte, verbose=False)[0]
        h, l = r.orig_shape  # boîtes ramenées entre 0 et 1, comme les annotations
        return [Vu(r.names[int(c)], s, (b[0] / l, b[1] / h, b[2] / l, b[3] / h)) for b, s, c in
                zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]

    for i in photos("val.txt"):
        for e in etiquettes(i):
            c, x, y, l, h = (float(v) for v in e.split())
            reponses.setdefault(i, []).append((CLASSES[int(c)], (x - l / 2, y - h / 2, x + l / 2, y + h / 2)))
    sortie = ICI / "modeles" / f"{oeil.stem}_calibration.json"
    sortie.write_text(json.dumps(ajuster(exemples(regarder, reponses))))
    print("Écrit :", sortie)
