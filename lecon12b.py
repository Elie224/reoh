"""Leçon 12 bis : le nommeur nomme très bien seul (70 %), mais mêlé à l'œil, il faisait perdre des mots que l'œil savait.

La leçon 12 a refusé de le garder, à raison. Ici on change la façon de les mettre ensemble, sans rien réentraîner :
l'œil garde la parole, et le nommeur ne la prend que lorsqu'il est vraiment sûr (préciser, contredire, se taire, ajouter).
Les portes sont réglées sur une moitié des photos de contrôle et jugées sur l'autre, puis l'examen tranche.
"""
import json
import pickle
import shutil

import numpy as np
import torch

import assistant as A
import essai_nommeur as E
import examen
from lecon12 import COURS, MODELES, RESULTATS, SORTIE, bilan, choix, controle, ouvrir, tableau, verites
from nommeur import AUTRE, FERMEES, Nommeur, appliquer
from noms import PERSONNES, famille
from recit import Roeh, raconter
from scene import AFFIRMER_A_DEUX, sans_morceaux

ESSAIS = {"preciser": [0.4, 0.55, 0.7, 0.85], "contredire": [0.7, 0.8, 0.9, 0.95], "taire": [0.6, 0.75, 0.9],
          "autre": [0.5, 0.7, 0.9], "ajouter": [0.5, 0.7, 0.85, 0.95], "nouveau": [0.6, 0.75, 0.85, 0.95], "plancher": [0.05, 0.15, 0.3]}
GRILLE = {"contredire": [2.0, 0.95, 0.85, 0.7], "taire": [2.0, 0.9, 0.75], "ajouter": [2.0, 0.85, 0.7, 0.5], "nouveau": [2.0, 0.95, 0.85, 0.75],
          "plancher": [0.15, 0.3]}


def regarder(roeh, photos, nom):
    """{photo: (choses des yeux en boîtes de 0 à 1, avis du nommeur)}, gardé sur le disque."""
    memo = COURS / f"vues_{nom}.pkl"
    if memo.exists():
        return pickle.loads(memo.read_bytes())
    d = {}
    for k, (i, f) in enumerate(photos.items(), 1):
        im = ouvrir(f)
        h, l = im.shape[:2]
        _, choses, avis, _ = roeh.nommeur.interroger(im, roeh.yeux(im))
        for v in choses:
            v.boite = (v.boite[0] / l, v.boite[1] / h, v.boite[2] / l, v.boite[3] / h)
        d[i] = (choses, np.array(avis, np.float16).reshape(len(choses), AUTRE + 1))  # une photo vide donne 0 ligne
        if k % 200 == 0:
            print(f"\rRegard, {nom} : {k}/{len(photos)}", end="", flush=True)
    print()
    memo.write_bytes(pickle.dumps(d))
    return d


def annoncer(vues, portes):
    """Ce que Roeh affirme, objets et animaux, avec ces portes."""
    sortie = {}
    for i, (choses, avis) in vues.items():
        vus = sans_morceaux(appliquer(choses, avis.astype(np.float32), portes, AFFIRMER_A_DEUX))
        sortie[i] = [(v.classe, v.boite) for v in vus if v.classe not in PERSONNES and v.score >= AFFIRMER_A_DEUX.get(famille(v.classe), 0.65)]
    return sortie


def note(c):
    t = c["tous"]
    return (t["juste"] - 2 * t["faux"]) / max(1, t["n"])


def permis(c, ref):
    """Rien ne doit reculer : ni les mots que l'œil savait, ni la justesse quand il parle, ni les erreurs."""
    part = lambda x, g, a, b: x[g][a] / max(1, x[g][b])
    return (part(c, "mots connus de l'œil", "juste", "n") >= part(ref, "mots connus de l'œil", "juste", "n") - 0.005
            and part(c, "tous", "faux", "n") <= part(ref, "tous", "faux", "n")
            and part(c, "tous", "dit juste", "dit") >= part(ref, "tous", "dit juste", "dit") - 0.005)


def regler(vues, vrais, absents, ids):
    """Toutes les combinaisons des portes principales : une porte seule fait souvent reculer quelque chose, plusieurs ensemble non."""
    import itertools

    ref = bilan(annoncer(vues, FERMEES), vrais, absents, ids)
    portes, meilleure = dict(FERMEES), note(ref)
    for c, t, a, n, p in itertools.product(*(GRILLE[k] for k in ("contredire", "taire", "ajouter", "nouveau", "plancher"))):
        essai = {**FERMEES, "contredire": c, "taire": t, "ajouter": a, "nouveau": n, "plancher": p}
        b = bilan(annoncer(vues, essai), vrais, absents, ids)
        if permis(b, ref) and note(b) > meilleure + 1e-4:
            portes, meilleure, choisi = essai, note(b), b
    if portes == FERMEES:
        return portes
    # « Oiseau » devient « chouette » : un nom plus précis que celui des humains ne peut pas être vérifié ;
    # on l'autorise tant qu'il n'ajoute presque aucune erreur vérifiée.
    for x in sorted(ESSAIS["preciser"]):
        b = bilan(annoncer(vues, {**portes, "preciser": x}), vrais, absents, ids)
        if b["tous"]["faux"] / max(1, b["tous"]["n"]) <= choisi["tous"]["faux"] / max(1, choisi["tous"]["n"]) + 0.002:
            return {**portes, "preciser": x}
    return portes


def main():
    d = choix()
    roeh = Roeh(MODELES / "roeh")
    candidat = COURS / "candidat.pt"
    roeh.nommeur = Nommeur(candidat, roeh.oeil.carte)
    photos, vrais, absents = controle(d)
    vues = regarder(roeh, photos, "controle")
    ids = sorted(photos)
    avant, apres = annoncer(vues, FERMEES), {}
    choisies = []
    for k in (0, 1):  # réglées sur une moitié, jugées sur l'autre
        moitie = ids[k::2]
        p = regler({i: vues[i] for i in moitie}, vrais, absents, moitie)
        choisies.append(p)
        apres.update(annoncer({i: vues[i] for i in ids[1 - k::2]}, p))
        print("Portes réglées sur une moitié :", p, flush=True)
    a, b = bilan(avant, vrais, absents, ids), bilan(apres, vrais, absents, ids)
    garde_controle = permis(b, a) and note(b) > note(a) + 0.01
    portes = regler(vues, vrais, absents, ids)
    print("Portes finales :", portes, flush=True)
    # Examen, sur d'autres photos, jamais vues pendant les réglages
    ou, par, _ = E.annotations()
    ex = {i: ou[i] for i in sorted(par)}
    vx, ax = verites(set(ex), examen.BASE / "validation-annotations-bbox.csv", A.DOSSIER / "lieux.csv")
    vues_ex = regarder(roeh, ex, "examen")
    ea, eb = bilan(annoncer(vues_ex, FERMEES), vx, ax, ex), bilan(annoncer(vues_ex, portes), vx, ax, ex)
    garde = garde_controle and permis(eb, ea) and note(eb) > note(ea)
    fiche = torch.load(candidat, map_location="cpu", weights_only=True)
    fiche["portes"] = portes
    torch.save(fiche, candidat)
    roeh.nommeur = Nommeur(candidat, roeh.oeil.carte)
    s = ["# Bulletin de la leçon 12 bis : l'œil garde la parole", "",
         "Note : juste moins deux fois les erreurs. Un nom plus général mais vrai compte comme juste ; un nom plus précis que celui des humains n'est compté ni juste ni faux.", "",
         f"## Contrôle : {len(ids)} photos, portes réglées sur une moitié et jugées sur l'autre", "", *tableau(a, b), "",
         "Portes des deux moitiés : " + " ; ".join(json.dumps(p) for p in choisies), "",
         f"## Examen : {len(ex)} photos jamais utilisées", "", *tableau(ea, eb), "",
         "Portes : " + json.dumps(portes), "",
         "Décision : **le nommeur est gardé.**" if garde else "Décision : **le nommeur n'est pas gardé.**", "", "## Les 16 photos du test", ""]
    for k, i in enumerate(E.SEIZE, 1):
        if i in ou:
            s.append(f"{k}. {raconter(*roeh.regarder(ouvrir(ou[i])))}")
    texte = "\n".join(s) + "\n"
    print(texte)
    if garde:
        shutil.copyfile(candidat, SORTIE)
    (RESULTATS / "bulletin_lecon12b.md").write_text(texte, encoding="utf-8")


if __name__ == "__main__":
    main()
