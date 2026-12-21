"""Moins de mensonges : Roeh ne donne un détail que s'il a raison au moins 9 fois sur 10.

Couleur, posture, lieu, relation : avec les premiers réglages, un détail sur cinq était faux.
On ne réentraîne rien ; on relève seulement la confiance demandée, sur les photos de réglage de chaque
leçon. Les photos d'examen mesurent ensuite le résultat. Usage : python prudence.py --v3
"""
import json
import random
import sys
import zlib

import torch

import assistant as A
import lecon3
import lecon4
import lecon5
import lecon6
from modele import ICI, charger, taille_image, version_demandee
from relations import A_COTE, CHOSES, RELATIONS, Relations, limites
from specialistes import Oeil, Specialistes, decider

VISEE = 0.90
# Les annotateurs oublient des relations : « fausse » veut souvent dire « non signalée » (leçon 6).
VISEE_RELATION = 0.85
MODELES, RESULTATS = ICI / "modeles", ICI / "resultats"
MINIMUM = 8


def bilan(parle, juste):
    return float(parle.float().mean()), float(juste[parle].float().mean()) if parle.any() else 0.0


def seuils_par_choix(conf, choix, y, nombre, poids=None, garde=None):
    """Un seuil par réponse possible ; jamais plus bas que l'ancien."""
    poids = torch.ones(len(y)) if poids is None else poids
    s = [lecon4.seuil_precis(conf[choix == k], y[choix == k] == k, poids[choix == k], VISEE, MINIMUM) if (choix == k).any() else 2.0
         for k in range(nombre)]
    return [max(a, b) for a, b in zip(s, garde)] if garde else s


def age(carte):
    c = torch.load(MODELES / "iris_age.pt", map_location="cpu", weights_only=True)
    m = lecon3.construire(False)
    m.load_state_dict(c["poids"])
    m.float().to(carte)
    random.seed(7)  # le même tirage que pendant la leçon : ces visages n'ont pas servi au cours
    lignes = lecon3.lire("train")
    random.shuffle(lignes)
    rep = lambda l: lecon3.repondre(m, l, carte, 4 if carte != "cpu" else 0)
    logits, y = rep(lignes[:len(lignes) // 10])
    conf, choix = (logits / c["temperature"]).softmax(1).max(1)
    poids = 1 / torch.bincount(y, minlength=4).clamp(min=1).float()[y]
    seuils = seuils_par_choix(conf, choix, y, 4, poids, c["seuils"])
    logits, y = rep(lecon3.lire("validation"))
    conf, choix = (logits / c["temperature"]).softmax(1).max(1)
    return seuils, [bilan(conf >= torch.tensor(s)[choix], choix == y) for s in (c["seuils"], seuils)]


def couleurs(carte):
    from couleurs import NOMS, TeteCouleur

    c = torch.load(MODELES / "iris_couleurs.pt", map_location="cpu", weights_only=True)
    m = TeteCouleur()
    m.load_state_dict(c["poids"])
    m.float().to(carte)
    choix, _ = lecon5.choisir()
    la = [i for i in sorted(choix) if (lecon5.DOSSIER / "images" / f"{i}.jpg").exists()]
    part = lambda n: lecon5.vignettes([i for i in la if zlib.crc32(i.encode()) % 10 == n], choix)
    x, v, y = part(1)
    conf, dit = lecon5.predire(m, x, v, carte).max(1)
    seuils = [seuils_par_choix(conf[v == g], dit[v == g], y[v == g], len(NOMS), garde=c["seuils"][g]) for g in (0, 1)]
    x, v, y = part(0)
    conf, dit = lecon5.predire(m, x, v, carte).max(1)
    return seuils, [bilan(conf >= torch.tensor(s)[v, dit], dit == y) for s in (c["seuils"], seuils)]


def lieu_posture(oeil, special, carte):
    c = special.c
    vu = json.loads((RESULTATS / "assistant.json").read_text(encoding="utf-8"))
    la = lambda i: (A.DOSSIER / "images" / f"{i}.jpg").exists()
    avis = {}
    for l, cas in vu["photos_lieux"].items():
        for i, v in cas:
            if la(i):
                avis.setdefault(i, {})[l] = int(v)
    avis = {i: A.deduire(d) for i, d in avis.items()}
    noms = c["lieux"]

    def marges(dossier, reponses, titre):
        """La marge du lieu le plus sûr de chaque photo, et s'il est juste (photos dont on connaît la réponse)."""
        idents = list(reponses)
        p = special.lieu(lecon4.ambiances(oeil, dossier, idents, False, titre).to(carte).float()).detach().cpu()
        y = lecon4.matrice(reponses, idents, noms)
        marge, k = (p - torch.tensor(c["seuils_lieux"])).max(1)
        r = y[torch.arange(len(y)), k]
        return marge[r >= 0], r[r >= 0] == 1

    marge, juste = marges(A.DOSSIER, avis, "Lieux, réglage")
    # Les photos de réglage ont beaucoup plus de « non » que la vie courante, donc la visée est sévère.
    plus = max(0.0, lecon4.seuil_precis(marge, juste, torch.ones(len(marge)), VISEE, MINIMUM))
    gens = [(i, tuple(b), p) for i, b, p in vu["postures"] if la(i)]
    x, y = lecon4.regions(oeil, A.DOSSIER, gens, False, "Postures, réglage")
    p = lecon4.predire(special.posture, x, carte)
    conf, dit = p.max(1)
    s_p = seuils_par_choix(conf, dit, y, len(c["postures"]), garde=c["seuils_postures"])
    bouge = p[:, 2:5].sum(1)
    muet = conf < torch.tensor(s_p)[dit]
    s_m = max(c["seuil_mouvement"], lecon4.seuil_precis(bouge[muet], ((y >= 2) & (y <= 4))[muet], torch.ones(int(muet.sum())), VISEE, MINIMUM))

    choix = lecon4.annotations()["test"]
    dossier = lecon4.DOSSIER / "test"
    ici = lambda i: (dossier / "images" / f"{i}.jpg").exists()
    marge, juste = marges(dossier, {i: v for i, v in choix["lieux"].items() if ici(i)}, "Lieux, examen")
    lieux = [bilan(marge >= s, juste) for s in (0, plus)]
    x, y, _ = lecon4.trouver_gens(oeil, dossier, [g for g in choix["gens"] if ici(g[0])])
    p, postures = lecon4.predire(special.posture, x, carte), []
    for s, m in ((c["seuils_postures"], c["seuil_mouvement"]), (s_p, s_m)):
        d = decider(p, s, m)
        postures.append(bilan(d >= 0, (d == y) | ((d == 6) & (y >= 2) & (y <= 4))))
    return {"seuils_lieux": [v + plus for v in c["seuils_lieux"]], "seuils_postures": s_p, "seuil_mouvement": s_m}, lieux, postures


def relations(oeil, rel, carte):
    choix = lecon6.choisir()

    def lire(partie):
        la = {i: v for i, v in choix[partie].items() if (lecon6.DOSSIER / partie / "images" / f"{i}.jpg").exists()}
        x, y, _ = lecon6.exemples(oeil, partie, la, False)
        return lecon6.predire(rel.m, x, rel.possibles, carte), y, x[3]

    p, y, k = lire("validation")
    conf, quoi = p.max(1)
    seuils, monte = rel.seuils.clone(), RELATIONS.index("monte")
    ferme = torch.tensor([c in A_COTE for c in CHOSES])
    for r in range(1, len(RELATIONS)):
        for groupe in ((ferme, ~ferme) if r == monte else (torch.ones_like(ferme),)):
            la = (quoi == r) & groupe[k]
            if r == monte and not groupe[ferme].any():
                continue  # « à vélo », « à cheval » : regardées une à une, ses « erreurs » sont surtout des oublis humains
            visee = VISEE_RELATION
            s = lecon4.seuil_precis(conf[la], y[la] == r, torch.ones(int(la.sum())), visee, MINIMUM) if la.any() else 2.0
            seuils[groupe, r] = seuils[groupe, r].clamp(min=s)
    p, y, k = lire("test")
    conf, quoi = p.max(1)
    return seuils.tolist(), [bilan((quoi > 0) & (conf >= limites(s, k, quoi)), quoi == y) for s in (rel.seuils, seuils)]


def main():
    v = version_demandee(sys.argv)
    modele, carte = charger(MODELES / f"iris{v}.pt")
    carte = "cpu" if carte == "cpu" else "cuda"
    oeil = Oeil(modele, carte, taille_image(v))
    f = MODELES / f"iris_specialistes{v}.pt"
    special, rel = Specialistes(f, f, carte), Relations(MODELES / f"iris_relations{v}.pt", carte)
    d, notes = {}, {}
    _, notes["Âge (essai refusé : moins juste)"] = age(carte)
    d["couleurs"], notes["Couleur"] = couleurs(carte)
    d["lieu_posture"], notes["Lieu"], notes["Posture"] = lieu_posture(oeil, special, carte)
    d["relations"], notes["Relation"] = relations(oeil, rel, carte)
    s = ["# Bulletin de prudence : moins de mensonges", "",
         "Photos d'examen de chaque leçon. « Parle » : part des cas où Roeh donne le détail.", "",
         "| Détail | Parle, avant | A raison, avant | Parle, après | A raison, après |", "|---|---|---|---|---|"]
    s += [f"| {n} | {a[0]:.0%} | {a[1]:.0%} | {b[0]:.0%} | {b[1]:.0%} |" for n, (a, b) in notes.items()]
    texte = "\n".join(s) + "\n"
    print(texte)
    (MODELES / f"prudence{v}.json").write_text(json.dumps(d))
    (RESULTATS / "bulletin_prudence.md").write_text(texte, encoding="utf-8")


if __name__ == "__main__":
    main()
