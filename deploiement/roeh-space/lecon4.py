"""Leçon 4 : où est-on, et que font les gens ?

Cours : étiquettes humaines d'Open Images (train), complétées par l'assistant
pour les lieux qu'il maîtrise. Réglage : validation. Examen : test, jamais vu.
Le complément de l'assistant n'est gardé que s'il améliore la note de réglage.
"""
import csv
import gc
import json
import math
import random
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np
import torch
from torch import nn

import assistant as A
from examen import telecharger
from lecon1 import reunir, telecharger_gros
from modele import ICI, charger, taille_image, version_demandee
from scene import iou
from noms import PERSONNES
from specialistes import Oeil, TeteLieu, TetePosture, decider, lecteur

DOSSIER = ICI / "donnees" / "lecon4"
RESULTATS = ICI / "resultats"
VERSION = version_demandee(sys.argv)
SORTIE = ICI / "modeles" / f"iris_specialistes{VERSION}.pt"
SOURCE = "https://storage.googleapis.com/openimages/"
PHOTOS = "https://open-images-dataset.s3.amazonaws.com/"
OUI, NON, GENS = 220, 60, 900            # cours, par étiquette
EN_PLUS = 8000                           # photos de la leçon 2, étiquetées par l'assistant seul
OUI_EX, NON_EX, GENS_EX = 60, 60, 80     # examen, par étiquette
# Prudence choisie sur la validation. Avec 1,5 % de fausses annonces par lieu (premier essai),
# trente lieux faisaient parler Roeh presque toujours, et à tort trois fois sur dix.
FAUSSES_ANNONCES, MARGE_LIEU = 0.005, 0.5
SEUILS_POSTURES = [0.8, 0.7, 2.0, 2.0, 0.93, 0.6]  # marcher et courir se confondent : voir « en mouvement »
SEUIL_MOUVEMENT = 0.8
JAMAIS = 99.0
VOIR = lecteur(VERSION)
POSTURES = list(A.POSTURES)


def codes():
    with open(A.DOSSIER / "classes.csv", encoding="utf-8", newline="") as f:
        return {r[0]: r[1] for r in csv.reader(f) if len(r) > 1 and r[1] in A.LIEUX}


def lire_lieux(fichier, code, oui, non, graine):
    """{photo: {lieu: 0 ou 1}} : toutes les réponses humaines connues pour les photos tirées."""
    avis = defaultdict(dict)
    with open(fichier, encoding="utf-8", newline="") as f:
        next(f)
        for ligne in f:
            r = ligne.rstrip("\r\n").split(",")
            lieu = code.get(r[2])
            if lieu:
                v = int(float(r[3]) > 0.5)
                # avis contraires sur la même photo : on ne garde aucun des deux
                avis[r[0]][lieu] = v if avis[r[0]].get(lieu, v) == v else None
    par = defaultdict(lambda: ([], []))
    for i, d in avis.items():
        for lieu, v in d.items():
            if v is not None:
                par[lieu][v].append(i)
    rng, choisies = random.Random(graine), set()
    for lieu in sorted(par, key=lambda x: len(par[x][1])):
        for liste, n in ((par[lieu][1], oui), (par[lieu][0], non)):
            manque = n - len(choisies & set(liste))
            reste = sorted(set(liste) - choisies)
            rng.shuffle(reste)
            choisies.update(reste[:max(0, manque)])
    return {i: A.deduire({l: v for l, v in avis[i].items() if v is not None}) for i in sorted(choisies)}


def lire_postures(fichier, maximum, graine):
    """[(photo, boîte, posture)], une seule posture par personne."""
    gens = defaultdict(set)
    with open(fichier, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["RelationshipLabel"] == "is" and r["LabelName1"] in A.PERSONNES and r["LabelName2"] in A.POSTURES:
                b = tuple(float(r[k]) for k in ("XMin1", "YMin1", "XMax1", "YMax1"))
                if (b[2] - b[0]) * (b[3] - b[1]) >= 0.01:
                    gens[(r["ImageID"], b)].add(r["LabelName2"])
    par = defaultdict(list)
    for qui, p in sorted(gens.items()):
        if len(p) == 1:
            par[next(iter(p))].append(qui)
    rng = random.Random(graine)
    return [(i, b, p) for p in POSTURES for i, b in rng.sample(par[p], min(maximum, len(par[p])))]


def annotations():
    """Le gros fichier de lieux est filtré puis effacé."""
    DOSSIER.mkdir(parents=True, exist_ok=True)
    memo = DOSSIER / "choix.json"
    if memo.exists():
        return json.loads(memo.read_text(encoding="utf-8"))
    code = codes()
    choix = {}
    for partie, (o, n, g) in (("test", (OUI_EX, NON_EX, GENS_EX)), ("train", (OUI, NON, GENS))):
        lieux, gens = DOSSIER / f"lieux_{partie}.csv", DOSSIER / f"gens_{partie}.csv"
        for url, f in ((f"v7/oidv7-{partie}-annotations-human-imagelabels.csv", lieux),
                       (f"v6/oidv6-{partie}-annotations-vrd.csv", gens)):
            if not f.exists():
                telecharger_gros(SOURCE + url, f)
        print(f"Lecture des annotations ({partie})...")
        choix[partie] = {"lieux": lire_lieux(lieux, code, o, n, 7), "gens": lire_postures(gens, g, 7)}
        lieux.unlink()
        gens.unlink()
    memo.write_text(json.dumps(choix), encoding="utf-8")
    return choix


def images(dossier, i):
    return cv2.imdecode(np.fromfile(dossier / "images" / f"{i}.jpg", dtype=np.uint8), cv2.IMREAD_COLOR)


def ambiances(oeil, dossier, idents, miroir, titre):
    """Une ligne par photo (et une par photo retournée, pour le cours)."""
    sortie = []
    for n, i in enumerate(idents, 1):
        im = images(dossier, i)
        for vue in ([im, cv2.flip(im, 1)] if miroir else [im]):
            oeil.regarder(vue)
            sortie.append(oeil.ambiance().half().cpu())
        if n % 100 == 0 or n == len(idents):
            print(f"\r{titre} : {n}/{len(idents)}", end="", flush=True)
    print()
    return torch.stack(sortie)


def regions(oeil, dossier, gens, miroir, titre):
    par = defaultdict(list)
    for i, b, p in gens:
        par[i].append((b, POSTURES.index(p)))
    x, y = [], []
    for n, (i, liste) in enumerate(par.items(), 1):
        im = images(dossier, i)
        h, l = im.shape[:2]
        for tourne in ((False, True) if miroir else (False,)):
            boites = [((1 - b[2] if tourne else b[0]) * l, b[1] * h, (1 - b[0] if tourne else b[2]) * l, b[3] * h)
                      for b, _ in liste]
            if miroir:  # en vrai, les boîtes de Roeh ne sont pas parfaites
                boites = [tuple(v + random.gauss(0, 0.04) * t for v, t in
                                zip(b, (b[2] - b[0], b[3] - b[1]) * 2)) for b in boites]
            oeil.regarder(cv2.flip(im, 1) if tourne else im)
            x.append(oeil.regions(boites).half().cpu())
            y += [p for _, p in liste]
        if n % 100 == 0 or n == len(par):
            print(f"\r{titre} : {n}/{len(par)}", end="", flush=True)
    print()
    return torch.cat(x), torch.tensor(y)


def platt(cas):
    """Traduit un score de l'assistant en probabilité, d'après ses réponses à l'examen."""
    n, v = (torch.tensor(t, dtype=torch.float32) for t in zip(*cas))
    m, s = n.mean(), n.std().clamp(min=1e-3)
    a, b = torch.ones(1, requires_grad=True), torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([a, b], max_iter=60)

    def pas():
        opt.zero_grad()
        l = nn.functional.binary_cross_entropy_with_logits(a * (n - m) / s + b, v) + 0.01 * (a ** 2).sum()
        l.backward()
        return l
    opt.step(pas)
    pente, base = float(a.detach() / s), float((b - a * m / s).detach())
    return lambda x: 1 / (1 + math.exp(-max(-30, min(30, pente * x + base))))


def avis_assistant(noms, chemins):
    """Probabilités de l'assistant pour les lieux qui lui ont été confiés, ou rien."""
    vu = json.loads((RESULTATS / "assistant.json").read_text(encoding="utf-8"))["lieux"]
    confies = []
    for l in noms:
        if l in vu:
            auc, justesse = A.juger_lieu([(n, bool(v)) for n, v in vu[l]])
            if auc >= A.AUC_MIN and justesse >= A.JUSTESSE_MIN:
                confies.append(l)
    idents = [c.name for c in chemins]
    sortie = torch.full((len(chemins), len(noms)), -1.0)
    if not confies:
        return sortie, confies
    memo = DOSSIER / "assistant.pt"
    if memo.exists() and (ancien := torch.load(memo, weights_only=True))["idents"] == idents:
        notes = ancien["notes"]
    else:
        from PIL import Image

        notes = torch.tensor(A.par_lots(
            A.Assistant(), chemins, lambda c: Image.open(c).convert("RGB"),
            [f"This is a photo of {A.LIEUX[l][0]}." for l in confies], "Relecture par l'assistant"))
        torch.save({"idents": idents, "notes": notes}, memo)
        gc.collect()
        torch.cuda.empty_cache()
    for k, l in enumerate(confies):
        p = platt(vu[l])
        sortie[:, noms.index(l)] = torch.tensor([p(float(x)) for x in notes[:, k]])
    return sortie, confies


def matrice(avis, idents, noms):
    """1 oui, 0 non, -1 inconnu."""
    return torch.tensor([[float(avis[i].get(l, -1)) for l in noms] for i in idents])


def precision_moyenne(p, v):
    """Mesure habituelle d'un classement : 1 si tous les oui sont avant les non."""
    v = v[p.argsort(descending=True)]
    return float((v.cumsum(0) / torch.arange(1, len(v) + 1) * v).sum() / v.sum())


def noter_lieux(p, cible):
    return [precision_moyenne(p[c >= 0, k], c[c >= 0]) if (c == 1).sum() >= 5 and (c == 0).sum() >= 5 else None
            for k, c in enumerate(cible.T)]


def moyenne(l):
    l = [x for x in l if x is not None]
    return sum(l) / max(1, len(l))


def entrainer_lieu(x, y, poids, xv, yv, carte, graines=3, epoques=40):
    """Cible y entre 0 et 1, poids nul quand on ne sait pas. Garde la meilleure époque au réglage."""
    meilleur = (-1, None)
    x, y, poids = x.to(carte), y.to(carte), poids.to(carte)
    for g in range(graines):
        torch.manual_seed(g)
        m = TeteLieu(x.shape[1], y.shape[1]).to(carte)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.05)
        rythme = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epoques)
        for _ in range(epoques):
            m.train()
            for lot in torch.randperm(len(x), device=carte).split(256):
                l = nn.functional.binary_cross_entropy_with_logits(m(x[lot].float()), y[lot], reduction="none")
                opt.zero_grad()
                ((l * poids[lot]).sum() / poids[lot].sum().clamp(min=1)).backward()
                opt.step()
            rythme.step()
            m.eval()
            with torch.no_grad():
                note = moyenne(noter_lieux(m(xv.to(carte).float()).sigmoid().cpu(), yv))
            if note > meilleur[0]:
                meilleur = (note, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()})
    return meilleur


def noter_postures(p, y):
    return moyenne([float((p[y == k].argmax(1) == k).float().mean()) if (y == k).any() else None
                    for k in range(len(POSTURES))])


def entrainer_posture(x, y, xv, yv, carte, epoques=25):
    compte = Counter(y.tolist())
    w = torch.tensor([(max(compte.values()) / compte[k]) ** 0.5 if compte[k] else 0.0
                      for k in range(len(POSTURES))], device=carte)
    meilleur = (-1, None)
    for g in range(2):
        torch.manual_seed(g)
        m = TetePosture(x.shape[1], len(POSTURES)).to(carte)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.05)
        rythme = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epoques)
        for e in range(epoques):
            m.train()
            for lot in torch.randperm(len(x)).split(128):
                if len(lot) < 8:
                    continue
                l = nn.functional.cross_entropy(m(x[lot].to(carte).float()), y[lot].to(carte), weight=w, label_smoothing=0.05)
                opt.zero_grad()
                l.backward()
                opt.step()
            rythme.step()
            note = noter_postures(predire(m, xv, carte), yv)
            if note > meilleur[0]:
                meilleur = (note, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()})
    return meilleur


@torch.no_grad()
def predire(m, x, carte):
    m.eval()
    return torch.cat([m(l.to(carte).float()).softmax(1).cpu() for l in x.split(256)])


def seuil_precis(scores, justes, poids, visee, minimum=10):
    """La plus petite confiance qui garde la précision visée. 2.0 = se taire toujours."""
    ordre = scores.argsort(descending=True)
    j, w = justes[ordre].float() * poids[ordre], poids[ordre]
    bons = (j.cumsum(0) / w.cumsum(0) >= visee).nonzero().flatten()
    bons = bons[bons >= minimum - 1]
    return float(scores[ordre][int(bons[-1])]) if len(bons) else 2.0


def regler_lieux(p, cible):
    """Un seuil par lieu, sur les scores bruts."""
    seuils = []
    for k, c in enumerate(cible.T):
        oui, non = p[c == 1, k], p[c == 0, k]
        seuils.append(float(non.quantile(1 - FAUSSES_ANNONCES)) + MARGE_LIEU if len(oui) >= 10 and len(non) >= 50 else JAMAIS)
    return seuils


def trouver_gens(oeil, dossier, gens):
    """Examen en conditions réelles : Roeh doit d'abord voir la personne elle-même."""
    par = defaultdict(list)
    for i, b, p in gens:
        par[i].append((b, POSTURES.index(p)))
    x, y, rates = [], [], Counter()
    for i, liste in par.items():
        im = images(dossier, i)
        h, l = im.shape[:2]
        vus = [v for v in VOIR(oeil, im) if v.classe in PERSONNES]
        for b, k in liste:
            cadre = (b[0] * l, b[1] * h, b[2] * l, b[3] * h)
            v = max(vus, key=lambda v: iou(v.boite, cadre), default=None)
            if v is None or iou(v.boite, cadre) < 0.5:
                rates[k] += 1
            else:
                x.append(oeil.regions([v.boite]).half().cpu())
                y.append(k)
    return torch.cat(x), torch.tensor(y), rates


def bulletin(noms, pl, cl, seuils, pp, yp, rates, notes):
    pc = lambda x: f"{x:.0%}"
    s = ["# Bulletin de la leçon 4 : lieu et posture", "",
         "Photos Open Images de la partie « test », jamais vues. Réponses de référence : humains.", "",
         f"Assistant utile ? Note de réglage des lieux sans lui : {notes['sans']:.1%} ; avec lui : "
         f"{notes['avec']:.1%}. Version gardée : **{notes['choix']}**.", "",
         "## Lieux", "",
         "Le classement vaut 100 % si toutes les bonnes photos passent devant les mauvaises. "
         "« Trouve » : part des photos de ce lieu où Roeh l'annonce. « Fausses annonces » : part des autres photos "
         "où elle l'annonce à tort. Une partie des « non » est déduite (une plage n'est pas une cuisine).", "",
         "| Lieu | Photos oui / non | Classement | Trouve | Fausses annonces |", "|---|---|---|---|---|"]
    for k, l in enumerate(noms):
        su = cl[:, k] >= 0
        v, dit = cl[su, k] == 1, pl[su, k] >= seuils[k]
        if v.sum() < 5 or (~v).sum() < 5:
            s.append(f"| {A.LIEUX[l][1]} | {int(v.sum())} / {int((~v).sum())} | trop peu d'exemples | | |")
            continue
        rappel, faux = float(dit[v].float().mean()), float(dit[~v].float().mean())
        s.append(f"| {A.LIEUX[l][1]} | {int(v.sum())} / {int((~v).sum())} | "
                 f"{pc(precision_moyenne(pl[su, k], v.float()))} | {pc(rappel)} | {faux:.1%} |")
    marge = pl - torch.tensor(seuils)
    dits = marge.max(1)
    su = [float(cl[n, k]) for n, k in enumerate(dits.indices.tolist()) if dits.values[n] >= 0 and cl[n, k] >= 0]
    s += ["", f"Roeh n'annonce que son lieu le plus sûr. Elle en annonce un sur {pc(float((dits.values >= 0).float().mean()))} "
          f"des photos ; quand la réponse est connue, elle a raison {pc(sum(su) / max(1, len(su)))} du temps ({len(su)} cas)."]
    s += ["", f"**Classement moyen : {pc(moyenne(noter_lieux(pl, cl)))}**", "", "## Postures", "",
          "| En réalité | " + " | ".join(A.POSTURES[p][1] for p in POSTURES) + " | en mouvement | se tait | personne non vue |",
          "|---" * (len(POSTURES) + 4) + "|"]
    choix = decider(pp, SEUILS_POSTURES, SEUIL_MOUVEMENT)
    parle = choix >= 0
    for k, p in enumerate(POSTURES):
        la = yp == k
        n = int(la.sum()) + rates[k]
        if n:
            s.append(f"| {A.POSTURES[p][1]} ({n}) | " + " | ".join(pc(int((la & parle & (choix == q)).sum()) / n)
                     for q in range(len(POSTURES) + 1)) + f" | {pc(int((la & ~parle).sum()) / n)} | {pc(rates[k] / n)} |")
    juste = (choix == yp) | ((choix == 6) & (yp >= 2) & (yp <= 4))
    s += ["", f"- Si elle répondait toujours : {pc(noter_postures(pp, yp))} (moyenne des postures, hasard {pc(1 / len(POSTURES))})",
          f"- Quand elle parle, elle a raison : {pc(int(juste.sum()) / max(1, int(parle.sum())))}"]
    return "\n".join(s) + "\n"


def main():
    choix = annotations()
    for partie in ("test", "train"):
        c = choix[partie]
        (DOSSIER / partie).mkdir(exist_ok=True)
        voulues = sorted(set(c["lieux"]) | {i for i, _, _ in c["gens"]})
        # les photos de cours vont dans le dossier principal, celles d'examen à part
        dossier = DOSSIER if partie == "train" else DOSSIER / partie
        # Open Images n'héberge pas toutes les photos dont il donne les lieux : on retient les absentes.
        memo = dossier / "absentes.json"
        absentes = set(json.loads(memo.read_text())) if memo.exists() else set()
        la = set(reunir([i for i in voulues if i not in absentes], dossier, f"{PHOTOS}{partie}/", minimum=0.6))
        memo.write_text(json.dumps(sorted(set(voulues) - la)))
        c["lieux"] = {i: v for i, v in c["lieux"].items() if i in la}
        c["gens"] = [g for g in c["gens"] if g[0] in la]
    noms = [l for l in A.LIEUX if sum(v.get(l) == 1 for v in choix["train"]["lieux"].values()) >= 50
            and sum(v.get(l) == 0 for v in choix["train"]["lieux"].values()) >= 30]
    print("Lieux au programme :", ", ".join(noms))
    print("Postures :", {A.POSTURES[p][1]: n for p, n in Counter(g[2] for g in choix["train"]["gens"]).items()})

    random.seed(7)
    idents = list(choix["train"]["lieux"])
    ailleurs = ICI / "donnees" / "lecon2"
    plus = sorted(p.stem for p in (ailleurs / "images").glob("*.jpg"))
    plus = random.sample(plus, min(EN_PLUS, len(plus)))
    souple, confies = avis_assistant(noms, [DOSSIER / "images" / f"{i}.jpg" for i in idents] +
                                     [ailleurs / "images" / f"{i}.jpg" for i in plus])
    if not confies:
        plus, souple = [], souple[:len(idents)]
    print(f"Lieux confiés à l'assistant : {len(confies)}. Photos en plus : {len(plus)}")
    modele, carte = charger(ICI / "modeles" / f"iris{VERSION or '_v1'}.pt")
    oeil = Oeil(modele, carte, taille_image(VERSION))

    # Réglage : photos de validation, déjà réunies pour l'examen de l'assistant
    vu = json.loads((RESULTATS / "assistant.json").read_text(encoding="utf-8"))
    avis_v = defaultdict(dict)
    for l, cas in vu["photos_lieux"].items():
        for i, v in cas:
            if (A.DOSSIER / "images" / f"{i}.jpg").exists():
                avis_v[i][l] = int(v)
    avis_v = {i: A.deduire(d) for i, d in avis_v.items()}
    iv = sorted(avis_v)
    gens_v = [(i, tuple(b), p) for i, b, p in vu["postures"] if (A.DOSSIER / "images" / f"{i}.jpg").exists()]
    xv, yv = ambiances(oeil, A.DOSSIER, iv, False, "Lieux, réglage"), matrice(avis_v, iv, noms)
    x = ambiances(oeil, DOSSIER, idents, True, "Lieux, cours")
    dur = matrice(choix["train"]["lieux"], idents, noms)
    if plus:
        x = torch.cat([x, ambiances(oeil, ailleurs, plus, True, "Lieux, photos en plus")])
        dur = torch.cat([dur, torch.full((len(plus), len(noms)), -1.0)])
    essais = {}
    for nom in ("sans", "avec"):
        y, w = dur.clamp(min=0), (dur >= 0).float()
        if nom == "avec":
            trou = (dur < 0) & (souple >= 0)
            y, w = torch.where(trou, souple, y), torch.where(trou, torch.tensor(0.3), w)
        essais[nom] = entrainer_lieu(x, y.repeat_interleave(2, 0), w.repeat_interleave(2, 0), xv, yv, carte) \
            if nom == "sans" or confies else (-1, None)
        print(f"Lieux, {nom} l'assistant : {essais[nom][0]:.1%}")
    garde = max(essais, key=lambda n: essais[n][0])
    lieu = TeteLieu(x.shape[1], len(noms)).to(carte)
    lieu.load_state_dict(essais[garde][1])
    lieu.eval()
    score = lambda z: lieu(z.to(carte).float()).detach().cpu()
    seuils_l = regler_lieux(score(xv), yv)

    pxv, pyv = regions(oeil, A.DOSSIER, gens_v, False, "Postures, réglage")
    px, py = regions(oeil, DOSSIER, choix["train"]["gens"], True, "Postures, cours")
    note_p, poids_p = entrainer_posture(px, py, pxv, pyv, carte)
    print(f"Postures, réglage : {note_p:.1%}")
    posture = TetePosture(px.shape[1], len(POSTURES)).to(carte)
    posture.load_state_dict(poids_p)

    torch.save({"lieux": noms, "postures": POSTURES, "entree_lieu": x.shape[1], "entree_posture": px.shape[1],
                "lieu": {k: v.half() if v.is_floating_point() else v for k, v in essais[garde][1].items()},
                "posture": {k: v.half() if v.is_floating_point() else v for k, v in poids_p.items()},
                "seuils_lieux": seuils_l, "seuils_postures": SEUILS_POSTURES, "seuil_mouvement": SEUIL_MOUVEMENT}, SORTIE)

    it = list(choix["test"]["lieux"])
    xt, yt = ambiances(oeil, DOSSIER / "test", it, False, "Lieux, examen"), matrice(choix["test"]["lieux"], it, noms)
    xg, yg, rates = trouver_gens(oeil, DOSSIER / "test", choix["test"]["gens"])
    texte = bulletin(noms, score(xt), yt, seuils_l, predire(posture, xg, carte), yg, rates,
                     {"sans": essais["sans"][0], "avec": max(0, essais["avec"][0]), "choix": f"{garde} l'assistant"})
    print(texte)
    (RESULTATS / f"bulletin_lecon4{VERSION}.md").write_text(texte, encoding="utf-8")
    print("Enregistré :", SORTIE, f"({SORTIE.stat().st_size / 1e6:.1f} Mo)")


if __name__ == "__main__":
    sys.exit(main())
