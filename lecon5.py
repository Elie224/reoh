"""Leçon 5 : les couleurs des vêtements, des objets et des animaux.

Réponses humaines de Visual Genome (CC BY 4.0). Les photos sont séparées en trois
groupes sans mélange : cours, réglage, examen.
"""
import json
import random
import sys
import zipfile
import zlib
from collections import Counter, defaultdict

import cv2
import numpy as np
import torch
from torch import nn

from couleurs import COULEURS, NOMS, TeteCouleur, torse, zone
from lecon1 import recuperer, reunir, telecharger_gros
from modele import ICI

DOSSIER = ICI / "donnees" / "lecon5"
SORTIE = ICI / "modeles" / "iris_couleurs.pt"
BASE = "https://homes.cs.washington.edu/~ranjay/visualgenome/data/dataset/"
PHOTOS = "https://cs.stanford.edu/people/rak248/"
SECOURS = "http://images.cocodataset.org/train2017/"  # une partie des photos y existe aussi
MAX_PHOTOS = 9000
PRECISION = 0.85

GENS = {"man", "woman", "person", "boy", "girl", "lady", "guy", "child", "player", "skier", "surfer"}
HAUTS = {"shirt", "t-shirt", "tshirt", "jacket", "coat", "dress", "sweater", "top", "blouse", "hoodie", "jersey", "suit"}
OBJETS = set("""car truck bus van train motorcycle bicycle bike boat airplane plane chair couch sofa bench table bed
umbrella vase bowl plate cup mug bottle suitcase backpack bag handbag purse kite surfboard skateboard book clock lamp
refrigerator oven toilet sink door curtain pillow towel box dog cat horse cow sheep bear bird flower apple banana
hat helmet ball laptop phone skis snowboard fire_hydrant teddy_bear stop_sign""".replace("_", " ").split()) | {
    "fire hydrant", "teddy bear", "stop sign"}
SYNONYMES = {"grey": "gray", "silver": "gray", "dark blue": "blue", "light blue": "blue", "navy": "blue",
             "navy blue": "blue", "dark green": "green", "light green": "green", "blonde": None}


def couleur_unique(attributs):
    """Une seule couleur annoncée, sinon rien : « rouge et blanc » n'a pas une bonne réponse."""
    vues = set()
    for a in attributs or []:
        a = a.lower().strip()
        a = SYNONYMES.get(a, a)
        if a in COULEURS:
            vues.add(a)
        elif a and any(c in a.split() for c in COULEURS):
            return None  # « red and white », « brown striped »...
        elif a in ("multicolored", "multi-colored", "colorful", "striped", "plaid", "checkered"):
            return None
    return next(iter(vues)) if len(vues) == 1 else None


def contient(g, p):
    """Part du vêtement g située dans la personne p."""
    l = min(g[2], p[2]) - max(g[0], p[0])
    h = min(g[3], p[3]) - max(g[1], p[1])
    return max(0, l) * max(0, h) / max(1, (g[2] - g[0]) * (g[3] - g[1]))


def exemples_photo(objets):
    """[(boîte, est une personne, couleur)] pour une photo."""
    tous = [((o["x"], o["y"], o["x"] + o["w"], o["y"] + o["h"]), {n.lower().strip() for n in o["names"]},
             couleur_unique(o.get("attributes")), bool(o.get("attributes"))) for o in objets]
    sortie = [(b, False, c) for b, noms, c, _ in tous if c and noms & OBJETS]
    hauts = [(b, c) for b, noms, c, _ in tous if noms & HAUTS]
    gens = [b for b, noms, _, _ in tous if noms & GENS]
    for p in gens:
        siens = [(b, c) for b, c in hauts if contient(b, p) > 0.8]
        autres = [q for q in gens if q != p and any(contient(b, q) > 0.8 for b, _ in siens)]
        if len(siens) == 1 and siens[0][1] and not autres:  # on est sûr de qui porte quoi
            sortie.append((p, True, siens[0][1]))
    return sortie


def choisir():
    """(choix, adresse des photos)"""
    memo = DOSSIER / "choix.json"
    if memo.exists():
        d = json.loads(memo.read_text())
        return d["choix"], d["source"]
    for d in ("VG_100K", "VG_100K_2"):
        (DOSSIER / "images" / d).mkdir(parents=True, exist_ok=True)
    source = PHOTOS if recuperer("VG_100K_2/1", DOSSIER, PHOTOS) else SECOURS
    print("Photos prises chez", "Visual Genome" if source == PHOTOS else "COCO (Visual Genome ne répond pas)")
    for nom in ("image_data", "attributes"):
        if not (DOSSIER / f"{nom}.zip").exists():
            telecharger_gros(f"{BASE}{nom}.json.zip", DOSSIER / f"{nom}.zip")
    lire = lambda nom: json.load(zipfile.ZipFile(DOSSIER / f"{nom}.zip").open(f"{nom}.json"))
    nom = lambda d: d["url"].replace(PHOTOS, "").rsplit(".", 1)[0] if source == PHOTOS else f"{d['coco_id']:012d}"
    fiche = {d["image_id"]: (nom(d), d["width"], d["height"])
             for d in lire("image_data") if source == PHOTOS or d.get("coco_id")}
    print("Lecture des couleurs (quelques minutes)...")
    par = {}
    for d in lire("attributes"):
        if d["image_id"] not in fiche:
            continue
        chemin, l, h = fiche[d["image_id"]]
        ex = [([b[0] / l, b[1] / h, b[2] / l, b[3] / h], p, c) for b, p, c in exemples_photo(d["attributes"])
              if (b[2] - b[0]) * (b[3] - b[1]) >= 0.004 * l * h]
        if ex:
            par[chemin] = ex
    # Les couleurs rares d'abord, jusqu'au nombre de photos voulu.
    rng, compte, choix = random.Random(7), Counter(), {}
    total = Counter((p, c) for ex in par.values() for _, p, c in ex)
    ordre = sorted(par)
    rng.shuffle(ordre)
    ordre.sort(key=lambda i: min(total[(p, c)] for _, p, c in par[i]) // 500)
    for i in ordre:
        if len(choix) >= MAX_PHOTOS:
            break
        if any(compte[(p, c)] < 1200 for _, p, c in par[i]):
            choix[i] = par[i]
            compte.update((p, c) for _, p, c in par[i])
    memo.write_text(json.dumps({"choix": choix, "source": source}))
    for nom in ("image_data", "attributes"):
        (DOSSIER / f"{nom}.zip").unlink()
    return choix, source


def vignettes(idents, choix):
    x, v, y = [], [], []
    for n, i in enumerate(idents, 1):
        im = cv2.imdecode(np.fromfile(DOSSIER / "images" / f"{i}.jpg", dtype=np.uint8), cv2.IMREAD_COLOR)
        h, l = im.shape[:2]
        for b, personne, c in choix[i]:
            b = (b[0] * l, b[1] * h, b[2] * l, b[3] * h)
            z = zone(im, torse(b) if personne else b)
            if z is not None:
                x.append(z)
                v.append(int(personne))
                y.append(NOMS.index(c))
        if n % 200 == 0 or n == len(idents):
            print(f"\rVignettes : {n}/{len(idents)}", end="", flush=True)
    print()
    return torch.from_numpy(np.stack(x)), torch.tensor(v), torch.tensor(y)


def varier(x):
    """Recadrage, miroir et lumière. Jamais la teinte : ce serait changer la bonne réponse."""
    d = int(torch.randint(0, 9, (1,)))
    a, b = int(torch.randint(0, d + 1, (1,))), int(torch.randint(0, d + 1, (1,)))
    x = x[:, :, a:x.shape[2] - d + a, b:x.shape[3] - d + b]
    if torch.rand(1) < 0.5:
        x = x.flip(3)
    lumiere = 1 + (torch.rand(len(x), 1, 1, 1, device=x.device) - 0.5) * 0.4
    return (x.float() * lumiere).clamp(0, 255)


@torch.no_grad()
def predire(m, x, v, carte):
    m.eval()
    return torch.cat([m(a.to(carte), b.to(carte)).softmax(1).cpu() for a, b in zip(x.split(512), v.split(512))])


def equilibre(p, y):
    vus = [k for k in range(len(NOMS)) if (y == k).any()]
    return sum(float((p[y == k].argmax(1) == k).float().mean()) for k in vus) / len(vus)


def entrainer(cours, reglage, carte, epoques=30):
    x, v, y = cours
    compte = Counter(y.tolist())
    w = torch.tensor([(max(compte.values()) / max(1, compte[k])) ** 0.4 for k in range(len(NOMS))], device=carte)
    meilleur = (-1, None)
    for graine in range(2):
        torch.manual_seed(graine)
        m = TeteCouleur().to(carte)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=0.05)
        rythme = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epoques)
        for e in range(epoques):
            m.train()
            for lot in torch.randperm(len(x)).split(128):
                if len(lot) < 8:
                    continue
                l = nn.functional.cross_entropy(m(varier(x[lot].to(carte)), v[lot].to(carte)), y[lot].to(carte),
                                                weight=w, label_smoothing=0.05)
                opt.zero_grad()
                l.backward()
                opt.step()
            rythme.step()
            note = equilibre(predire(m, *reglage[:2], carte), reglage[2])
            print(f"\rEssai {graine + 1}, époque {e + 1}/{epoques} : {note:.1%}", end="", flush=True)
            if note > meilleur[0]:
                meilleur = (note, {k: t.detach().cpu().clone() for k, t in m.state_dict().items()})
        print()
    m.load_state_dict(meilleur[1])
    return m, meilleur[0]


def regler(p, v, y):
    """Un seuil par couleur, séparément pour les objets et les vêtements."""
    from lecon4 import seuil_precis

    conf, choix = p.max(1)
    return [[seuil_precis(conf[s], y[s] == k, torch.ones(int(s.sum())), PRECISION) if s.any() else 2.0
             for k in range(len(NOMS)) for s in [(choix == k) & (v == genre)]] for genre in (0, 1)]


def bulletin(p, v, y, seuils):
    pc = lambda a, b: f"{int(a) / int(b):.0%}" if int(b) else "-"
    conf, choix = p.max(1)
    parle = conf >= torch.tensor(seuils)[v, choix]
    juste = choix == y
    s = ["# Bulletin de la leçon 5 : les couleurs", "",
         f"{len(y)} zones sur des photos jamais vues. Réponses de référence : humains (Visual Genome).", "",
         "| Matière | Zones | Si elle répondait toujours | Accepte de répondre | A raison quand elle répond |",
         "|---|---|---|---|---|"]
    for genre, nom in ((1, "Vêtements"), (0, "Objets et animaux")):
        la = v == genre
        s.append(f"| {nom} | {int(la.sum())} | {pc((juste & la).sum(), la.sum())} | {pc((parle & la).sum(), la.sum())} "
                 f"| {pc((juste & parle & la).sum(), (parle & la).sum())} |")
    s += ["", "| Couleur | Zones | Reconnue | Se tait | Confondue surtout avec |", "|---|---|---|---|---|"]
    for k, n in enumerate(NOMS):
        la = y == k
        faux = Counter(choix[la & parle & ~juste].tolist()).most_common(1)
        s.append(f"| {COULEURS[n][0]} | {int(la.sum())} | {pc((la & parle & juste).sum(), la.sum())} | "
                 f"{pc((la & ~parle).sum(), la.sum())} | {COULEURS[NOMS[faux[0][0]]][0] if faux else '-'} |")
    s += ["", "Les annotateurs eux-mêmes ne sont pas toujours d'accord (gris ou bleu, marron ou noir)."]
    return "\n".join(s) + "\n"


def main():
    choix, source = choisir()
    bonnes = sorted(reunir(choix, DOSSIER, source, minimum=0.5))
    groupes = defaultdict(list)
    for i in bonnes:
        n = zlib.crc32(i.encode()) % 10
        groupes["examen" if n == 0 else "reglage" if n == 1 else "cours"].append(i)
    cours, reglage, examen = (vignettes(groupes[g], choix) for g in ("cours", "reglage", "examen"))
    print("Zones de cours :", {COULEURS[NOMS[k]][0]: n for k, n in Counter(cours[2].tolist()).most_common()})
    carte = "cuda" if torch.cuda.is_available() else "cpu"
    m, note = entrainer(cours, reglage, carte)
    print(f"Réglage : {note:.1%}")
    seuils = regler(predire(m, *reglage[:2], carte), *reglage[1:])
    torch.save({"poids": {k: t.detach().cpu() for k, t in m.state_dict().items()}, "seuils": seuils}, SORTIE)
    texte = bulletin(predire(m, *examen[:2], carte), *examen[1:], seuils)
    print(texte)
    (ICI / "resultats" / "bulletin_lecon5.md").write_text(texte, encoding="utf-8")
    print("Enregistré :", SORTIE, f"({SORTIE.stat().st_size / 1e6:.1f} Mo)")


if __name__ == "__main__":
    sys.exit(main())
