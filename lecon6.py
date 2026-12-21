"""Leçon 6 : les relations. « Une femme tient un chien », « un homme à vélo ».

Réponses humaines d'Open Images. Cours : train. Réglage : validation. Examen : test.
L'œil n'est pas modifié.
"""
import csv
import json
import random
import sys
from collections import Counter, defaultdict

import torch
from torch import nn

import assistant as A
from lecon1 import reunir, telecharger_gros
from lecon4 import images, seuil_precis
from modele import ICI, charger, taille_image, version_demandee
from noms import PERSONNES
from relations import A_COTE, CHOSES, RELATIONS, TeteRelation, dire, formes, interdire, limites, proches, reunion, traduire
from scene import iou
from specialistes import Oeil, lecteur

DOSSIER = ICI / "donnees" / "lecon6"
VERSION = version_demandee(sys.argv)
SORTIE = ICI / "modeles" / f"iris_relations{VERSION}.pt"
SOURCE = "https://storage.googleapis.com/openimages/v6/oidv6-{}-annotations-vrd.csv"
PHOTOS = "https://open-images-dataset.s3.amazonaws.com/{}/"
PAR_COUPLE = {"train": 220, "validation": 40, "test": 40}  # photos par couple relation + objet
MAX_PHOTOS = {"train": 6500, "validation": 1000, "test": 1200}
VOIR = lecteur(VERSION)
PRECISION, EXEMPLES_MIN = 0.80, 60
# « à vélo », « à moto »... : sur les photos de réglage, la plupart des « erreurs » étaient des oublis des annotateurs
# (43 cas regardés un par un). À côté d'une voiture, en revanche, Roeh se trompe vraiment : elle reste prudente.
PRECISION_MONTE, MONTE_MIN = 0.60, 0.55


def lire(partie):
    """{photo: [(boîte personne, classe objet, boîte objet, relation)]}"""
    fichier = DOSSIER / f"{partie}.csv"
    if not fichier.exists():
        telecharger_gros(SOURCE.format(partie), fichier)
    with open(A.DOSSIER / "classes.csv", encoding="utf-8", newline="") as f:
        code = {r[0]: r[1] for r in csv.reader(f) if len(r) > 1 and (r[1] in PERSONNES or r[1] in CHOSES)}
    par = defaultdict(set)
    with open(fichier, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            a, b = code.get(r["LabelName1"]), code.get(r["LabelName2"])
            if a in PERSONNES and b in CHOSES and (rel := traduire(r["RelationshipLabel"], b)):
                boites = [tuple(round(float(r[k + str(n)]), 4) for k in ("XMin", "YMin", "XMax", "YMax")) for n in (1, 2)]
                par[r["ImageID"]].add((boites[0], b, boites[1], rel))
    return {i: sorted(v) for i, v in par.items()}


def choisir():
    memo = DOSSIER / "choix.json"
    if memo.exists():
        return json.loads(memo.read_text())
    DOSSIER.mkdir(parents=True, exist_ok=True)
    choix = {}
    for partie, n in PAR_COUPLE.items():
        par = lire(partie)
        couples = defaultdict(list)
        for i, l in par.items():
            for couple in {(rel, b) for _, b, _, rel in l}:
                couples[couple].append(i)
        rng, garde = random.Random(7), {}
        for couple in sorted(couples, key=lambda c: (len(couples[c]), c)):  # les rares d'abord
            for i in rng.sample(sorted(couples[couple]), min(n, len(couples[couple]))):
                if len(garde) < MAX_PHOTOS[partie]:
                    garde[i] = par[i]
        choix[partie] = garde
        print(partie, len(garde), Counter(x[3] for l in garde.values() for x in l).most_common())
    memo.write_text(json.dumps(choix))
    for partie in PAR_COUPLE:
        (DOSSIER / f"{partie}.csv").unlink()
    return choix


def exemples(oeil, partie, choix, cours):
    """Zones et réponses. Les « rien » viennent des couples que les humains n'ont pas reliés."""
    zones, masques, mesures, choses, reponses = [], [], [], [], []
    attendues = Counter()
    for n, (i, liens) in enumerate(choix.items(), 1):
        im = images(DOSSIER / partie, i)
        h, l = im.shape[:2]
        agrandir = lambda b: (b[0] * l, b[1] * h, b[2] * l, b[3] * h)
        liens = [(agrandir(p), c, agrandir(o), r) for p, c, o, r in liens]
        vus = VOIR(oeil, im)
        gens, objets = [v for v in vus if v.classe in PERSONNES], [v for v in vus if v.classe in CHOSES]
        paires = []
        trouves = set()
        for g in gens:
            for o in objets:
                if not proches(g.boite, o.boite):
                    continue
                vrai = [k for k, (p, c, b, _) in enumerate(liens) if c == o.classe and iou(p, g.boite) >= 0.5 and iou(b, o.boite) >= 0.4]
                trouves.update(vrai)
                paires.append((g.boite, o.boite, o.classe, liens[vrai[0]][3] if vrai else "rien"))
        for k, (p, c, b, r) in enumerate(liens):
            attendues[r] += 1
            if cours and k not in trouves and proches(p, b):  # Roeh ne l'a pas vu, mais il reste instructif
                paires.append((p, b, c, r))
        rien = [p for p in paires if p[3] == "rien"]
        if cours and len(rien) > 6:
            rien = random.sample(rien, 6)
        paires = [p for p in paires if p[3] != "rien"] + rien
        if paires:
            zones.append(oeil.regions([reunion(p, o) for p, o, _, _ in paires]).half().cpu())
            a, b = formes([(p, o) for p, o, _, _ in paires])
            masques.append(a)
            mesures.append(b)
            choses += [CHOSES.index(c) for _, _, c, _ in paires]
            reponses += [RELATIONS.index(r) for _, _, _, r in paires]
        if n % 100 == 0 or n == len(choix):
            print(f"\r{partie} : {n}/{len(choix)}", end="", flush=True)
    print()
    return (torch.cat(zones), torch.cat(masques), torch.cat(mesures), torch.tensor(choses)), torch.tensor(reponses), attendues


@torch.no_grad()
def predire(m, x, possibles, carte):
    m.eval()
    return torch.cat([interdire(m(*(t[lot].to(carte).float() if t.is_floating_point() else t[lot].to(carte) for t in x)).cpu(),
                                x[3][lot], possibles).softmax(1) for lot in torch.arange(len(x[3])).split(256)])


def equilibre(p, y):
    notes = [float((p[y == k].argmax(1) == k).float().mean()) for k in range(len(RELATIONS)) if (y == k).sum() >= 5]
    return sum(notes) / len(notes)


def entrainer(x, y, xv, yv, possibles, carte, epoques=20):
    n = torch.bincount(y, minlength=len(RELATIONS)).float()
    w = torch.where(n > 0, (n.max() / n.clamp(min=1)) ** 0.5, torch.zeros(1)).to(carte)
    meilleur = (-1, None)
    for graine in range(2):
        torch.manual_seed(graine)
        m = TeteRelation(x[0].shape[1]).to(carte)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.05)
        rythme = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epoques)
        for _ in range(epoques):
            m.train()
            for lot in torch.randperm(len(y)).split(128):
                if len(lot) < 8:
                    continue
                z, a, b, c = (t[lot].to(carte) for t in x)
                if torch.rand(1) < 0.5:  # miroir
                    z, a, b = z.flip(3), a.flip(3), b * torch.tensor([-1, 1, 1, 1, 1], device=carte)
                l = nn.functional.cross_entropy(m(z.float(), a, b, c), y[lot].to(carte), weight=w, label_smoothing=0.05)
                opt.zero_grad()
                l.backward()
                opt.step()
            rythme.step()
            note = equilibre(predire(m, xv, possibles, carte), yv)
            if note > meilleur[0]:
                meilleur = (note, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()})
    m.load_state_dict(meilleur[1])
    return m, meilleur


def regler(p, y, choses):
    """Un seuil par objet et par relation."""
    conf, quoi = p.max(1)

    def un(k, la, visee):
        la = la & (quoi == k)
        return seuil_precis(conf[la], y[la] == k, torch.ones(int(la.sum())), visee, minimum=8) if la.any() else 2.0

    seuils = torch.full((len(CHOSES), len(RELATIONS)), 2.0)
    for k in range(1, len(RELATIONS)):
        seuils[:, k] = un(k, torch.ones_like(quoi, dtype=torch.bool), PRECISION)
    monte = RELATIONS.index("monte")
    ferme = torch.tensor([c in A_COTE for c in CHOSES])
    seuils[ferme, monte] = un(monte, ferme[choses], PRECISION)
    seuils[~ferme, monte] = max(MONTE_MIN, un(monte, ~ferme[choses], PRECISION_MONTE))
    return seuils


def bulletin(p, y, choses, seuils, attendues):
    conf, quoi = p.max(1)
    parle = (quoi > 0) & (conf >= limites(seuils, choses, quoi))
    juste = parle & (quoi == y)
    pc = lambda a, b: f"{int(a) / int(b):.0%}" if int(b) else "-"
    s = ["# Bulletin de la leçon 6 : les relations", "",
         "Photos Open Images de la partie « test », jamais vues. Réponses de référence : humains. "
         "Roeh doit d'abord voir elle-même la personne et l'objet.", "",
         "| Relation | Exemple | Annotées | Vues par Roeh | Trouvées parmi celles-ci | A raison quand elle l'annonce |",
         "|---|---|---|---|---|---|"]
    for k, r in enumerate(RELATIONS[1:], 1):
        if attendues[r]:
            la = y == k
            exemple = Counter(choses[la].tolist()).most_common(1)
            s.append(f"| {r} | {dire(r, CHOSES[exemple[0][0]]) if exemple else '-'} | {attendues[r]} | {int(la.sum())} | "
                     f"{pc((juste & la).sum(), la.sum())} | {pc((juste & la).sum(), (parle & (quoi == k)).sum())} |")
    s += ["", f"- **Quand elle annonce une relation, elle a raison {pc(juste.sum(), parle.sum())} du temps** ({int(parle.sum())} annonces).",
          f"- Elle trouve {pc(juste.sum(), (y > 0).sum())} des relations entre choses qu'elle voit.",
          "- Les annotations oublient parfois une relation réelle : la justesse est donc un peu sous-estimée."]
    return "\n".join(s) + "\n"


def main():
    choix = choisir()
    for partie in PAR_COUPLE:
        (DOSSIER / partie).mkdir(exist_ok=True)
        la = set(reunir(choix[partie], DOSSIER / partie, PHOTOS.format(partie), minimum=0.6))
        choix[partie] = {i: v for i, v in choix[partie].items() if i in la}
    compte = Counter((c, r) for l in choix["train"].values() for _, c, _, r in l)
    possibles = torch.zeros(len(CHOSES), len(RELATIONS), dtype=torch.bool)
    possibles[:, 0] = True
    for (c, r), n in compte.items():
        if n >= EXEMPLES_MIN // 3:
            possibles[CHOSES.index(c), RELATIONS.index(r)] = True
    random.seed(7)
    modele, carte = charger(ICI / "modeles" / f"iris{VERSION or '_v1'}.pt")
    oeil = Oeil(modele, carte, taille_image(VERSION))
    xv, yv, _ = exemples(oeil, "validation", choix["validation"], False)
    x, y, _ = exemples(oeil, "train", choix["train"], True)
    print("Couples de cours :", {RELATIONS[k]: n for k, n in Counter(y.tolist()).most_common()})
    m, (note, poids) = entrainer(x, y, xv, yv, possibles, carte)
    print(f"Réglage : {note:.1%}")
    p = predire(m, xv, possibles, carte)
    conf, quoi = p.max(1)
    seuils = regler(p, yv, xv[3])
    torch.save({"poids": {k: v.half() if v.is_floating_point() else v for k, v in poids.items()},
                "entree": x[0].shape[1], "seuils": seuils.tolist(), "possibles": possibles}, SORTIE)
    xt, yt, attendues = exemples(oeil, "test", choix["test"], False)
    texte = bulletin(predire(m, xt, possibles, carte), yt, xt[3], seuils, attendues)
    print(texte)
    (ICI / "resultats" / f"bulletin_lecon6{VERSION}.md").write_text(texte, encoding="utf-8")
    print("Enregistré :", SORTIE, f"({SORTIE.stat().st_size / 1e6:.1f} Mo)")


if __name__ == "__main__":
    sys.exit(main())
