"""Spécialiste des relations : ce qu'une personne fait avec un objet ou un animal.

Comme les autres, il lit ce que l'œil a déjà calculé, et se tait quand il doute.
"""
import torch
from torch import nn

from noms import PERSONNES, TOUT, compter

RELATIONS = ["rien", "porte", "tient", "monte", "table", "sur", "joue", "avec", "lit"]
# relation Open Images -> la nôtre ; certaines dépendent de l'objet
TRADUCTION = {"wears": "porte", "holds": "tient", "catch": "tient", "ride": "monte", "inside_of": "monte",
              "skateboard": "monte", "at": "table", "plays": "joue", "kick": "joue", "hits": "joue",
              "interacts_with": "avec", "read": "lit"}
VEHICULES = {"Horse": "à cheval", "Bicycle": "à vélo", "Motorcycle": "à moto", "Skateboard": "en skateboard",
             "Wheelchair": "en fauteuil roulant", "Boat": "en bateau", "Camel": "à dos de chameau",
             "Elephant": "à dos d'éléphant"}
A_COTE = ["Car", "Truck", "Van", "Bus", "Taxi", "Train", "Airplane", "Helicopter"]  # souvent quelqu'un se tient juste à côté
JEUX = {"Guitar": "qui joue de la guitare", "Piano": "qui joue du piano", "Football": "qui joue au football"}
CHOSES = [c for c in TOUT if c not in PERSONNES]


def traduire(relation, chose):
    """Notre relation, ou None si elle ne nous intéresse pas."""
    if relation == "on":
        return "monte" if chose in VEHICULES else "sur"
    return TRADUCTION.get(relation)


def dire(relation, chose):
    """Le bout de phrase qui suit la personne."""
    un = compter(chose, 1)
    if relation == "monte":
        return VEHICULES.get(chose, f"dans {un}")
    if relation == "joue":
        return JEUX.get(chose, f"qui joue avec {un}")
    return {"porte": f"avec {un}", "tient": f"qui tient {un}", "table": f"à {un}", "sur": f"sur {un}",
            "avec": f"avec {un}", "lit": f"qui lit {un}"}[relation]


def a_taire(p, vehicules):
    """« Un homme debout et un vélo » sonne faux quand il est dessus : on tait la posture si on ne sait pas.
    Vrai si la personne recouvre plus de la moitié d'un vélo, d'un cheval..."""
    for o in vehicules:
        l, h = min(p[2], o[2]) - max(p[0], o[0]), min(p[3], o[3]) - max(p[1], o[1])
        if l > 0 and h > 0 and l * h > 0.5 * min((o[2] - o[0]) * (o[3] - o[1]), (p[2] - p[0]) * (p[3] - p[1])):
            return True
    return False


def reunion(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def proches(p, o):
    """Une personne et un objet éloignés n'ont pas de relation : inutile de demander."""
    marge = 0.15 * max(p[2] - p[0], p[3] - p[1])
    return min(p[2], o[2]) - max(p[0], o[0]) > -marge and min(p[3], o[3]) - max(p[1], o[1]) > -marge


def formes(paires):
    """Où sont la personne et l'objet dans la zone commune : deux masques 7 x 7 et quelques proportions."""
    masques, mesures = [], []
    c = (torch.arange(7) + 0.5) / 7
    for p, o in paires:
        u = reunion(p, o)
        l, h = max(1e-6, u[2] - u[0]), max(1e-6, u[3] - u[1])
        # même marge de 10 % que les zones lues dans l'œil
        x, y = u[0] - 0.1 * l + c * 1.2 * l, u[1] - 0.1 * h + c * 1.2 * h
        masques.append(torch.stack([((y >= b[1]) & (y <= b[3]))[:, None] & ((x >= b[0]) & (x <= b[2]))[None] for b in (p, o)]))
        lp, hp = max(1e-6, p[2] - p[0]), max(1e-6, p[3] - p[1])
        mesures.append([((o[0] + o[2]) - (p[0] + p[2])) / 2 / lp, ((o[1] + o[3]) - (p[1] + p[3])) / 2 / hp,
                        (o[2] - o[0]) / lp, (o[3] - o[1]) / hp, lp / hp])
    return torch.stack(masques).float(), torch.tensor(mesures).clamp(-5, 5)


class TeteRelation(nn.Module):
    def __init__(self, entree):
        super().__init__()
        self.image = nn.Sequential(nn.BatchNorm2d(entree), nn.Dropout2d(0.1), nn.Conv2d(entree, 128, 1), nn.GELU())
        self.c = nn.Sequential(nn.Conv2d(130, 128, 3, padding=1), nn.BatchNorm2d(128), nn.GELU(), nn.Dropout2d(0.15),
                               nn.Conv2d(128, 96, 3), nn.BatchNorm2d(96), nn.GELU(), nn.Flatten())
        self.chose = nn.Embedding(len(CHOSES), 32)
        self.s = nn.Sequential(nn.Dropout(0.4), nn.Linear(96 * 25 + 32 + 5, 128), nn.GELU(), nn.Dropout(0.3),
                               nn.Linear(128, len(RELATIONS)))

    def forward(self, zones, masques, mesures, choses):
        x = self.c(torch.cat([self.image(zones), masques], 1))
        return self.s(torch.cat([x, self.chose(choses), mesures], 1))


def interdire(logits, choses, possibles):
    """On ne tient pas un arbre : seules les relations vues au moins quelques fois sont permises."""
    return logits.masked_fill(~possibles[choses], -1e4)


def limites(seuils, choses, quoi):
    """Le seuil de chaque annonce ; le tableau a une ligne par objet, ou une seule dans les anciens fichiers."""
    return seuils[choses, quoi] if seuils.dim() == 2 else seuils[quoi]


class Relations:
    def __init__(self, chemin, carte="cpu"):
        c = torch.load(chemin, map_location="cpu", weights_only=True)
        self.m = TeteRelation(c["entree"])
        self.m.load_state_dict(c["poids"])
        self.m.float().eval().to(carte)
        self.seuils, self.possibles, self.carte = torch.tensor(c["seuils"]), c["possibles"], carte

    @torch.no_grad()
    def trouver(self, oeil, gens, choses):
        """gens : [boîte], choses : [(classe, boîte)]. Rend [(personne, chose, relation, confiance)]."""
        paires = [(g, n) for g, p in enumerate(gens) for n, (c, o) in enumerate(choses)
                  if c and self.possibles[CHOSES.index(c)].sum() > 1 and proches(p, o)]
        if not paires:
            return []
        z = oeil.regions([reunion(gens[g], choses[n][1]) for g, n in paires])
        masques, mesures = formes([(gens[g], choses[n][1]) for g, n in paires])
        k = torch.tensor([CHOSES.index(choses[n][0]) for _, n in paires])
        p = interdire(self.m(*(t.to(self.carte) for t in (z, masques, mesures, k))).cpu(), k, self.possibles).softmax(1)
        conf, quoi = p.max(1)
        seuils = limites(self.seuils, k, quoi)
        bons = sorted(((float(conf[i]), *paires[i], int(quoi[i])) for i in range(len(paires))
                       if quoi[i] and conf[i] >= seuils[i]), reverse=True)
        sortie, prises = [], set()
        for c, g, n, r in bons:  # un objet n'est relié qu'à une seule personne, la plus sûre
            if n not in prises:
                prises.add(n)
                sortie.append((g, n, RELATIONS[r], c))
        return sortie
