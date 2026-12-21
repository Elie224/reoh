"""Le nommeur : l'œil trouve une chose, lui choisit son nom.

Un petit réseau regarde seulement la vignette de la chose et compare tous les noms de mots.py.
Ensuite une règle apprise pèse l'avis de l'œil et le sien ; si aucun nom n'est assez sûr, Roeh se tait.
"""
import math

import cv2
import numpy as np
import torch
from torch import nn

from mots import NOMS, ancetres, unique
from noms import PERSONNES, TOUT, famille
from scene import Vu, iou

COTE, MARGE = 240, 0.15
MAX_CHOSES, MINIMUM = 16, 0.05  # au-delà, ce sont des détails du fond
RANG = {n: k for k, n in enumerate(NOMS)}
AUTRE = len(NOMS)  # « autre chose » : une main, un mur, un morceau de vêtement
CAS = ("les deux d'accord", "l'œil seul", "le nommeur, mot connu de l'œil", "le nommeur, mot nouveau")
# Pour chaque nom, lui-même et les mots plus précis : une « chouette » compte aussi comme « oiseau ».
FAMILLE = {n: [k for k, m in enumerate(NOMS) if m == n or n in ancetres(m)] for n in NOMS}


def construire(pre_entraine=False):
    from torchvision.models import EfficientNet_B2_Weights, efficientnet_b2

    m = efficientnet_b2(weights=EfficientNet_B2_Weights.IMAGENET1K_V1 if pre_entraine else None)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, AUTRE + 1)
    return m


def alleger(poids):
    """Chaque poids sur un octet, avec une échelle par filtre : quatre fois moins de place."""
    sortie = {}
    for nom, v in poids.items():
        v = v.detach().cpu()
        if v.is_floating_point() and v.dim() >= 2:
            echelle = v.abs().flatten(1).amax(1).clamp(min=1e-8) / 127
            forme = [-1] + [1] * (v.dim() - 1)
            sortie[nom] = {"o": (v / echelle.view(forme)).round().clamp(-127, 127).to(torch.int8), "e": echelle.half()}
        elif v.is_floating_point():
            sortie[nom] = v.half()
        elif "num_batches" not in nom:  # ne sert qu'à l'entraînement
            sortie[nom] = v
    return sortie


def deplier(poids):
    return {n: v["o"].float() * v["e"].float().view([-1] + [1] * (v["o"].dim() - 1)) if isinstance(v, dict) else v.float() for n, v in poids.items()}


def cadre(boite, largeur, hauteur, marge=MARGE):
    x1, y1, x2, y2 = boite
    mx, my = (x2 - x1) * marge, (y2 - y1) * marge
    x1, y1 = max(0, int(x1 - mx)), max(0, int(y1 - my))
    return x1, y1, max(x1 + 1, min(largeur, math.ceil(x2 + mx))), max(y1 + 1, min(hauteur, math.ceil(y2 + my)))


def vignette(image, boite, cote=COTE, marge=MARGE):
    """La chose et un peu de ce qui l'entoure, dans un carré."""
    x1, y1, x2, y2 = cadre(boite, image.shape[1], image.shape[0], marge)
    x1, y1 = min(x1, image.shape[1] - 1), min(y1, image.shape[0] - 1)
    z = image[y1:y2, x1:x2]
    return cv2.resize(z, (cote, cote), interpolation=cv2.INTER_AREA if min(z.shape[:2]) > cote else cv2.INTER_LINEAR)


def entree(vignettes, carte, precision=torch.float32):
    """Vignettes BGR en octets, N x H x L x 3 -> nombres attendus par le réseau."""
    x = torch.as_tensor(vignettes).to(carte, non_blocking=True).flip(-1).permute(0, 3, 1, 2).to(precision) / 255
    m, e = (torch.tensor(v, device=carte, dtype=precision).view(1, 3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
    return (x - m) / e


def cote_de(p):
    p = min(max(p, 0.001), 0.999)
    return math.log(p / (1 - p))


def propositions(vu, avis, surface):
    """Les noms possibles pour une chose : [(nom, cas, mesures)]. avis : la probabilité de chaque nom de NOMS, puis « autre »."""
    total = lambda n: float(sum(avis[k] for k in FAMILLE[n]))
    tete = NOMS[max(range(AUTRE), key=avis.__getitem__)]
    oeil = unique(vu.classe)
    noms = dict.fromkeys([oeil, tete, *sorted(ancetres(tete))])
    sortie = []
    for n in noms:
        # le nommeur est d'accord, précise ou généralise ; sinon il contredit l'œil
        proche = tete == oeil or oeil in ancetres(tete) or tete in ancetres(oeil)
        cas = 0 if proche else 1 if n == oeil else 2 if n in TOUT else 3
        sortie.append((n, cas, (1.0, cote_de(vu.score), cote_de(total(n)), float(avis[AUTRE]), math.log(max(surface, 1e-4)),
                                float(famille(n) == "Animaux"), float(n == oeil))))
    return sortie


def juger(vu, avis, surface, regles):
    """[(nom, probabilité qu'il soit juste)]"""
    d = []
    for n, cas, x in propositions(vu, avis, surface):
        z = sum(a * b for a, b in zip(regles[cas], x))
        d.append((n, 1 / (1 + math.exp(-min(max(z, -30), 30)))))
    return d


def choisir(notes, limites):
    """Le nom le plus précis parmi ceux qui sont assez sûrs ; sinon le plus probable."""
    surs = [(n, p) for n, p in notes if p >= limites[famille(n)]]
    precis = [(n, p) for n, p in surs if not any(n in ancetres(m) for m, _ in surs)]
    return max(precis or notes, key=lambda c: c[1])


def une_par_place(vus):
    """Après le nommage, deux cadres peuvent porter le même nom, ou deux noms la même place."""
    sortie = []
    for v in sorted(vus, key=lambda v: -v.score):
        if not any(iou(v.boite, k.boite) >= (0.5 if v.classe == k.classe else 0.7) for k in sortie):
            sortie.append(v)
    return sortie


# Les portes : l'œil garde la parole, le nommeur ne la prend que quand il est vraiment sûr (réglées par lecon12b.py).
FERMEES = {"preciser": 2.0, "contredire": 2.0, "taire": 2.0, "autre": 2.0, "ajouter": 2.0, "nouveau": 2.0, "plancher": 1.0}


def decider(vu, avis, portes, limites):
    """(nom, affirmé ?) pour une chose que l'œil a trouvée. Portes toutes fermées : exactement l'ancien Roeh."""
    oeil, s = unique(vu.classe), vu.score
    total = lambda n: float(sum(avis[k] for k in FAMILLE[n])) if n in FAMILLE else 0.0
    tete = NOMS[max(range(AUTRE), key=avis.__getitem__)]
    pt, autre = total(tete), float(avis[AUTRE])
    precise = tete != oeil and oeil in ancetres(tete)
    accord = tete == oeil or precise or tete in ancetres(oeil)
    if s >= limites[famille(vu.classe)]:
        if precise and pt >= portes["preciser"]:
            return tete, True
        if not accord and pt >= portes["contredire"]:
            return tete, True
        if not accord and pt >= portes["taire"] or autre >= portes["autre"]:
            return vu.classe, False
        return vu.classe, True
    if s < portes["plancher"]:
        return vu.classe, False
    if accord and total(oeil) >= portes["ajouter"]:
        return (tete if precise and pt >= portes["preciser"] else vu.classe), True
    if not accord and pt >= portes["nouveau"]:
        return tete, True
    return vu.classe, False


def appliquer(vus, avis, portes, limites):
    """Les choses renommées ou tues ; une chose affirmée reçoit au moins la confiance qu'il faut pour être dite."""
    sortie = []
    for v, a in zip(vus, avis):
        n, oui = decider(v, a, portes, limites)
        borne = limites[famille(n)]
        sortie.append(Vu(n, max(v.score, borne) if oui else min(v.score, borne - 1e-3), v.boite))
    return une_par_place(sortie)


class Nommeur:
    def __init__(self, fichier, carte="cpu"):
        c = torch.load(fichier, map_location="cpu", weights_only=True)
        if c["noms"] != NOMS:
            raise SystemExit("Le nommeur et mots.py ne parlent pas la même langue : il faut refaire la leçon 12.")
        self.m = construire()
        self.m.load_state_dict(deplier(c["poids"]), strict=False)
        self.precision = torch.float32 if carte == "cpu" else torch.float16
        self.m = self.m.eval().to(carte, self.precision).to(memory_format=torch.channels_last)
        self.temperature, self.regles, self.carte = c["temperature"], c.get("regles"), carte
        self.portes = c.get("portes")

    @torch.inference_mode()
    def avis(self, image, boites):
        """Une ligne de probabilités par boîte."""
        if not boites:
            return []
        x = entree(np.stack([vignette(image, b) for b in boites]), self.carte, self.precision)
        return (self.m(x.contiguous(memory_format=torch.channels_last)).float() / self.temperature).softmax(1).cpu().tolist()

    def interroger(self, image, vus):
        """(les personnes, les choses à nommer, l'avis sur chacune, leur part de l'image)"""
        gens = [v for v in vus if v.classe in PERSONNES]
        choses = sorted((v for v in vus if v.classe not in PERSONNES and v.score >= MINIMUM), key=lambda v: -v.score)[:MAX_CHOSES]
        aire = image.shape[0] * image.shape[1]
        return gens, choses, self.avis(image, [v.boite for v in choses]), [(v.boite[2] - v.boite[0]) * (v.boite[3] - v.boite[1]) / aire for v in choses]

    def nommer(self, image, vus, limites):
        gens, choses, avis, parts = self.interroger(image, vus)
        if self.portes:
            pris = {id(v) for v in choses}
            return gens + appliquer(choses, avis, self.portes, limites) + [v for v in vus if v.classe not in PERSONNES and id(v) not in pris]
        neufs = []
        for v, a, s in zip(choses, avis, parts):
            n, p = choisir(juger(v, a, s, self.regles), limites)
            neufs.append(Vu(n, p, v.boite))
        return gens + une_par_place(neufs)
