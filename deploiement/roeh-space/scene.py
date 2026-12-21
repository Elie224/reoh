"""Transforme les détections brutes en une description fiable et en français."""
import math
from collections import Counter, deque
from dataclasses import dataclass

from noms import PERSONNES, TOUT, compter, famille


@dataclass
class Vu:
    classe: str
    score: float
    boite: tuple  # x1, y1, x2, y2


def iou(a, b):
    l = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if l <= 0 or h <= 0:
        return 0.0
    inter = l * h
    aire = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / (aire(a) + aire(b) - inter)


def fusionner(vus, seuil_iou=0.6, marge=1.5):
    """Un être ou un objet = une seule réponse.

    Le modèle peut encadrer deux fois la même personne (« homme » et « femme »).
    Si les deux avis sont trop proches, Roeh dit « une personne » au lieu de deviner.
    """
    restants = sorted(vus, key=lambda v: -v.score)
    sortie = []
    while restants:
        chef = restants.pop(0)
        groupe = [v for v in restants if famille(v.classe) == famille(chef.classe)
                  and iou(v.boite, chef.boite) >= seuil_iou]
        restants = [v for v in restants if not any(v is g for g in groupe)]
        classe = chef.classe
        if classe in PERSONNES:
            precis = [v for v in [chef, *groupe] if v.classe != "Person"]
            if precis:
                classe = precis[0].classe
                rivaux = [v for v in precis if v.classe != classe]
                if rivaux and precis[0].score < marge * rivaux[0].score:
                    classe = "Person"
        sortie.append(Vu(classe, chef.score, chef.boite))
    return sortie


SEUIL_PERSONNES = 0.25  # plus souple : rater quelqu'un est pire que le signaler à tort


# Réglés sur les photos de contrôle, confirmés à l'examen : 77 % de justesse pour les animaux, 67 % pour les objets.
SEUILS = {"Personnes": SEUIL_PERSONNES, "Animaux": 0.20, "Objets": 0.25}
SEUIL_BAS = min(SEUILS.values())


def extraire(resultat, seuil=None, seuil_personnes=None, seuils=None):
    """Résultat Ultralytics -> liste de Vu, limitée au vocabulaire de Roeh.

    seuil : pour les animaux et les objets ; sans valeur, les réglages ci-dessus,
    ou ceux de seuils, propres à une autre version de l'œil.
    """
    b = resultat.boxes
    vus = []
    seuils = seuils or SEUILS
    seuil_personnes = seuils["Personnes"] if seuil_personnes is None else seuil_personnes
    for xyxy, score, c in zip(b.xyxy.tolist(), b.conf.tolist(), b.cls.tolist()):
        classe = resultat.names[int(c)]
        if classe not in TOUT:
            continue
        limite = seuil_personnes if classe in PERSONNES else seuils[famille(classe)] if seuil is None else seuil
        if score >= limite:
            vus.append(Vu(classe, score, tuple(xyxy)))
    return fusionner(vus)


AFFIRMER, SUPPOSER, PLANCHER = 0.5, 0.35, 0.03
# Avec deux yeux : affirmer plus sûrement, et dire « peut-être » entre les deux.
AFFIRMER_A_DEUX = {"Personnes": 0.55, "Animaux": 0.65, "Objets": 0.65}
AFFIRMER_PERSONNES = 0.6  # sur le contrôle, le meilleur compte des personnes et moins de fausses annonces


def probabilite(score, classe, c):
    p, f = min(max(score, 0.01), 0.99), famille(classe)
    x = c["pente"][f] * math.log(p / (1 - p)) + c["base"][f] + c["classe"].get(classe, 0)
    return 1 / (1 + math.exp(-min(max(x, -30), 30)))


def bruts(resultat, noms=None):
    """Tout ce que l'œil entrevoit. noms : pour un œil qui a son propre vocabulaire, {son nom: le nôtre}."""
    if not noms:
        return extraire(resultat, seuils=dict.fromkeys(SEUILS, PLANCHER))
    b = resultat.boxes
    return fusionner([Vu(noms[resultat.names[int(k)]], s, tuple(x)) for x, s, k in
                      zip(b.xyxy.tolist(), b.conf.tolist(), b.cls.tolist()) if resultat.names[int(k)] in noms])


# Le second œil ne connaît que le nom général ; le premier est parfois plus précis.
GENERAL = {"Football": "Ball", "Desk": "Table", "Computer monitor": "Television", "Stool": "Chair", "Van": "Car", "Bull": "Cattle",
           **dict.fromkeys(("Duck", "Goose", "Swan", "Eagle", "Owl", "Parrot", "Penguin", "Ostrich", "Chicken", "Turkey"), "Bird")}
# Ce que les deux yeux pensent d'une même chose.
CAS = ("premier seul", "inconnu du second", "accord", "second seul", "second contredit", "premier contredit")


def cote_de(score):
    p = min(max(score, 0.01), 0.99)
    return math.log(p / (1 - p))


def croiser(premiers, seconds, communes):
    """[(cas, Vu, avis du premier, avis du second)]. communes : nos classes que le second œil connaît aussi."""
    meme = lambda a, b: a in PERSONNES and b in PERSONNES or GENERAL.get(a, a) == GENERAL.get(b, b)
    sortie, unis = [], {}

    def contre(v, autres):
        return max((cote_de(a.score) for a in autres if famille(a.classe) == famille(v.classe)
                    and not meme(a.classe, v.classe) and iou(a.boite, v.boite) >= 0.5), default=None)

    for s in seconds:
        pareils = [(iou(v.boite, s.boite), n) for n, v in enumerate(premiers) if n not in unis
                   and famille(v.classe) == famille(s.classe) and meme(v.classe, s.classe)]
        r, n = max(pareils, default=(0, 0))
        if r >= 0.5:
            unis[n] = s
            continue
        c = contre(s, premiers)
        sortie.append((3 if c is None else 4, s, c or 0.0, cote_de(s.score)))
    for n, v in enumerate(premiers):
        if n in unis:
            sortie.append((2, v, cote_de(v.score), cote_de(unis[n].score)))
        else:
            c = contre(v, seconds)
            sortie.append((5 if c is not None else 0 if v.classe in communes else 1, v, cote_de(v.score), c or 0.0))
    return sortie


def trancher(croises, regles):
    """Une probabilité pour chaque chose d'après l'avis des deux yeux, et une seule réponse par endroit (lecon11.py)."""
    vus = []
    for cas, v, un, deux in croises:
        base, p1, p2 = regles["cas"][famille(v.classe)][cas]
        x = base + p1 * un + p2 * deux + regles["second" if cas in (3, 4) else "premier"].get(v.classe, 0)
        vus.append(Vu(v.classe, 1 / (1 + math.exp(-min(max(x, -30), 30))), v.boite))
    sortie = []
    for v in sorted(vus, key=lambda v: -v.score):
        if not any(famille(k.classe) == famille(v.classe) and iou(k.boite, v.boite) >= 0.6 for k in sortie):
            sortie.append(v)
    return sortie


def sans_morceaux(vus):
    """Le pied d'une lampe n'est pas un vase de plus : on oublie un récipient presque entièrement dans une lampe."""
    lampes = [v.boite for v in vus if v.classe == "Lamp"]

    def dedans(b, g):
        l, h = min(b[2], g[2]) - max(b[0], g[0]), min(b[3], g[3]) - max(b[1], g[1])
        return l > 0 and h > 0 and l * h >= 0.8 * (b[2] - b[0]) * (b[3] - b[1])

    return [v for v in vus if v.classe not in ("Vase", "Bottle", "Bowl", "Mug") or not any(dedans(v.boite, g) for g in lampes)]


def trier(tout, seuil=None, limites=None):
    """(ce qui est affirmé, ce qui est seulement supposé). Entre les deux, il dit « peut-être »."""
    limites = limites or {"Personnes": AFFIRMER_PERSONNES, "Animaux": AFFIRMER, "Objets": AFFIRMER}
    limite = lambda v: limites[famille(v.classe)] if seuil is None or v.classe in PERSONNES else seuil
    surs = [v for v in tout if v.score >= limite(v)]
    return surs, sorted((v for v in tout if SUPPOSER <= v.score < limite(v)), key=lambda v: -v.score)


def calibrer(resultat, c, seuil=None):
    """Avec un seul œil : la confiance devient une vraie probabilité, 70 % = juste 7 fois sur 10 (calibrer.py)."""
    tout = bruts(resultat)
    for v in tout:
        v.score = probabilite(v.score, v.classe, c)
    return trier(tout, seuil)


def position(boite, largeur):
    centre = (boite[0] + boite[2]) / 2 / largeur
    return "gauche" if centre < 1 / 3 else "droite" if centre > 2 / 3 else "devant"


def recenser(vus, largeur):
    return Counter((position(v.boite, largeur), v.classe) for v in vus)


class Memoire:
    """Garde ce qui est vu dans la majorité des dernières images : évite le clignotement."""

    def __init__(self, taille=7):
        self.passe = deque(maxlen=taille)

    def ajouter(self, compte):
        self.passe.append(compte)
        cles = set().union(*self.passe)
        stable = Counter()
        for cle in cles:
            valeurs = sorted(c[cle] for c in self.passe)
            stable[cle] = valeurs[len(valeurs) // 2]
        return +stable


def phrase(compte, maximum=4):
    """Les personnes d'abord, puis les animaux, puis les objets."""
    if not compte:
        return "Je ne reconnais rien pour l'instant."
    ordre = {"Personnes": 0, "Animaux": 1, "Objets": 2}
    choisis = sorted(compte.items(),
                     key=lambda kv: (ordre[famille(kv[0][1])], -kv[1], kv[0][1]))[:maximum]
    morceaux = []
    for cote, debut in (("gauche", "À gauche"), ("devant", "Devant"), ("droite", "À droite")):
        noms = [compter(cl, n) for (p, cl), n in choisis if p == cote]
        if noms:
            liste = noms[0] if len(noms) == 1 else ", ".join(noms[:-1]) + " et " + noms[-1]
            morceaux.append(f"{debut}, {liste}.")
    return " ".join(morceaux)
