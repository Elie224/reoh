"""Assemble ce que voient l'œil et ses spécialistes en une description en français.

Roeh Engine : des règles, aucun réseau de neurones. Si un spécialiste se tait, la phrase se fait sans lui.
"""
import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field

from mots import ancetres
from noms import LEXIQUE, PERSONNES, compter, famille, nombre
from scene import AFFIRMER_A_DEUX, PLANCHER, bruts, calibrer, croiser, position, sans_morceaux, trancher, trier

MAX_GENS, MAX_CHOSES = 3, 4
MAX_RELATIONS = 2
PLACES = {"monte", "table", "sur"}  # une personne est à un seul endroit
MAX_DOUTES = 2
VISAGES_COTE = 1280
INVARIABLES = {"orange", "marron"}
# Un « requin bleu » ou une « abeille violette », c'est la couleur du fond : ces animaux-là seuls peuvent être si colorés.
VIVES = {"blue", "green", "purple", "pink"}
COLORES = {"Bird", "Fish", "Butterfly", "Frog", "Lizard", "Snake", "Crocodile", "Pig", "Caterpillar", "Beetle", "Dragonfly", "Grasshopper", "Starfish", "Jellyfish"}
SEMBLE = {"mouvement": "qui semble en mouvement", "/m/083mg": "qui semble marcher", "/m/06h7j": "qui semble courir",
          "/m/0by3w": "qui semble sauter"}


@dataclass
class Element:
    classe: str
    score: float
    boite: tuple
    age: str = None       # enfant, jeune, adulte, âgée
    posture: str = None   # code Open Images
    couleur: str = None   # en anglais
    cote: str = field(default="devant")
    relations: list = field(default_factory=list)  # [(relation, objet)], les plus sûres d'abord
    raconte: bool = False  # objet déjà décrit avec une personne


def personne(e):
    """('une', 'femme plutôt âgée', féminin ?)"""
    homme, femme = e.classe in ("Man", "Boy"), e.classe in ("Woman", "Girl")
    if e.age == "enfant":
        return ("un", "garçon", False) if homme else ("une", "fille", True) if femme else ("un", "enfant", False)
    if e.age == "jeune":
        return ("un", "jeune homme", False) if homme else ("une", "jeune femme", True) if femme else \
               ("une", "jeune personne", True)
    if e.age in ("adulte", "âgée"):
        article, nom, f = ("un", "homme", False) if homme else ("une", "femme", True) if femme else \
                          ("une", "personne", True)
        return article, nom + ("" if e.age == "adulte" else " plutôt âgée" if f else " plutôt âgé"), f
    nom, genre = PERSONNES[e.classe]
    return "un" if genre == "m" else "une", nom, genre == "f"


def decrire_personne(e):
    from couleurs import COULEURS

    article, nom, feminin = personne(e)
    texte = f"{article} {nom}"
    if e.couleur:
        texte += f" en {COULEURS[e.couleur][0]}"
    texte += "".join(f" {suite}" for suite in suites(e, feminin))
    return texte


def decrire_gens(gens):
    """« deux personnes » plutôt que « une personne et une personne »."""
    textes = Counter(decrire_personne(e) for e in gens)
    simples = {compter(c, 1): c for c in PERSONNES}
    return [t if n == 1 else compter(simples[t], n) if t in simples else liste([t] * n) for t, n in textes.items()]


def suites(e, feminin):
    """Posture, puis relations : « assise à une table », « à vélo », « qui tient un chien »."""
    from assistant import POSTURES
    from relations import dire

    liens = sorted(e.relations, key=lambda r: r[0] in ("tient", "lit", "joue"))  # les « qui... » à la fin
    quoi = {r for r, _ in liens}
    sortie = []
    # « à vélo » dit déjà la posture ; « assis en mouvement » n'aurait pas de sens
    if e.posture and "monte" not in quoi and not (e.posture == "mouvement" and quoi & {"table", "sur", "lit"}):
        # Une photo ne montre pas le mouvement : Roeh dit « semble ».
        mot = SEMBLE.get(e.posture) or POSTURES[e.posture][1]
        sortie.append(mot + ("e" if feminin and mot in ("assis", "allongé") else ""))
    sortie += [dire(r, chose) for r, chose in liens]
    sortie.sort(key=lambda m: m.startswith("qui "))
    return ["et " + m if n and m.startswith("qui ") and sortie[n - 1].startswith("qui ") else m for n, m in enumerate(sortie)]


def accorder(couleur, genre):
    from couleurs import COULEURS

    mot = COULEURS[couleur][genre.startswith("f")]
    if genre.endswith("p") and mot not in INVARIABLES and not mot.endswith("s"):
        mot += "s"
    return mot


def decrire_choses(elements):
    """Regroupe ce qui est identique : « deux chaises rouges », « deux voitures dont une rouge »."""
    sortie = []
    for classe in dict.fromkeys(e.classe for e in elements):
        couleurs, genre = Counter(e.couleur for e in elements if e.classe == classe), LEXIQUE[classe][1]
        if couleurs[None] and len(couleurs) > 1 and not genre.endswith("p"):
            un = "une" if genre == "f" else "un"
            details = [f"{un if n == 1 else nombre(n)} {accorder(c, genre if n == 1 else genre + 'p')}" for c, n in couleurs.items() if c]
            sortie.append(f"{compter(classe, sum(couleurs.values()))} dont {liste(details)}")
            continue
        for couleur, n in couleurs.items():
            if n:
                texte = compter(classe, n)
                if couleur:
                    texte += " " + accorder(couleur, genre if genre.endswith("p") or n == 1 else genre + "p")
                sortie.append(texte)
    return sortie


def liste(morceaux):
    return morceaux[0] if len(morceaux) == 1 else ", ".join(morceaux[:-1]) + " et " + morceaux[-1]


COTES = (("gauche", "à gauche"), ("devant", "au centre"), ("droite", "à droite"))


def majuscule(t):
    return t[:1].upper() + t[1:]


def raconter(elements, lieu=None, doutes=(), textes=()):
    from assistant import LIEUX

    lieu = LIEUX[lieu][1] if lieu else ""
    gens = sorted((e for e in elements if e.classe in PERSONNES), key=lambda e: -taille(e))
    # Un objet déjà raconté avec une personne (« qui tient un verre ») n'est pas répété.
    choses = sorted((e for e in elements if e.classe not in PERSONNES and not e.raconte),
                    key=lambda e: (famille(e.classe) != "Animaux", -taille(e)))
    # On choisit les choses les plus visibles, sans séparer deux chaises identiques.
    gardees = list(dict.fromkeys((e.classe, e.couleur, e.cote) for e in choses))[:MAX_CHOSES]
    choses = [e for e in choses if (e.classe, e.couleur, e.cote) in gardees]
    foule = len(gens) > MAX_GENS
    morceaux, derniers = [], []
    # « À gauche, une autruche. Au centre, une autruche. » : on compte d'abord, sans dire où.
    cotes = Counter(c for c, _ in {(e.classe, e.cote) for e in choses})
    partout = [e for e in choses if cotes[e.classe] > 1]
    choses = [e for e in choses if cotes[e.classe] == 1]
    for cote, mot in COTES:
        m = [] if foule else decrire_gens([e for e in gens if e.cote == cote])
        m += decrire_choses([e for e in choses if e.cote == cote])
        if m:
            morceaux.append((mot, liste(m)))
            derniers = m
    if foule:
        tete = [f"un groupe d'au moins {len(gens)} personnes"]  # dans une foule, elle en rate presque toujours
        tete += [f"{mot}, {m}" for mot, m in morceaux]
    elif len(morceaux) == 1:  # tout est au même endroit : inutile de le préciser, sauf sur un côté
        mot, m = morceaux[0]
        tete = [m if mot == "au centre" else f"{mot}, {m}"]
    else:
        tete = [f"{mot}, {m}" for mot, m in morceaux]
    if partout:
        tous = decrire_choses(partout)
        if foule:
            tete.insert(1, liste(tous))
        elif [mot for mot, _ in morceaux] == ["au centre"]:
            tete = [liste([*tous, *derniers])]
        else:
            tete = [liste(tous), *tete]
    if tete and lieu:
        fusion = foule or partout or len(morceaux) == 1
        tete = [f"{lieu}, {tete[0]}", *tete[1:]] if fusion else [lieu, *tete]
    if not tete:
        tete = [f"{lieu}, " * bool(lieu) + f"je crois voir {compter(doutes[0], 1)}, mais je n'en suis pas sûr"] if doutes else \
               [lieu] if lieu else [] if textes else ["je ne reconnais rien sur cette photo"]
    elif doutes:
        tete.append("peut-être aussi " + liste([compter(c, 1) for c in doutes]))
    if textes:
        tete.append("je lis : " + ", ".join(f"« {t} »" for t in textes))
    return " ".join(majuscule(t) + "." for t in tete)


def taille(e):
    return (e.boite[2] - e.boite[0]) * (e.boite[3] - e.boite[1])


def empreinte(chemin):
    return hashlib.sha256(chemin.read_bytes()).hexdigest()[:16]


def verifier(dossier, fiche):
    """Scene, Relations et la posture lisent l'intérieur de Core : ils ne marchent qu'avec celui de leur entraînement."""
    core = fiche["composants"]["Roeh Core"]
    vrai = empreinte(dossier / core["fichier"])
    for nom, c in fiche["composants"].items():
        if c.get("core", vrai) != vrai or (nom == "Roeh Core" and c["empreinte"] != vrai):
            raise SystemExit(f"{nom} ne va pas avec ce Roeh Core. Relance assembler.py.")


def donnees(elements, lieu=None, doutes=(), textes=()):
    """Les mêmes informations que raconter(), pour un programme."""
    from assistant import LIEUX, POSTURES

    posture = lambda p: "en mouvement" if p == "mouvement" else POSTURES[p][1] if p else None
    return {"description": raconter(elements, lieu, doutes, textes),
            "lieu": LIEUX[lieu][1] if lieu else None,
            "elements": [{"nom": LEXIQUE[e.classe][0], "classe": e.classe, "famille": famille(e.classe),
                          "confiance": round(e.score, 3), "boite": [round(v, 1) for v in e.boite], "cote": e.cote,
                          "age": e.age, "posture": posture(e.posture), "couleur": e.couleur,
                          "relations": [{"type": r, "objet": o} for r, o in e.relations]} for e in elements],
            "peut_etre": list(doutes), "textes": list(textes)}


def reliable(classe):
    """Relations ne connaît que les mots de l'œil : un « voilier » y est un bateau. None : aucun mot connu."""
    from relations import CHOSES

    return next((c for c in (classe, *sorted(ancetres(classe))) if c in CHOSES), None)


class Roeh:
    """Charge les composants décrits par la fiche et refuse un assemblage incohérent."""

    def __init__(self, dossier, lire=False):
        import cv2

        from couleurs import Couleur
        from lecon3 import Age
        from modele import charger
        from relations import Relations
        from specialistes import Oeil, Specialistes

        self.fiche = json.loads((dossier / "fiche.json").read_text(encoding="utf-8"))
        verifier(dossier, self.fiche)
        f = {nom: dossier / c["fichier"] for nom, c in self.fiche["composants"].items()}
        modele, carte = charger(f["Roeh Core"])
        self.oeil, self.calibration = Oeil(modele, carte, self.fiche.get("taille", 640)), self.fiche["calibration"]
        self.second = charger(f["Roeh Core : second"])[0] if "Roeh Core : second" in f else None
        self.special = Specialistes(f["Roeh Scene"], f["Roeh Human : posture"], carte)
        self.visages = cv2.FaceDetectorYN.create(str(f["Roeh Human : visages"]), "", (320, 320), 0.8)
        self.age = Age(carte, f["Roeh Human : age"])
        self.couleur = Couleur(f["Roeh Color"], carte)
        self.relation = Relations(f["Roeh Relations"], carte)
        self.nommeur = None
        if "Roeh Core : noms" in f:
            from nommeur import Nommeur

            self.nommeur = Nommeur(f["Roeh Core : noms"], carte)
        self.lecteur = None
        if lire:
            try:
                from lecture import Lecteur

                self.lecteur = Lecteur(dossier.parent / "lecture")
            except ImportError:
                print("Lecture désactivée : pip install rapidocr onnxruntime")

    def yeux(self, image):
        """Tout ce que les deux yeux entrevoient, avec une probabilité pour chaque chose."""
        r, c = self.oeil.regarder(image, conf=PLANCHER), self.fiche["second"]
        autre = self.second.predict(image, conf=PLANCHER, device=self.oeil.carte, quantize=16, verbose=False)[0]
        return trancher(croiser(bruts(r), bruts(autre, c["noms"]), c["communes"]), c["regles"])

    def trier(self, vus, seuil=None):
        return trier(sans_morceaux(vus), seuil, AFFIRMER_A_DEUX)

    def voir(self, image, seuil=None):
        """(ce qui est affirmé, ce qui est seulement supposé) : les yeux trouvent, le nommeur donne les noms."""
        if not self.second:
            return calibrer(self.oeil.regarder(image, conf=PLANCHER), self.calibration, seuil)
        vus = self.yeux(image)
        return self.trier(self.nommeur.nommer(image, vus, AFFIRMER_A_DEUX) if self.nommeur else vus, seuil)

    def regarder(self, image, seuil=None):
        """image : tableau BGR. Rend (éléments, lieu, doutes, textes), à donner tels quels à raconter()."""
        surs, moins_surs = self.voir(image, seuil)
        largeur = image.shape[1]
        elements = [Element(v.classe, v.score, v.boite, cote=position(v.boite, largeur)) for v in surs]
        gens = [e for e in elements if e.classe in PERSONNES]
        lieu = self.special.dire_lieu(self.oeil)
        for e, p in zip(gens, self.special.dire_postures(self.oeil, [e.boite for e in gens])):
            e.posture = p
        if gens:
            self.donner_ages(image, gens)
        for e, c in zip(elements, self.couleur.dire(image, [(e.boite, e.classe in PERSONNES) for e in elements])):
            e.couleur = c if c not in VIVES or famille(e.classe) != "Animaux" or {e.classe, *ancetres(e.classe)} & COLORES else None
        self.relier(gens, [e for e in elements if e.classe not in PERSONNES])
        textes = self.lecteur.lire(image) if self.lecteur else ()
        # Le doute ne sert que s'il apprend quelque chose : pas « peut-être une personne » quand il y en a déjà une.
        deja = {"personne" if e.classe in PERSONNES else e.classe for e in elements}
        # Ni « peut-être une balle » à côté d'un ballon de football, ni « peut-être un oiseau » à côté d'un canard.
        deja |= {a for e in elements for a in ancetres(e.classe)} | {o for e in elements for _, o in e.relations}
        deja |= {a for c in set(deja) for a in ancetres(c)}
        doutes = [c for c in dict.fromkeys(v.classe for v in moins_surs) if ("personne" if c in PERSONNES else c) not in deja]
        return elements, lieu, doutes[:MAX_DOUTES], textes

    def relier(self, gens, choses):
        """Dans une foule, les gens ne sont pas décrits un par un : on laisse les objets à part."""
        if len(gens) > MAX_GENS:
            return
        for g, n, r, _ in self.relation.trouver(self.oeil, [e.boite for e in gens], [(reliable(e.classe), e.boite) for e in choses]):
            p = gens[g]
            deja = {x for x, _ in p.relations}
            if len(p.relations) < MAX_RELATIONS and r not in deja and not (r in PLACES and deja & PLACES):
                p.relations.append((r, choses[n].classe if r not in ("monte", "joue") else reliable(choses[n].classe)))
                choses[n].raconte = True
        from relations import VEHICULES, a_taire

        seuls = [e.boite for e in choses if reliable(e.classe) in VEHICULES and not e.raconte]
        for p in gens:
            if a_taire(p.boite, seuls):
                p.posture = None

    def donner_ages(self, image, gens):
        """Chaque visage va à la plus petite personne qui le contient dans sa moitié haute."""
        import cv2
        from PIL import Image

        from lecon3 import decouper

        # Une photo de téléphone fait 12 millions de points : on cherche les visages sur une copie réduite.
        e = min(1.0, VISAGES_COTE / max(image.shape[:2]))
        petite = cv2.resize(image, None, fx=e, fy=e, interpolation=cv2.INTER_AREA) if e < 1 else image
        self.visages.setInputSize((petite.shape[1], petite.shape[0]))
        _, trouves = self.visages.detect(petite)
        if trouves is None:
            return
        photo = Image.fromarray(image[:, :, ::-1])
        pris, portraits = set(), []
        for x, y, l, h in sorted((tuple(float(v) / e for v in f[:4]) for f in trouves), key=lambda f: -f[2] * f[3]):
            cx, cy = x + l / 2, y + h / 2
            possibles = [n for n, g in enumerate(gens) if n not in pris and g.boite[0] <= cx <= g.boite[2]
                         and g.boite[1] <= cy <= g.boite[1] + 0.6 * (g.boite[3] - g.boite[1])]
            if possibles:
                n = min(possibles, key=lambda n: taille(gens[n]))
                pris.add(n)
                if min(l, h) >= 32:
                    portraits.append((n, decouper(photo, (x, y, x + l, y + h))))
        for (n, _), age in zip(portraits, self.age.estimer_tous([v for _, v in portraits])):
            gens[n].age = age
