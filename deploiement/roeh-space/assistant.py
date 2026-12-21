"""Examen d'embauche de l'assistant : peut-il étiqueter les lieux et les postures ?

L'assistant (SigLIP 2, Google, licence Apache 2.0) préparera les photos des prochains
spécialistes de Roeh. Il est jugé ici sur des réponses vérifiées par des humains
(Open Images, validation). Les critères sont fixés avant de voir ses notes :
une étiquette qu'il maîtrise mal ne lui sera pas confiée.
"""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict

from PIL import Image

from examen import PHOTOS, telecharger
from lecon1 import reunir
from modele import ICI

DOSSIER = ICI / "donnees" / "assistant"
SOURCE = "https://storage.googleapis.com/openimages/"
FICHIERS = {
    "classes.csv": "v7/oidv7-class-descriptions.csv",
    "lieux.csv": "v7/oidv7-val-annotations-human-imagelabels.csv",
    "postures.csv": "v6/oidv6-validation-annotations-vrd.csv",
}
MODELE = "google/siglip2-so400m-patch14-384"

# Critères d'embauche, par étiquette
AUC_MIN, JUSTESSE_MIN = 0.90, 0.80
RAPPEL_MIN, PRECISION_MIN = 0.70, 0.70
EXEMPLES_MIN = 10

# Étiquette Open Images : (description pour l'assistant, français)
LIEUX = {
    "Beach": ("a beach", "à la plage"), "Kitchen": ("a kitchen", "dans une cuisine"),
    "Street": ("a street", "dans une rue"), "Park": ("a park", "dans un parc"),
    "Garden": ("a garden", "dans un jardin"), "Office": ("an office", "dans un bureau"),
    "Restaurant": ("a restaurant", "dans un restaurant"), "Classroom": ("a classroom", "dans une salle de classe"),
    "Forest": ("a forest", "dans une forêt"), "Mountain": ("a mountain landscape", "à la montagne"),
    "Desert": ("a desert", "dans un désert"), "Stadium": ("a stadium", "dans un stade"),
    "Living room": ("a living room", "dans un salon"), "Bedroom": ("a bedroom", "dans une chambre"),
    "Bathroom": ("a bathroom", "dans une salle de bains"), "Supermarket": ("a supermarket", "dans un supermarché"),
    "Library": ("a library", "dans une bibliothèque"), "Museum": ("a museum", "dans un musée"),
    "Playground": ("a playground", "dans une aire de jeux"), "Farm": ("a farm", "dans une ferme"),
    "Church": ("a church", "près d'une église"), "Gym": ("a gym", "dans une salle de sport"),
    "Airport": ("an airport", "dans un aéroport"), "Train station": ("a train station", "dans une gare"),
    "Swimming pool": ("a swimming pool", "à la piscine"), "Highway": ("a highway", "sur une autoroute"),
    "Lake": ("a lake", "au bord d'un lac"), "River": ("a river", "au bord d'une rivière"),
    "Snow": ("snow on the ground", "dans la neige"), "Underwater": ("an underwater scene", "sous l'eau"),
}
INTERIEURS = {"Kitchen", "Office", "Restaurant", "Classroom", "Living room", "Bedroom", "Bathroom", "Supermarket",
              "Library", "Museum", "Gym"}
EXTERIEURS = {"Beach", "Street", "Park", "Garden", "Forest", "Mountain", "Desert", "Playground", "Farm", "Highway",
              "Lake", "River"}
VOISINS = [{"Kitchen", "Living room", "Restaurant"}, {"Living room", "Bedroom", "Library"}, {"Library", "Museum"},
           {"Office", "Classroom", "Library"}]  # peuvent apparaître ensemble : on n'en déduit rien
PERSONNES = {"/m/04yx4", "/m/03bt1vf", "/m/01bl7v", "/m/05r655"}  # homme, femme, garçon, fille
POSTURES = {
    "/m/02wzbmj": ("standing still", "debout"), "/m/015c4z": ("sitting", "assis"),
    "/m/083mg": ("walking", "en train de marcher"), "/m/06h7j": ("running", "en train de courir"),
    "/m/0by3w": ("jumping in the air", "en train de sauter"), "/m/051_dmw": ("lying down", "allongé"),
}


def incompatibles(a, b):
    if a == b:
        return False
    if "Underwater" in (a, b):
        return True
    if a in INTERIEURS and b in INTERIEURS:
        return not any(a in v and b in v for v in VOISINS)
    return (a in INTERIEURS and b in EXTERIEURS) or (a in EXTERIEURS and b in INTERIEURS)


def deduire(avis):
    """Complète les réponses humaines d'une photo : une plage n'est pas une cuisine."""
    oui = [l for l, v in avis.items() if v == 1]
    return {**{l: 0 for l in LIEUX if any(incompatibles(l, o) for o in oui)}, **avis}


def choisir_lieux(par_cote, rng):
    """Pour chaque lieu, des photos où un humain a dit oui et d'autres où il a dit non."""
    with open(DOSSIER / "classes.csv", encoding="utf-8", newline="") as f:
        code = {r[0]: r[1] for r in csv.reader(f) if len(r) > 1 and r[1] in LIEUX}
    absents = sorted(set(LIEUX) - set(code.values()))
    if absents:
        print("Lieux absents d'Open Images :", ", ".join(absents))
    avis = defaultdict(lambda: ([], []))
    with open(DOSSIER / "lieux.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["LabelName"] in code:
                avis[code[r["LabelName"]]][float(r["Confidence"]) > 0.5].append(r["ImageID"])
    photos = defaultdict(dict)
    for lieu, (non, oui) in avis.items():
        photos_oui = set(oui)
        for i in set(non) | photos_oui:
            photos[i][lieu] = int(i in photos_oui)
    deduits = defaultdict(set)
    for i, d in photos.items():
        for lieu, v in deduire(d).items():
            if lieu not in d:
                deduits[lieu].add(i)
    choix = {}
    for lieu in LIEUX:
        non, oui = (sorted(set(x)) for x in avis[lieu])
        conflit = set(non) & set(oui)
        oui, non = ([i for i in x if i not in conflit] for x in (oui, non))
        non = rng.sample(non, min(par_cote, len(non)))  # d'abord les « non » humains, puis les déduits
        reste = sorted(deduits[lieu])
        non += rng.sample(reste, min(par_cote - len(non), len(reste)))
        if min(len(oui), len(non)) < EXEMPLES_MIN:
            print(f"{lieu} : pas assez d'exemples humains ({len(oui)} oui, {len(non)} non), non jugé")
            continue
        choix[lieu] = [(i, True) for i in rng.sample(oui, min(par_cote, len(oui)))] + \
                      [(i, False) for i in non]
    return choix


def choisir_postures(par_classe, rng):
    gens = defaultdict(set)
    with open(DOSSIER / "postures.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["RelationshipLabel"] == "is" and r["LabelName1"] in PERSONNES and r["LabelName2"] in POSTURES:
                boite = tuple(float(r[k]) for k in ("XMin1", "YMin1", "XMax1", "YMax1"))
                if (boite[2] - boite[0]) * (boite[3] - boite[1]) >= 0.01:
                    gens[(r["ImageID"], boite)].add(r["LabelName2"])
    par = defaultdict(list)
    for qui, postures in sorted(gens.items()):
        if len(postures) == 1:  # deux postures à la fois : on ne sait pas laquelle attendre
            par[next(iter(postures))].append(qui)
    return [(i, b, p) for p in POSTURES if len(par[p]) >= EXEMPLES_MIN
            for i, b in rng.sample(par[p], min(par_classe, len(par[p])))]


def decouper(image, boite, marge=0.15):
    l, h = image.size
    x1, y1, x2, y2 = boite
    mx, my = (x2 - x1) * marge, (y2 - y1) * marge
    return image.crop((max(0, x1 - mx) * l, max(0, y1 - my) * h, min(1, x2 + mx) * l, min(1, y2 + my) * h))


class Assistant:
    def __init__(self):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch = torch
        self.carte = "cuda" if torch.cuda.is_available() else "cpu"
        cache = ICI / "modeles" / "assistant"
        precision = torch.float16 if self.carte == "cuda" else torch.float32
        self.m = AutoModel.from_pretrained(MODELE, cache_dir=cache, dtype=precision).to(self.carte).eval()
        self.p = AutoProcessor.from_pretrained(MODELE, cache_dir=cache)

    def noter(self, images, textes):
        """Un score par image et par texte (plus haut = plus d'accord)."""
        entree = self.p(text=textes, images=images, padding="max_length", max_length=64,
                        truncation=True, return_tensors="pt").to(self.carte)
        entree["pixel_values"] = entree["pixel_values"].to(self.m.dtype)
        with self.torch.no_grad():
            return self.m(**entree).logits_per_image.float().cpu().tolist()


def par_lots(assistant, elements, ouvrir, textes, titre, lot=16):
    notes = []
    for n in range(0, len(elements), lot):
        notes += assistant.noter([ouvrir(e) for e in elements[n:n + lot]], textes)
        print(f"\r{titre} : {min(n + lot, len(elements))}/{len(elements)}", end="", flush=True)
    print()
    return notes


def auc(oui, non):
    """Chance qu'une photo « oui » soit mieux notée qu'une photo « non »."""
    return sum((a > b) + 0.5 * (a == b) for a in oui for b in non) / (len(oui) * len(non))


def meilleur_seuil(cas):
    def justesse(s):
        oui, non = ([n >= s for n, v in cas if v == x] for x in (True, False))
        return (sum(oui) / len(oui) + 1 - sum(non) / len(non)) / 2
    return max(sorted({n for n, _ in cas}), key=justesse)


def juger_lieu(cas):
    """Le seuil est réglé sur une moitié et jugé sur l'autre, puis l'inverse."""
    oui, non = ([c for c in cas if c[1] == v] for v in (True, False))
    moities = [oui[k::2] + non[k::2] for k in (0, 1)]
    bons = {True: 0, False: 0}
    for k in (0, 1):
        seuil = meilleur_seuil(moities[1 - k])
        for note, verite in moities[k]:
            bons[verite] += (note >= seuil) == verite
    return auc([n for n, _ in oui], [n for n, _ in non]), (bons[True] / len(oui) + bons[False] / len(non)) / 2


def bulletin(lieux, postures):
    ok = lambda b: "oui" if b else "**non**"
    s = ["# Examen d'embauche de l'assistant", "", f"Modèle : {MODELE}. Réponses de référence : humains, Open Images (validation).",
         "", "## Lieux", "",
         f"Pour être confié, un lieu doit avoir une séparation d'au moins {AUC_MIN:.0%} et une justesse d'au moins {JUSTESSE_MIN:.0%}.",
         "Hasard : 50 % dans les deux colonnes. Quand les « non » humains manquent, ils sont complétés par déduction "
         "(une photo de plage n'est pas une cuisine), ce qui rend l'examen plus facile pour ces lieux.", "",
         "| Lieu | Photos oui / non | Séparation | Justesse | Confié |", "|---|---|---|---|---|"]
    confies = []
    for lieu, cas in lieux.items():
        a, j = juger_lieu(cas)
        bon = a >= AUC_MIN and j >= JUSTESSE_MIN
        confies += [lieu] * bon
        oui = sum(v for _, v in cas)
        s.append(f"| {LIEUX[lieu][1]} | {oui} / {len(cas) - oui} | {a:.0%} | {j:.0%} | {ok(bon)} |")
    s += ["", f"**{len(confies)} lieux confiés sur {len(lieux)}.**", "", "## Postures", "",
          f"Pour être confiée, une posture doit avoir un rappel et une précision d'au moins {RAPPEL_MIN:.0%}.",
          f"Hasard : environ {1 / max(1, len({v for v, _ in postures})):.0%}.", "",
          "| En réalité | " + " | ".join(POSTURES[p][1] for p in POSTURES) + " | Rappel | Précision | Confiée |",
          "|---" * (len(POSTURES) + 4) + "|"]
    table = Counter(postures)
    total = {p: sum(n for (v, _), n in table.items() if v == p) for p in POSTURES}
    retenues = 0
    for p in POSTURES:
        if not total[p]:
            s.append(f"| {POSTURES[p][1]} | pas assez d'exemples |")
            continue
        # précision ramenée à un nombre égal d'exemples par posture
        part = {v: table[(v, p)] / total[v] for v in POSTURES if total[v]}
        rappel, precision = part[p], part[p] / max(1e-9, sum(part.values()))
        bon = rappel >= RAPPEL_MIN and precision >= PRECISION_MIN
        retenues += bon
        s.append(f"| {POSTURES[p][1]} ({total[p]}) | " + " | ".join(f"{table[(p, q)] / total[p]:.0%}" for q in POSTURES) +
                 f" | {rappel:.0%} | {precision:.0%} | {ok(bon)} |")
    s += ["", f"**{retenues} postures confiées sur {sum(n > 0 for n in total.values())}.**", "",
          "Avec quelques dizaines de photos par étiquette, une note peut bouger d'une dizaine de points : "
          "les cas proches de la limite seront regardés à la main."]
    return "\n".join(s) + "\n"


def main(par_classe, assistant=None):
    for nom, adresse in FICHIERS.items():
        if not telecharger(SOURCE + adresse, DOSSIER / nom):
            raise SystemExit("Téléchargement des annotations impossible.")
    rng = random.Random(7)
    lieux, postures = choisir_lieux(par_classe, rng), choisir_postures(par_classe, rng)
    voulues = sorted({i for c in lieux.values() for i, _ in c} | {i for i, _, _ in postures})
    la = set(reunir(voulues, DOSSIER, PHOTOS))
    ouvrir = lambda i: Image.open(DOSSIER / "images" / f"{i}.jpg").convert("RGB")
    assistant = assistant or Assistant()

    noms = list(lieux)
    photos = sorted({i for c in lieux.values() for i, _ in c} & la)
    notes = dict(zip(photos, par_lots(assistant, photos, ouvrir,
                                      [f"This is a photo of {LIEUX[n][0]}." for n in noms], "Lieux")))
    resultat_lieux = {n: [(notes[i][k], v) for i, v in lieux[n] if i in la] for k, n in enumerate(noms)}

    gens = [g for g in postures if g[0] in la]
    cles = list(POSTURES)
    notes = par_lots(assistant, gens, lambda g: decouper(ouvrir(g[0]), g[1]),
                     [f"This is a photo of a person {POSTURES[p][0]}." for p in cles], "Postures")
    resultat_postures = [(g[2], cles[max(range(len(cles)), key=n.__getitem__)]) for g, n in zip(gens, notes)]

    texte = bulletin(resultat_lieux, resultat_postures)
    sortie = ICI / "resultats" / "bulletin_assistant.md"
    sortie.parent.mkdir(exist_ok=True)
    sortie.with_name("assistant.json").write_text(json.dumps(
        {"lieux": resultat_lieux, "photos_lieux": lieux, "postures": postures}), encoding="utf-8")
    sortie.write_text(texte, encoding="utf-8")
    print(texte, "\nEnregistré :", sortie)
    return resultat_lieux, resultat_postures


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--par-classe", type=int, default=60)
    main(p.parse_args().par_classe)
