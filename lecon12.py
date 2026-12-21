"""Leçon 12 : donner le bon nom.

L'œil fait deux métiers, trouver et nommer, et le second est son point faible : 165 mots, et des confusions.
Ici un petit réseau apprend seulement à nommer une vignette, parmi tous les mots de mots.py.

1. Des vignettes encadrées par des humains (Open Images, partie « train »), des photos où un humain a confirmé
   un mot que personne n'a encadré (aubergine, furet...), et des cadres trouvés par l'œil lui-même.
2. Un grand professeur, SigLIP 2, donne son avis sur chaque vignette. L'élève suit moitié l'humain, moitié le professeur.
3. Une règle apprise pèse l'avis de l'œil et celui du nommeur (contrôle : partie « test » d'Open Images).
4. Le nommeur n'est gardé que si Roeh nomme juste plus souvent sans se tromper davantage.

L'examen se fait sur les photos « validation », qui ne servent ni au cours ni aux réglages.
Relancer la même commande reprend là où elle s'est arrêtée.
"""
import argparse
import csv
import gc
import heapq
import json
import random
import shutil
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen

import cv2
import numpy as np
import torch
from torch import nn

import assistant as A
import essai_nommeur as E
import examen
from lecon1 import telecharger_gros
from modele import ICI, charger
from mots import IDENTIQUES, NOMS, SANS_CADRE, convient, unique
from noms import PERSONNES, TOUT, famille
from nommeur import AUTRE, FAMILLE, RANG, Nommeur, alleger, choisir, construire, entree, juger, propositions, vignette
from recit import Roeh
from scene import AFFIRMER_A_DEUX, iou

COURS = ICI / "donnees" / "lecon12"
MODELES, RESULTATS = ICI / "modeles", ICI / "resultats"
SORTIE = MODELES / "nommeur.pt"
SOURCE = "https://storage.googleapis.com/openimages/"
PHOTOS = "https://open-images-dataset.s3.amazonaws.com/{}/{}.jpg"
PAR_NOM, PAR_MOT, LIBRES, PAR_CONTROLE = 150, 130, 9000, 12
SURFACE, GRAND, LARGE = 0.01, 400, 0.35  # taille et marge des vignettes gardées : de quoi varier le cadrage
EPOQUES, LOT = 5, 48  # à 96, la mémoire de la carte (8 Go) déborde et tout devient 30 fois plus lent
# Ce que le professeur peut répondre d'autre : l'élève apprend que ce n'est aucun de nos mots.
RIEN = ["person", "human face", "human hand", "human hair", "human leg", "wall", "floor", "grass", "sky", "ground", "blurry background",
        "text", "building", "house", "car wheel", "tire", "license plate", "shelf", "window blind", "diaper", "brassiere", "swimwear",
        "kitchen countertop", "seat belt", "traffic sign", "band-aid", "bathroom bidet", "drawer", "paper", "food on a plate"]
PHRASES = ("a photo of a {}.", "a close-up photo of a {}.", "a {} in a photo.")


def ouvrir(chemin):
    return cv2.imdecode(np.fromfile(chemin, np.uint8), 1)


def chercher(url):
    for _ in range(4):
        try:
            with urlopen(url, timeout=40) as r:
                im = cv2.imdecode(np.frombuffer(r.read(), np.uint8), 1)
            if im is not None:
                return im
        except OSError:
            pass
    return None


def priorite(ident):
    """Au hasard mais toujours pareil : une photo choisie pour un mot l'est aussi pour les autres, on télécharge moins."""
    return zlib.crc32(ident.encode()) / 2 ** 32


def codes_encadres():
    if not examen.telecharger(examen.CSV + "class-descriptions-boxable.csv", examen.BASE / "class-descriptions-boxable.csv"):
        raise SystemExit("Liste des classes introuvable.")
    with open(examen.BASE / "class-descriptions-boxable.csv", encoding="utf-8") as f:
        return {c: unique(n) for c, n in csv.reader(f) if unique(n) in RANG}


def codes_des_mots(mots):
    voulus = {m.lower(): m for m in mots}
    with open(A.DOSSIER / "classes.csv", encoding="utf-8", newline="") as f:
        return {r[0]: voulus[r[1].lower()] for r in csv.reader(f) if len(r) > 1 and r[1].lower() in voulus}


def lignes(fichier):
    """Lecture rapide d'un très gros fichier : aucun champ utile ne contient de virgule."""
    with open(fichier, encoding="utf-8") as f:
        col = {n: k for k, n in enumerate(next(f).rstrip("\n").split(","))}
        for l in f:
            yield col, l.rstrip("\n").split(",")


def choisir_cadres(fichier, par_nom, ici=()):
    """{photo: [(nom, boîte)]}, par_nom photos pour chaque nom, d'abord celles qui sont déjà sur l'ordinateur."""
    code, tas, vus, courant = codes_encadres(), defaultdict(list), set(), None
    for col, r in lignes(fichier):
        n = code.get(r[col["LabelName"]])
        i = r[col["ImageID"]]
        if i != courant:
            courant, vus, p = i, set(), priorite(i) - (i in ici)
        if n is None or n in vus or r[col["IsGroupOf"]] == "1" or r[col["IsInside"]] == "1" or r[col["IsDepiction"]] == "1":
            continue
        b = tuple(float(r[col[k]]) for k in ("XMin", "YMin", "XMax", "YMax"))
        if (b[2] - b[0]) * (b[3] - b[1]) < SURFACE:
            continue
        vus.add(n)
        t = tas[n]
        if len(t) < par_nom:
            heapq.heappush(t, (-p, i, b))
        elif -p > t[0][0]:
            heapq.heapreplace(t, (-p, i, b))
    par = defaultdict(list)
    for n, t in tas.items():
        for _, i, b in t:
            par[i].append((n, b))
    return dict(par)


def choisir_mots(fichier):
    """{photo: [mot]} : un humain a confirmé que la chose est sur la photo, sans dire où."""
    code, tas = codes_des_mots(SANS_CADRE), defaultdict(dict)
    for col, r in lignes(fichier):
        m = code.get(r[col["LabelName"]])
        if m and float(r[col["Confidence"]]) > 0.5:
            tas[m][r[col["ImageID"]]] = 1
    par = defaultdict(list)
    for m, ids in tas.items():
        for i in sorted(ids, key=priorite)[:PAR_MOT]:
            par[i].append(m)
    rares = [f"{m} ({len(tas[m])})" for m in SANS_CADRE if len(tas[m]) < 40]
    print(len(tas), "mots sans cadre. Peu de photos :", ", ".join(rares) or "aucun")
    return dict(par)


def choix():
    """Les photos du cours et du contrôle. Les gros fichiers (2 à 3 Go) sont vidés une fois lus."""
    memo = COURS / "choix.json"
    if memo.exists():
        return json.loads(memo.read_text())
    ici = {p.stem for p in (ICI / "donnees" / "lecon1" / "images").glob("*.jpg")}

    def lire(nom, url, f):
        partie = COURS / f"{nom}.json"
        if not partie.exists():
            brut = COURS / f"{nom}.csv"
            if not brut.exists():
                telecharger_gros(SOURCE + url, brut)
            print("Lecture :", nom, "(quelques minutes)...", flush=True)
            partie.write_text(json.dumps(f(brut)))
            if nom != "verifies":
                brut.unlink()
        return json.loads(partie.read_text())

    d = {"cadres": lire("cadres", "v6/oidv6-train-annotations-bbox.csv", lambda f: choisir_cadres(f, PAR_NOM, ici)),
         "mots": lire("mots", "v7/oidv7-train-annotations-human-imagelabels.csv", choisir_mots)}
    # Contrôle : toutes les boîtes des photos choisies, et ce que des humains ont vérifié sur chacune.
    test = COURS / "test.csv"
    if not test.exists():
        telecharger_gros(SOURCE + "v5/test-annotations-bbox.csv", test)
    d["controle"] = sorted(choisir_cadres(test, PAR_CONTROLE))
    verifies = COURS / "verifies.csv"
    if not verifies.exists():
        telecharger_gros(SOURCE + "v7/oidv7-test-annotations-human-imagelabels.csv", verifies)
    deja = set(ici)
    d["libres"] = sorted(deja - set(d["cadres"]), key=priorite)[:LIBRES]
    memo.write_text(json.dumps(d))
    print({k: len(v) for k, v in d.items()})
    return d


class Paquet:
    """Toutes les vignettes dans un seul fichier : Windows est lent avec cent mille petits fichiers."""

    def __init__(self, nom):
        self.bin, self.index, self.l = COURS / f"{nom}.bin", COURS / f"{nom}.jsonl", []
        if self.index.exists():
            for l in self.index.read_text(encoding="utf-8").splitlines():
                try:
                    self.l.append(json.loads(l))
                except ValueError:
                    break  # ligne coupée par une interruption
            self.index.write_text("".join(json.dumps(x) + "\n" for x in self.l), encoding="utf-8")
            with open(self.bin, "ab") as f:
                f.truncate(self.l[-1]["ou"] + self.l[-1]["long"] if self.l else 0)
        self.faites = {x["photo"] for x in self.l}

    def ajouter(self, fiches):
        """fiches : [(octets ou None, informations)]"""
        with open(self.bin, "ab") as f:
            ou = f.seek(0, 2)
            neuves = []
            for octets, infos in fiches:
                f.write(octets or b"")
                neuves.append({**infos, "ou": ou, "long": len(octets or b"")})
                ou += len(octets or b"")
        with open(self.index, "a", encoding="utf-8") as f:
            f.write("".join(json.dumps(x) + "\n" for x in neuves))
        self.l += neuves


def emballer(im, b):
    """(la vignette large, où se trouve la chose dedans), b de 0 à 1."""
    from nommeur import cadre

    h, l = im.shape[:2]
    p = (b[0] * l, b[1] * h, b[2] * l, b[3] * h)
    x1, y1, x2, y2 = cadre(p, l, h, LARGE)
    dedans = [(p[0] - x1) / (x2 - x1), (p[1] - y1) / (y2 - y1), (p[2] - x1) / (x2 - x1), (p[3] - y1) / (y2 - y1)]
    return cv2.imencode(".jpg", vignette(im, p, GRAND, LARGE), [1, 92])[1].tobytes(), [round(v, 4) for v in dedans]


def vignettes(d):
    """Réunit les trois sortes de vignettes. genre : h (nom humain), m (mot confirmé, cadre à choisir), l (libre)."""
    locales = ICI / "donnees" / "lecon1" / "images"

    def photo(i):
        return ouvrir(locales / f"{i}.jpg") if (locales / f"{i}.jpg").exists() else chercher(PHOTOS.format("train", i))

    def lots(ids, n):
        for k in range(0, len(ids), n):
            yield ids[k:k + n], min(k + n, len(ids))

    p = Paquet("humains")

    def une(i):
        im = photo(i)
        return [(None, {"photo": i})] if im is None else [(o, {"photo": i, "nom": n, "dans": z}) for n, b in d["cadres"][i] for o, z in [emballer(im, b)]]

    reste = [i for i in sorted(d["cadres"]) if i not in p.faites]
    with ThreadPoolExecutor(24) as ex:
        for lot, fait in lots(reste, 480):
            p.ajouter([x for fiches in ex.map(une, lot) for x in fiches])
            print(f"\rVignettes encadrées : {fait}/{len(reste)} photos", end="", flush=True)
        print()
        manque = sum(x["long"] == 0 for x in p.l)
        if manque > 0.1 * len(d["cadres"]):
            raise SystemExit("Trop de photos manquent : vérifie la connexion.")

        for nom, ids, modele, conf, maximum in (("mots", sorted(d["mots"]), "yolov8x-oiv7.pt", 0.05, 4), ("libres", d["libres"], "iris_v3.pt", 0.05, 3)):
            q = Paquet(nom)
            reste = [i for i in ids if i not in q.faites]
            if not reste:
                continue
            yeux, carte = charger(MODELES / modele)
            for lot, fait in lots(reste, 48):
                images = [(i, im) for i, im in zip(lot, ex.map(photo, lot)) if im is not None]
                fiches = [(None, {"photo": i}) for i in set(lot) - {i for i, _ in images}]
                for k in range(0, len(images), 8):
                    for (i, im), r in zip(images[k:k + 8], yeux.predict([im for _, im in images[k:k + 8]], conf=conf, device=carte, verbose=False)):
                        boites = []
                        for b, c in sorted(zip(r.boxes.xyxyn.tolist(), r.boxes.cls.tolist()), key=lambda x: (x[0][0] - x[0][2]) * (x[0][3] - x[0][1])):
                            n = r.names[int(c)]
                            if n in PERSONNES or n.startswith("Human") or (b[2] - b[0]) * (b[3] - b[1]) < SURFACE or any(iou(b, x) > 0.6 for x in boites):
                                continue
                            boites.append(b)
                        if nom == "mots":
                            boites = boites[:maximum - 1] + [(0, 0, 1, 1)]
                        else:
                            random.Random(i).shuffle(boites)
                            boites = boites[:maximum]
                        infos = {"mots": d["mots"][i]} if nom == "mots" else {}
                        fiches += [(o, {"photo": i, "dans": z, **infos}) for b in boites for o, z in [emballer(im, b)]] or [(None, {"photo": i})]
                q.ajouter(fiches)
                print(f"\rVignettes « {nom} » : {fait}/{len(reste)} photos", end="", flush=True)
            print()
            del yeux
            gc.collect()
            torch.cuda.empty_cache()


def lire_vignette(nom, x):
    with open(COURS / f"{nom}.bin", "rb") as f:
        f.seek(x["ou"])
        return cv2.imdecode(np.frombuffer(f.read(x["long"]), np.uint8), 1)


def droite(z, marge=0.15):
    """Le cadrage normal dans la vignette large."""
    return [max(0, z[0] - marge * (z[2] - z[0])), max(0, z[1] - marge * (z[3] - z[1])),
            min(1, z[2] + marge * (z[2] - z[0])), min(1, z[3] + marge * (z[3] - z[1]))]


def rogner(im, z, cote):
    h, l = im.shape[:2]
    x1, y1 = min(int(z[0] * l), l - 8), min(int(z[1] * h), h - 8)
    z = im[y1:max(y1 + 8, round(z[3] * h)), x1:max(x1 + 8, round(z[2] * l))]
    return cv2.resize(z, (cote, cote), interpolation=cv2.INTER_AREA if z.shape[0] > cote else cv2.INTER_LINEAR)


class Professeur:
    """SigLIP 2 et tous ses mots, ramenés aux nôtres."""

    def __init__(self):
        self.a = A.Assistant()
        mots = [*NOMS, *IDENTIQUES, *RIEN]
        self.vers = torch.tensor([RANG.get(unique(m), AUTRE) for m in mots], device=self.a.carte)
        propre = lambda m: m.lower().split(" (")[0] + {"(ball)": " ball", "(plant)": " plant", "(bird)": " bird", "(animal)": " animal", "(tool)": " tool",
                                                       "(food)": " food"}.get(m.lower()[m.lower().find("("):] if "(" in m else "", "")
        t = 0
        with torch.no_grad():
            for phrase in PHRASES:
                textes = [phrase.format(propre(m)) for m in mots]
                t = t + torch.cat([E.Nommeur._net(self.a.m.get_text_features(**self.a.p(
                    text=textes[k:k + 64], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(self.a.carte)))
                    for k in range(0, len(textes), 64)])
            self.t = t / t.norm(dim=-1, keepdim=True)
            self.echelle = float(self.a.m.logit_scale.exp())
        self.cote = self.a.m.config.vision_config.image_size

    @torch.inference_mode()
    def regarder(self, images):
        """Un vecteur par vignette (BGR, déjà au bon format)."""
        x = torch.from_numpy(np.stack(images)).to(self.a.carte).flip(-1).permute(0, 3, 1, 2).to(self.a.m.dtype) / 127.5 - 1
        return E.Nommeur._net(self.a.m.get_image_features(pixel_values=x))

    def nommer(self, vecteurs):
        """Probabilité de chacun de nos noms, puis de « autre »."""
        p = (vecteurs.to(self.a.carte).float() @ self.t.T * self.echelle).softmax(1)
        return torch.zeros(len(p), AUTRE + 1, device=p.device).index_add_(1, self.vers, p)


def lecon_du_professeur():
    """L'avis du professeur sur chaque vignette, gardé par morceaux."""
    avis, prof = {}, None
    for nom in ("humains", "mots", "libres"):
        l = [x for x in Paquet(nom).l if x["long"]]
        morceaux = []
        for k in range(0, len(l), 4096):
            f = COURS / f"avis_{nom}_{k}.npy"
            if not f.exists():
                prof = prof or Professeur()
                v = []
                with ThreadPoolExecutor(6) as ex:
                    ims = ex.map(lambda x: rogner(lire_vignette(nom, x), droite(x["dans"]), prof.cote), l[k:k + 4096])
                    lot = []
                    for n, im in enumerate(ims, 1):
                        lot.append(im)
                        if len(lot) == 24 or n == len(l[k:k + 4096]):
                            v.append(prof.nommer(prof.regarder(lot)).half().cpu())
                            lot = []
                            print(f"\rProfesseur, {nom} : {k + n}/{len(l)}", end="", flush=True)
                with open(f.with_suffix(".tmp"), "wb") as s:
                    np.save(s, torch.cat(v).numpy())
                f.with_suffix(".tmp").replace(f)
            morceaux.append(np.load(f))
        print()
        avis[nom] = (l, np.concatenate(morceaux) if morceaux else np.zeros((0, AUTRE + 1), np.float16))
    prof = None
    gc.collect()
    torch.cuda.empty_cache()
    return avis


def reponses(avis):
    """(vignettes, ce que l'élève doit répondre) : moitié l'humain, moitié le professeur."""
    v, cibles, bilan = [], [], Counter()
    l, p = avis["humains"]
    for x, q in zip(l, p.astype(np.float32)):
        ok = FAMILLE[x["nom"]]
        part = q[ok].sum()
        if len(ok) > 1:  # « oiseau » : le professeur précise lequel
            if part < 0.02:
                bilan["écartées"] += 1
                continue
            t = np.zeros_like(q)
            t[ok] = q[ok] / part
        else:
            if part < 0.002 and q.max() > 0.9:  # il voit tout autre chose au milieu du cadre
                bilan["écartées"] += 1
                continue
            t = 0.5 * q
            t[ok[0]] += 0.5
        v.append(("humains", x))
        cibles.append(t)
        bilan["humain et professeur"] += 1
    l, p = avis["mots"]
    groupes = defaultdict(list)
    for x, q in zip(l, p.astype(np.float32)):
        for m in x["mots"]:
            groupes[x["photo"], m].append((float(q[FAMILLE[m]].sum()), id(x), x, q))
    for (_, m), g in groupes.items():
        note, _, x, q = max(g, key=lambda c: c[:2])
        if note < 0.1:
            bilan["mot introuvable"] += 1
            continue
        t = 0.5 * q
        t[RANG[m]] += 0.5
        v.append(("mots", x))
        cibles.append(t)
        bilan["mot confirmé"] += 1
    l, p = avis["libres"]
    for x, q in zip(l, p.astype(np.float32)):
        v.append(("libres", x))
        cibles.append(q)
        bilan["professeur seul"] += 1
    print(dict(bilan))
    t = torch.from_numpy(np.stack(cibles))
    return v, (t / t.sum(1, keepdim=True)).half()


class Vignettes(torch.utils.data.Dataset):
    """Rien de lourd ici : sous Windows, chaque lecteur reçoit une copie de cet objet."""

    def __init__(self, v):
        self.f = {n: str(COURS / f"{n}.bin") for n in ("humains", "mots", "libres")}
        self.n = np.array([list(self.f).index(n) for n, _ in v], np.int8)
        self.ou = np.array([[x["ou"], x["long"]] for _, x in v], np.int64)
        self.z = np.array([x["dans"] for _, x in v], np.float32)

    def __len__(self):
        return len(self.n)

    def __getitem__(self, k):
        with open(list(self.f.values())[self.n[k]], "rb") as f:
            f.seek(int(self.ou[k, 0]))
            im = cv2.imdecode(np.frombuffer(f.read(int(self.ou[k, 1])), np.uint8), 1)
        r, z = np.random.default_rng(), self.z[k]
        l, h = z[2] - z[0], z[3] - z[1]
        # L'œil encadre rarement aussi bien qu'un humain.
        z = [max(0, z[0] - r.uniform(-0.08, 0.33) * l), max(0, z[1] - r.uniform(-0.08, 0.33) * h),
             min(1, z[2] + r.uniform(-0.08, 0.33) * l), min(1, z[3] + r.uniform(-0.08, 0.33) * h)]
        if r.random() < 0.25:  # petite et floue, comme au fond d'une photo
            im = rogner(im, z, int(r.integers(40, 130)))
            z = [0, 0, 1, 1]
        im = rogner(im, z, 240)
        if r.random() < 0.5:
            im = im[:, ::-1]
        if r.random() < 0.6:
            im = cv2.convertScaleAbs(im, alpha=r.uniform(0.6, 1.4), beta=r.uniform(-25, 25))
        if r.random() < 0.08:
            im = cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        return torch.from_numpy(im.copy()), k


def un_fil(_):
    cv2.setNumThreads(1)  # quatre lecteurs qui prennent chacun tous les cœurs se gênent
    torch.set_num_threads(1)


def entrainer(v, cibles, pre_entraine=True, travailleurs=4):
    from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

    fini, suivi = COURS / "eleve.pt", COURS / "suivi.pt"
    if fini.exists():
        return torch.load(fini, map_location="cpu", weights_only=True)
    import time

    carte = "cuda" if torch.cuda.is_available() else "cpu"
    if carte == "cuda":  # plutôt une erreur nette qu'un débordement silencieux dans la mémoire de l'ordinateur
        torch.cuda.set_per_process_memory_fraction(0.85)
        torch.backends.cudnn.benchmark = True
    torch.manual_seed(12)
    m = construire(pre_entraine).to(carte, memory_format=torch.channels_last)
    charge = torch.utils.data.DataLoader(Vignettes(v), batch_size=LOT, shuffle=True, drop_last=True, num_workers=travailleurs, worker_init_fn=un_fil,
                                         persistent_workers=travailleurs > 0, pin_memory=carte == "cuda")
    opt = torch.optim.AdamW([{"params": m.features.parameters(), "lr": 4e-4}, {"params": m.classifier.parameters(), "lr": 1.5e-3}], weight_decay=0.03)
    rythme = torch.optim.lr_scheduler.OneCycleLR(opt, [4e-4, 1.5e-3], total_steps=EPOQUES * len(charge), pct_start=0.1)
    echelle = torch.amp.GradScaler(enabled=carte == "cuda")
    lisse = AveragedModel(m, multi_avg_fn=get_ema_multi_avg_fn(0.9995), use_buffers=True)
    debut = 0
    if suivi.exists():
        s = torch.load(suivi, map_location=carte, weights_only=True)
        for o, n in ((m, "m"), (lisse, "lisse"), (opt, "opt"), (rythme, "rythme"), (echelle, "echelle")):
            o.load_state_dict(s[n])
        debut = s["epoque"]
        print("Je reprends après l'époque", debut)
    cibles = cibles.to(carte)
    print(f"{len(v)} vignettes, {AUTRE} noms.")
    for e in range(debut, EPOQUES):
        m.train()
        somme, debut_epoque = 0.0, time.time()
        attente = 0.0
        pret = time.time()
        for n, (x, k) in enumerate(charge, 1):
            attente += time.time() - pret
            t = cibles[k.to(carte)].float()
            with torch.autocast(carte, enabled=carte == "cuda"):
                y = m(entree(x, carte).contiguous(memory_format=torch.channels_last))
            perte = nn.functional.cross_entropy(y.float(), t)
            opt.zero_grad()
            echelle.scale(perte).backward()
            echelle.unscale_(opt)
            nn.utils.clip_grad_norm_(m.parameters(), 2.0)
            echelle.step(opt)
            echelle.update()
            rythme.step()
            lisse.update_parameters(m)
            somme += float(perte.detach())
            pret = time.time()
            if n % 20 == 0:
                print(f"\rÉpoque {e + 1}/{EPOQUES} : {n}/{len(charge)}, {n * LOT / (time.time() - debut_epoque):.0f} vignettes/s, attente des photos {attente / (time.time() - debut_epoque):.0%}", end="", flush=True)
        print(f"\rÉpoque {e + 1}/{EPOQUES} : perte {somme / max(1, len(charge)):.3f}, {(time.time() - debut_epoque) / 60:.0f} min", flush=True)
        torch.save({"m": m.state_dict(), "lisse": lisse.state_dict(), "opt": opt.state_dict(), "rythme": rythme.state_dict(),
                    "echelle": echelle.state_dict(), "epoque": e + 1}, suivi.with_suffix(".tmp"))
        suivi.with_suffix(".tmp").replace(suivi)
    poids = alleger(lisse.module.state_dict())
    torch.save(poids, fini)
    return poids


def controle(d):
    """(photos, {photo: [(nom, boîte)]}, {photo: noms vérifiés absents})"""
    images = COURS / "controle"
    images.mkdir(exist_ok=True)

    def une(i):
        if (images / f"{i}.jpg").exists():
            return True
        im = chercher(PHOTOS.format("test", i))
        if im is not None:
            cv2.imencode(".jpg", im, [1, 93])[1].tofile(images / f"{i}.jpg")
        return im is not None

    with ThreadPoolExecutor(24) as ex:
        bons = {i for i, ok in zip(d["controle"], ex.map(une, d["controle"])) if ok}
    vrais, absents = verites(bons, COURS / "test.csv", COURS / "verifies.csv")
    return {i: images / f"{i}.jpg" for i in sorted(bons)}, vrais, absents


def verites(photos, boites, verifies):
    """Les cadres humains, et les noms dont un humain a dit qu'ils ne sont pas sur la photo."""
    code, vrais, absents = codes_encadres(), defaultdict(list), defaultdict(set)
    for col, r in lignes(boites):
        n = code.get(r[col["LabelName"]])
        if n and r[col["ImageID"]] in photos:
            vrais[r[col["ImageID"]]].append((n, tuple(float(r[col[k]]) for k in ("XMin", "YMin", "XMax", "YMax")), r[col["IsGroupOf"]] == "1"))
    code = {**codes_des_mots(NOMS), **code}
    for col, r in lignes(verifies):
        if r[col["ImageID"]] in photos and float(r[col["Confidence"]]) < 0.5 and r[col["LabelName"]] in code:
            absents[r[col["ImageID"]]].add(code[r[col["LabelName"]]])
    return vrais, absents


def verdict(nom, b, vrais, absents):
    """(juste ?, poids) ou None quand les réponses humaines ne permettent pas de juger. b de 0 à 1.

    Open Images ne signale pas tout. Un nom jamais vérifié sur la photo compte pour un quart de faute.
    """
    nom = unique(nom)
    la = [(iou(b, x), n, g) for n, x, g in vrais]
    accords = [convient(nom, n) for r, n, g in la if r >= 0.5]
    if True in accords:
        return True, 1.0
    if any(convient(nom, n) for r, n, g in la if g and r > 0):
        return None  # « un tas de pommes » : impossible de juger une pomme
    if None in accords:
        return None
    if accords:
        return False, 1.0
    present = any(convient(nom, n) for _, n, _ in la)
    return False, 1.0 if present or nom in absents else 0.25


def observer(roeh, photos):
    """Ce que les yeux proposent et ce qu'en pense le nommeur : [(photo, Vu avec boîte de 0 à 1, avis, part)]."""
    sortie = []
    for k, (i, f) in enumerate(photos.items(), 1):
        im = ouvrir(f)
        h, l = im.shape[:2]
        _, choses, avis, parts = roeh.nommeur.interroger(im, roeh.yeux(im))
        for v, a, s in zip(choses, avis, parts):
            v.boite = (v.boite[0] / l, v.boite[1] / h, v.boite[2] / l, v.boite[3] / h)
            sortie.append((i, v, np.array(a, np.float32), s))
        if k % 100 == 0:
            print(f"\rObservation : {k}/{len(photos)}", end="", flush=True)
    print()
    return sortie


def apprendre_regles(vues, vrais, absents):
    """Une régression par cas : quelle chance ce nom a-t-il d'être juste ?"""
    lots = defaultdict(lambda: ([], [], []))
    for i, v, a, s in vues:
        for n, cas, x in propositions(v, a, s):
            j = verdict(n, v.boite, vrais[i], absents[i])
            if j:
                for l, y in zip(lots[cas], (x, float(j[0]), j[1])):
                    l.append(y)
    regles = []
    for cas in range(4):
        x, y, p = (torch.tensor(l, dtype=torch.float64) for l in lots[cas])
        if len(y) < 30:
            regles.append([-3.0, 0.5, 0.5, -1.0, 0.0, 0.0, 0.0])
            continue
        w = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
        o = torch.optim.LBFGS([w], max_iter=300, line_search_fn="strong_wolfe")

        def perte():
            o.zero_grad()
            e = (nn.functional.binary_cross_entropy_with_logits(x @ w, y, p, reduction="sum") + 0.5 * (w[1:] ** 2).sum()) / len(y)
            e.backward()
            return e

        o.step(perte)
        regles.append([round(float(c), 4) for c in w])
    return regles


def bilan(annonces, vrais, absents, ids):
    """annonces : {photo: [(nom, boîte de 0 à 1)]}. Compteurs par famille et par sorte de mot."""
    c = defaultdict(Counter)
    for i in ids:
        for nom, b in annonces.get(i, ()):
            j = verdict(nom, b, vrais[i], absents[i])
            if j:
                for g in (famille(nom), "tous"):
                    c[g]["dit"] += j[1]
                    c[g]["dit juste"] += j[0] * j[1]
        for n, b, groupe in vrais[i]:
            if groupe or (b[2] - b[0]) * (b[3] - b[1]) < 0.02:
                continue
            la = [nom for nom, x in annonces.get(i, ()) if iou(x, b) >= 0.5]
            avis = [convient(x, n) for x in la]
            etat = "juste" if True in avis else "vague" if None in avis else "faux" if la else "se tait"
            for g in (famille(n), "tous", "mots connus de l'œil" if n in TOUT else "mots nouveaux"):
                c[g]["n"] += 1
                c[g][etat] += 1
    return c


def anciennes(roeh, photos):
    """Ce que Roeh annonçait sans le nommeur."""
    d = {}
    for i, f in photos.items():
        im = ouvrir(f)
        h, l = im.shape[:2]
        surs, _ = roeh.trier(roeh.yeux(im))
        d[i] = [(v.classe, (v.boite[0] / l, v.boite[1] / h, v.boite[2] / l, v.boite[3] / h)) for v in surs if v.classe not in PERSONNES]
    return d


def nouvelles(vues, regles):
    from nommeur import une_par_place
    from scene import Vu, sans_morceaux

    par = defaultdict(list)
    for i, v, a, s in vues:
        n, p = choisir(juger(v, a, s, regles), AFFIRMER_A_DEUX)
        par[i].append(Vu(n, p, v.boite))
    return {i: [(v.classe, v.boite) for v in sans_morceaux(une_par_place(l)) if v.score >= AFFIRMER_A_DEUX[famille(v.classe)]] for i, l in par.items()}


def tableau(avant, apres):
    pc = lambda a, b: f"{a / b:.0%}" if b else "-"
    s = ["| Choses encadrées par des humains | Combien | Nomme juste, avant | après | Se trompe, avant | après | A raison quand il parle, avant | après |",
         "|---|---|---|---|---|---|---|---|"]
    for g in ("tous", "Animaux", "Objets", "mots connus de l'œil", "mots nouveaux"):
        a, b = avant[g], apres[g]
        s.append(f"| {g} | {b['n']} | {pc(a['juste'], a['n'])} | {pc(b['juste'], b['n'])} | {pc(a['faux'], a['n'])} | {pc(b['faux'], b['n'])} | "
                 f"{pc(a['dit juste'], a['dit'])} | {pc(b['dit juste'], b['dit'])} |")
    return s


def examen_des_noms(nommeur):
    """Le même examen que l'essai du professeur : le cadre humain est donné, il faut seulement nommer."""
    ou, par, _ = E.annotations()
    cas = [(i, n, b) for i, l in par.items() for n, b in l if unique(n) in RANG]
    random.Random(12).shuffle(cas)
    compte, c = Counter(), defaultdict(Counter)
    for i, n, b in cas:
        if compte[n] >= E.PAR_CLASSE:
            continue
        compte[n] += 1
        im = ouvrir(ou[i])
        h, l = im.shape[:2]
        a = nommeur.avis(im, [(b[0] * l, b[1] * h, b[2] * l, b[3] * h)])[0]
        rang = [NOMS[k] for k in np.argsort(a[:AUTRE])[::-1][:3]]
        bon = lambda x: convient(x, n) is not False or E.meme(x, n)
        for g in ("tous", "mots connus de l'œil" if n in TOUT else "mots nouveaux"):
            c[g]["n"] += 1
            c[g]["1er"] += bon(rang[0])
            c[g]["3"] += any(map(bon, rang))
    return c


def main(travailleurs):
    COURS.mkdir(parents=True, exist_ok=True)
    d = choix()
    if not (COURS / "eleve.pt").exists():
        vignettes(d)
        v, cibles = reponses(lecon_du_professeur())
        entrainer(v, cibles, travailleurs=travailleurs)
        del v, cibles
        gc.collect()
        torch.cuda.empty_cache()
    candidat = COURS / "candidat.pt"
    fiche = {"noms": NOMS, "poids": torch.load(COURS / "eleve.pt", map_location="cpu", weights_only=True), "temperature": 1.0}
    torch.save(fiche, candidat)
    roeh = Roeh(MODELES / "roeh")
    roeh.nommeur = Nommeur(candidat, roeh.oeil.carte)
    photos, vrais, absents = controle(d)
    vues = observer(roeh, photos)
    # Réglé sur une moitié, jugé sur l'autre, puis l'inverse.
    ids = sorted(photos)
    avant, apres = anciennes(roeh, photos), {}
    for k in (0, 1):
        cours = set(ids[k::2])
        regles = apprendre_regles([x for x in vues if x[0] in cours], vrais, absents)
        apres.update(nouvelles([x for x in vues if x[0] not in cours], regles))
    a, b = bilan(avant, vrais, absents, ids), bilan(apres, vrais, absents, ids)
    part = lambda c, g, x, y: c[g][x] / max(1, c[g][y])
    garde = (part(b, "tous", "juste", "n") > part(a, "tous", "juste", "n") + 0.03
             and all(part(b, g, "dit juste", "dit") >= part(a, g, "dit juste", "dit") - 0.01 for g in ("tous", "Animaux", "Objets"))
             and part(b, "mots connus de l'œil", "juste", "n") >= part(a, "mots connus de l'œil", "juste", "n") - 0.01)
    fiche["regles"] = apprendre_regles(vues, vrais, absents)
    torch.save(fiche, candidat)
    roeh.nommeur = Nommeur(candidat, roeh.oeil.carte)
    s = ["# Bulletin de la leçon 12 : donner le bon nom", "",
         f"{len(NOMS)} noms, {candidat.stat().st_size / 1e6:.1f} Mo. Un nom plus général mais vrai (« oiseau » pour un moineau) compte comme juste.", "",
         f"## Contrôle, qui décide : {len(ids)} photos", "", *tableau(a, b), "",
         "Décision : **le nommeur est gardé.**" if garde else "Décision : **le nommeur n'est pas gardé.**", "", "Règles : " + json.dumps(fiche["regles"]), ""]
    # Examen, sur d'autres photos
    ou, par, _ = E.annotations()
    ex = {i: ou[i] for i in sorted(par)}
    vx, ax = verites(set(ex), examen.BASE / "validation-annotations-bbox.csv", A.DOSSIER / "lieux.csv")
    s += [f"## Examen : {len(ex)} photos jamais utilisées", "",
          *tableau(bilan(anciennes(roeh, ex), vx, ax, ex), bilan(nouvelles(observer(roeh, ex), fiche["regles"]), vx, ax, ex)), ""]
    n = examen_des_noms(roeh.nommeur)
    s += ["## Nommer seulement, sans jamais se taire", "", "| | Combien | Juste | Dans ses 3 premiers |", "|---|---|---|---|"]
    s += [f"| {g} | {x['n']} | {x['1er'] / x['n']:.0%} | {x['3'] / x['n']:.0%} |" for g, x in n.items()]
    s += ["", "## Les 16 photos du test", ""]
    for k, i in enumerate(E.SEIZE, 1):
        if i in ou:
            from recit import raconter

            s.append(f"{k}. {raconter(*roeh.regarder(ouvrir(ou[i])))}")
    texte = "\n".join(s) + "\n"
    print(texte)
    if garde:
        shutil.copyfile(candidat, SORTIE)
    (RESULTATS / "bulletin_lecon12.md").write_text(texte, encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--travailleurs", type=int, default=4)
    main(p.parse_args().travailleurs)
