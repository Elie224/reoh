"""Leçon 3 : estimer une tranche d'âge apparente à partir du visage.

Roeh ne donne jamais un âge précis et se tait quand elle doute.
À lancer quand la leçon 2 est terminée (une seule leçon à la fois sur la carte).

  python lecon3.py                 entraîne puis passe l'examen
  python lecon3.py --photo a.jpg   essaie sur une photo
"""
import argparse
import io
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch
from PIL import Image, ImageFilter
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

ICI = Path(__file__).resolve().parent
COURS = ICI / "donnees" / "lecon3"
SORTIE = ICI / "modeles" / "iris_age.pt"
DEPOT = "HuggingFaceM4/FairFace"  # CC BY 4.0

TRANCHES = ["enfant", "jeune", "adulte", "âgée"]
# Ordre de FairFace : 0-2, 3-9 | 10-19 | 20-29 ... 50-59 | 60-69, 70+
GROUPE = [0, 0, 1, 2, 2, 2, 2, 3, 3]
GENRES = ["homme", "femme"]
ORIGINES = ["Asie de l'Est", "Inde", "Noir", "Blanc", "Moyen-Orient", "Latino", "Asie du Sud-Est"]
TAILLE = 128
VISAGE_MINIMUM = 32  # en pixels ; en dessous, Roeh ne se prononce pas
PRECISION_VISEE = 0.80

NORMALISER = T.Compose([T.Resize((TAILLE, TAILLE)), T.ToTensor(),
                        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def abimer(image):
    """Les visages d'une vraie photo sont petits et flous, pas ceux de FairFace."""
    if random.random() < 0.6:
        petit = random.randint(VISAGE_MINIMUM, 110)
        image = image.resize((petit, petit), Image.BILINEAR)
    if random.random() < 0.2:
        image = image.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.2)))
    return image


class Visages(Dataset):
    def __init__(self, lignes, cours):
        self.lignes = lignes
        self.varier = T.Compose([
            T.RandomResizedCrop(200, scale=(0.7, 1), ratio=(0.9, 1.1)), T.RandomHorizontalFlip(),
            T.RandomRotation(12), T.ColorJitter(0.3, 0.3, 0.2, 0.03), T.RandomGrayscale(0.1),
            T.Lambda(abimer)]) if cours else None

    def __len__(self):
        return len(self.lignes)

    def __getitem__(self, i):
        octets, age, _, _ = self.lignes[i]
        image = Image.open(io.BytesIO(octets)).convert("RGB")
        return NORMALISER(self.varier(image) if self.varier else image), GROUPE[age]


def lire(partie):
    import pyarrow.parquet as pq

    fichiers = sorted((COURS / "0.25").glob(f"{partie}-*.parquet"))
    if not fichiers:
        raise SystemExit(f"Photos introuvables dans {COURS}.")
    lignes = []
    for f in fichiers:
        t = pq.read_table(f, columns=["image", "age", "gender", "race"]).to_pydict()
        lignes += [(im["bytes"], a, g, r) for im, a, g, r in zip(t["image"], t["age"], t["gender"], t["race"])]
    return lignes


def telecharger():
    from huggingface_hub import snapshot_download

    snapshot_download(DEPOT, repo_type="dataset", allow_patterns="0.25/*.parquet", local_dir=COURS)


def construire(pre_entraine=True):
    m = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pre_entraine else None)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, len(TRANCHES))
    return m


@torch.no_grad()
def repondre(modele, lignes, carte, travailleurs):
    modele.eval()
    sorties, vrais = [], []
    for x, y in DataLoader(Visages(lignes, False), batch_size=256, num_workers=travailleurs):
        sorties.append(modele(x.to(carte)).float().cpu())
        vrais.append(y)
    return torch.cat(sorties), torch.cat(vrais)


def equilibre(previsions, vrais):
    """Moyenne des réussites par tranche : les adultes, majoritaires, ne cachent pas le reste."""
    return sum(float((previsions[vrais == k] == k).float().mean())
               for k in range(len(TRANCHES)) if (vrais == k).any()) / len(set(vrais.tolist()))


def regler(logits, vrais):
    """Température, puis la confiance à partir de laquelle chaque tranche mérite d'être annoncée.

    Chaque tranche pèse autant que les autres : sinon « jeune » et « âgée », rares dans
    les données, n'atteignent jamais la précision visée et Roeh se tait toujours.
    """
    from lecon4 import seuil_precis

    temperature = min((t / 20 for t in range(10, 81)),
                      key=lambda t: float(nn.functional.cross_entropy(logits / t, vrais)))
    confiance, choix = (logits / temperature).softmax(1).max(1)
    poids = 1 / torch.bincount(vrais, minlength=len(TRANCHES)).clamp(min=1).float()[vrais]
    seuils = [seuil_precis(confiance[choix == k], vrais[choix == k] == k, poids[choix == k], PRECISION_VISEE)
              if (choix == k).any() else 2.0 for k in range(len(TRANCHES))]
    return temperature, seuils


def entrainer(epoques, lot, travailleurs, pre_entraine=True):
    carte = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(7)
    torch.manual_seed(7)
    lignes = lire("train")
    random.shuffle(lignes)
    n = len(lignes) // 10
    reglage, controle, cours = lignes[:n], lignes[n:2 * n], lignes[2 * n:]
    compte = Counter(GROUPE[l[1]] for l in cours)
    print(f"{len(cours)} visages de cours :", {TRANCHES[k]: compte[k] for k in sorted(compte)})
    tirage = WeightedRandomSampler([compte[GROUPE[l[1]]] ** -0.75 for l in cours], len(cours))
    charge = DataLoader(Visages(cours, True), batch_size=lot, sampler=tirage, num_workers=travailleurs,
                        drop_last=True, persistent_workers=travailleurs > 0, pin_memory=carte == "cuda")
    m = construire(pre_entraine).to(carte)
    opt = torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=0.02)
    rythme = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=epoques * len(charge), pct_start=0.15)
    perte = nn.CrossEntropyLoss(label_smoothing=0.05)
    echelle = torch.amp.GradScaler(enabled=carte == "cuda")
    meilleur, poids = -1, None
    for e in range(epoques):
        m.train()
        somme = 0
        for i, (x, y) in enumerate(charge, 1):
            x, y = x.to(carte, non_blocking=True), y.to(carte, non_blocking=True)
            with torch.autocast(carte, enabled=carte == "cuda"):
                l = perte(m(x), y)
            opt.zero_grad()
            echelle.scale(l).backward()
            echelle.step(opt)
            echelle.update()
            rythme.step()
            somme += float(l)
            if i % 20 == 0:
                print(f"\rÉpoque {e + 1}/{epoques} : {i}/{len(charge)}", end="", flush=True)
        logits, vrais = repondre(m, controle, carte, travailleurs)
        note = equilibre(logits.argmax(1), vrais)
        print(f"\rÉpoque {e + 1}/{epoques} : perte {somme / len(charge):.3f}, contrôle {note:.1%}")
        if note > meilleur:
            meilleur, poids = note, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    m.load_state_dict(poids)
    temperature, seuils = regler(*repondre(m, reglage, carte, travailleurs))
    SORTIE.parent.mkdir(exist_ok=True)
    torch.save({"poids": {k: v.half() if v.is_floating_point() else v for k, v in poids.items()}, "temperature": temperature, "seuils": seuils}, SORTIE)
    print("Modèle enregistré :", SORTIE)
    return m, temperature, seuils, carte


def examen(m, temperature, seuils, carte, travailleurs):
    lignes = lire("validation")
    logits, vrais = repondre(m, lignes, carte, travailleurs)
    confiance, choix = (logits / temperature).softmax(1).max(1)
    parle = confiance >= torch.tensor(seuils)[choix]
    juste, grave = choix == vrais, (choix - vrais).abs() >= 2
    pc = lambda masque, sur: f"{float(masque[sur].float().mean()):.0%}" if sur.any() else "-"
    tout = torch.ones_like(parle)
    s = ["# Examen de Roeh : âge apparent", "", f"{len(lignes)} visages FairFace jamais vus.", "",
         f"- Note si elle répondait toujours : {equilibre(choix, vrais):.1%} (moyenne des quatre tranches)",
         f"- Elle accepte de répondre : {pc(parle, tout)} du temps",
         f"- Quand elle répond, elle a raison : {pc(juste, parle)}",
         f"- Erreurs graves quand elle répond (deux tranches d'écart ou plus) : {pc(grave, parle)}", "",
         "| En réalité | " + " | ".join(TRANCHES) + " | ne se prononce pas |", "|---" * 6 + "|"]
    for k, nom in enumerate(TRANCHES):
        la = vrais == k
        s.append(f"| {nom} ({int(la.sum())}) | " +
                 " | ".join(pc(parle & (choix == j), la) for j in range(4)) + f" | {pc(~parle, la)} |")
    s += ["", "## Est-elle aussi juste avec tout le monde ?", "",
          "Les groupes sont ceux des annotateurs de FairFace ; Roeh ne les utilise pas et ne les annonce pas.", "",
          "| Groupe | Répond | A raison quand elle répond |", "|---|---|---|"]
    for noms, colonne in ((GENRES, 2), (ORIGINES, 3)):
        valeurs = torch.tensor([l[colonne] for l in lignes])
        for k, nom in enumerate(noms):
            la = valeurs == k
            s.append(f"| {nom} | {pc(parle, la)} | {pc(juste, la & parle)} |")
    s += ["", "Ces estimations ne doivent servir ni à vérifier l'âge de quelqu'un, ni à prendre une décision sur lui."]
    texte = "\n".join(s) + "\n"
    sortie = ICI / "resultats" / "bulletin_age.md"
    sortie.parent.mkdir(exist_ok=True)
    sortie.write_text(texte, encoding="utf-8")
    print(texte, "\nEnregistré :", sortie)


class Age:
    """Utilisé par Roeh : image d'un visage -> tranche d'âge, ou None s'il doute."""

    def __init__(self, carte="cpu", chemin=SORTIE):
        c = torch.load(chemin, map_location="cpu", weights_only=True)
        self.m = construire(False)
        self.m.load_state_dict(c["poids"])
        self.m.eval().to(carte)
        self.carte, self.temperature, self.seuils = carte, c["temperature"], c["seuils"]

    @torch.no_grad()
    def estimer_tous(self, visages):
        """Tous les visages d'une photo d'un coup : une foule ne coûte guère plus qu'un portrait."""
        sortie = [None] * len(visages)
        assez = [n for n, v in enumerate(visages) if min(v.size) >= VISAGE_MINIMUM]
        if assez:
            x = torch.stack([NORMALISER(visages[n].convert("RGB")) for n in assez]).to(self.carte)
            for n, p in zip(assez, (self.m(x).float().cpu() / self.temperature).softmax(1)):
                k = int(p.argmax())
                sortie[n] = TRANCHES[k] if float(p[k]) >= self.seuils[k] else None
        return sortie

    def estimer(self, visage):
        return self.estimer_tous([visage])[0]


def decouper(image, boite):
    """Carré autour du visage avec 25 % de marge, comme les photos de FairFace."""
    x1, y1, x2, y2 = boite
    cote = max(x2 - x1, y2 - y1) * 1.25
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return image.crop(tuple(round(v) for v in (cx - cote / 2, cy - cote / 2, cx + cote / 2, cy + cote / 2)))


def essayer(chemin):
    from modele import charger

    grand = ICI / "modeles" / "yolov8s-oiv7.pt"
    m, _ = charger(grand if grand.exists() else None)
    visage = next(i for i, n in m.names.items() if n == "Human face")
    image = Image.open(chemin).convert("RGB")
    r = m.predict(image, conf=0.3, classes=[visage], verbose=False)[0]
    age = Age()
    if not len(r.boxes):
        print("Aucun visage trouvé : Roeh ne se prononce pas.")
    for n, b in enumerate(r.boxes.xyxy.tolist(), 1):
        if min(b[2] - b[0], b[3] - b[1]) < VISAGE_MINIMUM:
            print(f"Visage {n} : trop petit, elle ne se prononce pas")
        else:
            print(f"Visage {n} : {age.estimer(decouper(image, b)) or 'elle hésite, elle ne se prononce pas'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--photo")
    p.add_argument("--epoques", type=int, default=10)
    p.add_argument("--lot", type=int, default=128)
    a = p.parse_args()
    if a.photo:
        essayer(a.photo)
    else:
        telecharger()
        examen(*entrainer(a.epoques, a.lot, 4), travailleurs=4)
