"""Spécialiste des couleurs : minuscule, il regarde directement les pixels d'une zone."""
import cv2
import numpy as np
import torch
from torch import nn

# anglais : (masculin, féminin)
COULEURS = {
    "red": ("rouge", "rouge"), "orange": ("orange", "orange"), "yellow": ("jaune", "jaune"),
    "green": ("vert", "verte"), "blue": ("bleu", "bleue"), "purple": ("violet", "violette"),
    "pink": ("rose", "rose"), "brown": ("marron", "marron"), "gray": ("gris", "grise"),
    "black": ("noir", "noire"), "white": ("blanc", "blanche"),
}
NOMS = list(COULEURS)
COTE = 48
ZONE_MINIMUM = 20  # en pixels


def torse(boite):
    """Zone où se trouve le haut des vêtements dans la boîte d'une personne."""
    x1, y1, x2, y2 = boite
    l, h = x2 - x1, y2 - y1
    if h < 1.2 * l:  # assise, allongée ou coupée : le torse remplit presque toute la boîte
        return (x1 + 0.2 * l, y1 + 0.3 * h, x2 - 0.2 * l, y1 + 0.85 * h)
    return (x1 + 0.2 * l, y1 + 0.18 * h, x2 - 0.2 * l, y1 + 0.55 * h)


def zone(image, boite):
    """Vignette RVB de la zone, ou None si elle est trop petite."""
    h, l = image.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in (max(0, boite[0]), max(0, boite[1]), min(l, boite[2]), min(h, boite[3])))
    if min(x2 - x1, y2 - y1) < ZONE_MINIMUM:
        return None
    v = cv2.resize(image[y1:y2, x1:x2], (COTE, COTE), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(v[:, :, ::-1].transpose(2, 0, 1))


class TeteCouleur(nn.Module):
    """Entrée : vignette et genre de zone (1 = vêtement, 0 = objet entier)."""

    def __init__(self):
        super().__init__()
        bloc = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, 2, 1), nn.BatchNorm2d(b), nn.GELU(),
                                          nn.Conv2d(b, b, 3, 1, 1), nn.BatchNorm2d(b), nn.GELU())
        self.c = nn.Sequential(bloc(6, 32), bloc(32, 64), bloc(64, 96))
        self.s = nn.Sequential(nn.Dropout(0.3), nn.Linear(96 * 2 + 1, 64), nn.GELU(), nn.Linear(64, len(NOMS)))

    def forward(self, x, vetement):
        x = x.float() / 255
        haut, bas = x.amax(1, keepdim=True), x.amin(1, keepdim=True)
        teinte = (x - bas) / (haut - bas + 0.05)  # la couleur sans la lumière
        f = self.c(torch.cat([x * 2 - 1, teinte * (haut - bas)], 1))
        return self.s(torch.cat([f.mean((2, 3)), f.amax((2, 3)), vetement.float()[:, None]], 1))


class Couleur:
    def __init__(self, chemin, carte="cpu"):
        c = torch.load(chemin, map_location="cpu", weights_only=True)
        self.m = TeteCouleur()
        self.m.load_state_dict(c["poids"])
        self.m.float().eval().to(carte)
        self.seuils, self.carte = c["seuils"], carte

    @torch.no_grad()
    def dire(self, image, demandes):
        """demandes : [(boîte, est une personne)]. Rend une couleur en anglais ou None pour chacune."""
        sortie = [None] * len(demandes)
        zones = [(n, zone(image, torse(b) if p else b), p) for n, (b, p) in enumerate(demandes)]
        zones = [z for z in zones if z[1] is not None]
        if zones:
            x = torch.from_numpy(np.stack([z[1] for z in zones])).to(self.carte)
            p = self.m(x, torch.tensor([z[2] for z in zones], device=self.carte)).softmax(1).cpu()
            for (n, _, pers), q in zip(zones, p):
                k = int(q.argmax())
                if q[k] >= self.seuils[int(pers)][k]:
                    sortie[n] = NOMS[k]
        return sortie
