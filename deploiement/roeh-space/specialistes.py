"""Petits spécialistes de Roeh : ils lisent ce que l'œil a déjà calculé.

L'œil n'est jamais modifié : sa note ne peut donc pas baisser. Chaque spécialiste
a le droit de se taire quand sa confiance est sous le seuil réglé à l'examen.
"""
import json

import torch
from torch import nn
from torchvision.ops import roi_align

MOUVEMENT = "mouvement"  # marche, court ou saute, sans pouvoir dire lequel


def decider(p, seuils, seuil_mouvement):
    """Pour chaque personne : numéro de la posture, 6 pour « en mouvement », -1 pour se taire."""
    confiance, choix = p.max(1)
    sur = confiance >= torch.tensor(seuils)[choix]
    bouge = p[:, 2:5].sum(1) >= seuil_mouvement
    return torch.where(sur, choix, torch.where(bouge, 6, -1))


COUCHES = (9, 15, 18, 21)  # fond de l'image, puis trois échelles de détails


class Oeil:
    """Un seul passage du détecteur donne les objets et de quoi nourrir les spécialistes."""

    def __init__(self, modele, carte, cote=640):
        self.modele, self.carte, self.cote, self.vu = modele, carte, cote, {}
        for k in COUCHES:
            modele.model.model[k].register_forward_hook(lambda _m, _e, s, k=k: self.vu.__setitem__(k, s))

    def regarder(self, image, conf=0.25):
        """image : tableau BGR. Rend le résultat du détecteur."""
        self.vu.clear()
        resultat = self.modele.predict(image, conf=conf, imgsz=self.cote, device=self.carte, quantize=16, verbose=False)[0]
        self.taille = image.shape[:2]
        return resultat

    def ambiance(self):
        """Résumé de toute l'image, pour le lieu."""
        morceaux = []
        for k in (9, 21, 18):
            f = self.vu[k][0].float().flatten(1)
            morceaux += [f.mean(1), f.amax(1), f.std(1)]
        return torch.cat(morceaux)

    def regions(self, boites):
        """Détails 7 x 7 autour de chaque boîte (pixels de l'image d'origine), pour la posture."""
        h, l = self.taille
        hauteur, largeur = (n * 32 for n in self.vu[9].shape[2:])
        echelle = min(hauteur / h, largeur / l)
        dx, dy = (largeur - l * echelle) / 2, (hauteur - h * echelle) / 2
        zones = []
        for x1, y1, x2, y2 in boites:
            mx, my = (x2 - x1) * 0.1, (y2 - y1) * 0.1
            zones.append([(x1 - mx) * echelle + dx, (y1 - my) * echelle + dy,
                          (x2 + mx) * echelle + dx, (y2 + my) * echelle + dy])
        z = torch.tensor(zones, dtype=torch.float32, device=self.vu[9].device)
        morceaux = [roi_align(self.vu[k].float(), [z], 7, spatial_scale=1 / pas, aligned=True)
                    for k, pas in ((15, 8), (18, 16), (21, 32))]
        largeurs, hauteurs = z[:, 2] - z[:, 0], z[:, 3] - z[:, 1]
        # La forme de la boîte est un indice : quelqu'un d'allongé est plus large que haut.
        forme = torch.stack([(largeurs / hauteurs.clamp(min=1)).log().clamp(-3, 3),
                             (hauteurs / hauteur), (largeurs / largeur)], 1)
        return torch.cat([*morceaux, forme[:, :, None, None].expand(-1, -1, 7, 7)], 1)


def lecteur(version):
    """Fonction (oeil, image) -> ce que cette version de l'œil affirme, avec ses propres réglages."""
    from modele import DEPART
    from scene import PLANCHER, calibrer, extraire

    f = DEPART.parent / f"iris{version}_calibration.json"
    if version and f.exists():
        c = json.loads(f.read_text())
        return lambda oeil, im: calibrer(oeil.regarder(im, conf=PLANCHER), c)[0]
    return lambda oeil, im: extraire(oeil.regarder(im, conf=0.1))


class TeteLieu(nn.Module):
    def __init__(self, entree, sorties):
        super().__init__()
        self.r = nn.Sequential(nn.LayerNorm(entree), nn.Dropout(0.3), nn.Linear(entree, 256), nn.GELU(),
                               nn.Dropout(0.4), nn.Linear(256, sorties))

    def forward(self, x):
        return self.r(x)


class TetePosture(nn.Module):
    def __init__(self, entree, sorties):
        super().__init__()
        self.entree = nn.Sequential(nn.BatchNorm2d(entree), nn.Dropout2d(0.1), nn.Conv2d(entree, 160, 1), nn.GELU())
        self.c = nn.Sequential(nn.Conv2d(160, 160, 3, padding=1), nn.BatchNorm2d(160), nn.GELU(), nn.Dropout2d(0.15),
                               nn.Conv2d(160, 160, 3), nn.BatchNorm2d(160), nn.GELU(), nn.Flatten())
        self.s = nn.Sequential(nn.Dropout(0.4), nn.Linear(160 * 25, 128), nn.GELU(), nn.Dropout(0.3),
                               nn.Linear(128, sorties))

    def forward(self, x):
        return self.s(self.c(self.entree(x)))


class Specialistes:
    """Charge lieu et posture, et répond après Oeil.regarder()."""

    def __init__(self, lieu, posture, carte="cpu"):
        c = {k: v for f in (lieu, posture) for k, v in torch.load(f, map_location="cpu", weights_only=True).items()}
        self.c, self.carte = c, carte
        self.lieu = TeteLieu(c["entree_lieu"], len(c["lieux"]))
        self.posture = TetePosture(c["entree_posture"], len(c["postures"]))
        self.lieu.load_state_dict(c["lieu"])
        self.posture.load_state_dict(c["posture"])
        for m in (self.lieu, self.posture):
            m.float().eval().to(carte)

    @torch.no_grad()
    def dire_lieu(self, oeil):
        """Le lieu le plus sûr, ou None."""
        p = self.lieu(oeil.ambiance().to(self.carte)[None])[0].cpu()
        marge = p - torch.tensor(self.c["seuils_lieux"])
        k = int(marge.argmax())
        return self.c["lieux"][k] if marge[k] >= 0 else None

    @torch.no_grad()
    def dire_postures(self, oeil, boites):
        if not boites:
            return []
        p = self.posture(oeil.regions(boites).to(self.carte)).softmax(1).cpu()
        noms = [*self.c["postures"], MOUVEMENT, None]  # -1 désigne le dernier
        return [noms[n] for n in decider(p, self.c["seuils_postures"], self.c["seuil_mouvement"]).tolist()]
