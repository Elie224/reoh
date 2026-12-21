"""Lecteur de texte : PP-OCRv5 mobile, alphabet latin (PaddleOCR, licence Apache 2.0).

C'est un outil existant, pas une leçon apprise par Roeh. Elle ne cite que les textes
lisibles et dont le lecteur est sûr.
"""
import logging

SEUIL = 0.90
LETTRES_MINIMUM = 3
HAUTEUR_MINIMUM = 0.025  # part de la photo : le reste est trop petit pour être un élément de la scène
MAX_TEXTES = 3


class Lecteur:
    def __init__(self, dossier):
        from rapidocr import RapidOCR

        logging.getLogger("RapidOCR").setLevel(logging.ERROR)
        self.outil = RapidOCR(params={
            "Global.use_cls": False, "Global.log_level": "error", "Det.limit_type": "max", "Det.limit_side_len": 736,
            "Det.model_path": str(dossier / "trouver.onnx"), "Rec.model_path": str(dossier / "lire.onnx"),
            "Rec.rec_keys_path": str(dossier / "lettres.txt")})

    def lignes(self, image):
        """[(texte, confiance, (x1, y1, x2, y2))]"""
        r = self.outil(image)
        if r.txts is None:
            return []
        return [(t.strip(), float(s), (min(p[0] for p in b), min(p[1] for p in b), max(p[0] for p in b), max(p[1] for p in b)))
                for t, s, b in zip(r.txts, r.scores, r.boxes.tolist())]

    def lire(self, image):
        """Les textes à citer, les plus grands d'abord choisis, puis dans l'ordre de lecture."""
        h = image.shape[0]
        bons = [(t, b) for t, s, b in self.lignes(image) if s >= SEUIL and sum(c.isalpha() for c in t) >= LETTRES_MINIMUM
                and b[3] - b[1] >= HAUTEUR_MINIMUM * h and "www." not in t.lower() and "http" not in t.lower()]
        rangs = []
        for t, b in sorted(bons, key=lambda x: (x[1][1] + x[1][3]) / 2):
            milieu, taille = (b[1] + b[3]) / 2, b[3] - b[1]
            for r in rangs:
                m2, t2 = (r[0][1][1] + r[0][1][3]) / 2, r[0][1][3] - r[0][1][1]
                proche = min(abs(b[0] - x[1][2]) for x in r) < 1.5 * taille or min(abs(x[1][0] - b[2]) for x in r) < 1.5 * taille
                if abs(milieu - m2) < 0.4 * min(taille, t2) and 0.6 < taille / t2 < 1.6 and proche:
                    r.append((t, b))
                    break
            else:
                rangs.append([(t, b)])
        rangs = sorted(rangs, key=lambda r: -max(b[3] - b[1] for _, b in r))[:MAX_TEXTES]
        rangs.sort(key=lambda r: min(b[1] for _, b in r))
        textes = [" ".join(t for t, _ in sorted(r, key=lambda x: x[1][0])) for r in rangs]
        return list(dict.fromkeys(t if len(t) <= 60 else t[:57].rstrip() + "..." for t in textes))
