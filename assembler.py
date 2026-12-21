"""Réunit les meilleurs composants dans modeles/roeh, avec leur fiche de compatibilité."""
import argparse
import json
import shutil

import torch

from modele import DEPART, meilleur, taille_image
from recit import empreinte

VERSION = {"_v2": "0.9.1", "_v3": "0.10.0", "second": "0.12.0", "prudence": "0.13.1", "noms": "0.14.0"}
LIEU = ("lieux", "seuils_lieux", "entree_lieu", "lieu")


def assembler(m, version=None):
    oeil, suffixe = meilleur()
    version = version or VERSION[suffixe]
    d = m / "roeh"
    d.mkdir(exist_ok=True)
    shutil.copyfile(oeil, d / "core.pt")
    c = torch.load(m / f"iris_specialistes{suffixe}.pt", map_location="cpu", weights_only=True)
    torch.save({k: v for k, v in c.items() if k in LIEU}, d / "scene.pt")
    torch.save({k: v for k, v in c.items() if k not in LIEU}, d / "human_posture.pt")
    for source, nom in ((f"iris_relations{suffixe}.pt", "relations.pt"), ("iris_age.pt", "human_age.pt"),
                        ("visages.onnx", "human_visages.onnx"), ("iris_couleurs.pt", "color.pt")):
        shutil.copyfile(m / source, d / nom)
    if suffixe == "_v3" and (m / "prudence_v3.json").exists():  # voir prudence.py
        version = VERSION["prudence"] if version == VERSION["_v3"] else version
        p = json.loads((m / "prudence_v3.json").read_text())
        for nom, neufs in (("scene.pt", {"seuils_lieux": p["lieu_posture"]["seuils_lieux"]}), ("relations.pt", {"seuils": p["relations"]}),
                           ("human_posture.pt", {k: p["lieu_posture"][k] for k in ("seuils_postures", "seuil_mouvement")}),
                           ("color.pt", {"seuils": p["couleurs"]})):
            torch.save({**torch.load(d / nom, map_location="cpu", weights_only=True), **neufs}, d / nom)
    core = empreinte(d / "core.pt")
    composants, second = {}, None
    if suffixe == "_v3" and (m / "fusion.json").exists():  # voir lecon11.py
        second = json.loads((m / "fusion.json").read_text())
        version = VERSION["second"] if version == VERSION["_v3"] else version
        shutil.copyfile(m / "second.pt", d / "second.pt")
    if second and (m / "nommeur.pt").exists():  # voir lecon12.py
        version = VERSION["noms"] if version == VERSION["prudence"] else version
        shutil.copyfile(m / "nommeur.pt", d / "names.pt")
    for nom, fichier, lit_core in (
            *([("Roeh Core : noms", "names.pt", False)] if version == VERSION["noms"] else []),
            *([("Roeh Core : second", "second.pt", False)] if second else []),
            ("Roeh Core", "core.pt", False), ("Roeh Scene", "scene.pt", True), ("Roeh Human : posture", "human_posture.pt", True),
            ("Roeh Human : age", "human_age.pt", False), ("Roeh Human : visages", "human_visages.onnx", False),
            ("Roeh Color", "color.pt", False), ("Roeh Relations", "relations.pt", True)):
        composants[nom] = {"fichier": fichier, "version": version, "empreinte": empreinte(d / fichier),
                           "octets": (d / fichier).stat().st_size, **({"core": core} if lit_core else {})}
    calibration = json.loads((m / f"{oeil.stem}_calibration.json").read_text())  # voir calibrer.py
    (d / "fiche.json").write_text(json.dumps({"nom": "Roeh", "version": version, "taille": taille_image(suffixe), "calibration": calibration,
                                              **({"second": second} if second else {}), "composants": composants},
                                             ensure_ascii=False, indent=1), encoding="utf-8")
    (m.parent / "resultats" / f"assemble{suffixe}{'_fusion' if second else ''}{'_prudence' if version == VERSION['prudence'] else '_noms' if version == VERSION['noms'] else ''}.txt").write_text(version)
    print(f"Roeh {version} assemblé : {sum(x['octets'] for x in composants.values()) / 1e6:.0f} Mo dans {d}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--version")
    assembler(DEPART.parent, p.parse_args().version)
