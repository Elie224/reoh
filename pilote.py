"""Enchaîne la suite du projet Roeh pendant que tu es absent.

Il lance dans l'ordre les étapes ci-dessous qui ne sont pas encore faites, et rien d'autre.
Il s'arrête au bout de 14 heures, ou dès qu'un fichier resultats/STOP existe.
Fermer sa fenêtre l'arrête aussi.
"""
import ctypes
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import psutil

ICI = Path(__file__).resolve().parent
RESULTATS = ICI / "resultats"
JOURNAL = RESULTATS / "pilote.log"
FIN = time.time() + 14 * 3600
ESSAIS = 4
# (nom, commande, fichier qui prouve que l'étape est faite)
ETAPES = [
    ("lecon3", ["lecon3.py"], RESULTATS / "bulletin_age.md"),
    ("transformers", ["-m", "pip", "install", "transformers"], ICI / ".venv/Lib/site-packages/transformers/__init__.py"),
    ("assistant", ["assistant.py"], RESULTATS / "bulletin_assistant.md"),
    ("lecon4", ["lecon4.py"], RESULTATS / "bulletin_lecon4.md"),
    ("lecon5", ["lecon5.py"], RESULTATS / "bulletin_lecon5.md"),
    ("lecteur", ["-m", "pip", "install", "rapidocr", "onnxruntime"], ICI / ".venv/Lib/site-packages/rapidocr/__init__.py"),
    ("lecon8", ["lecon8.py"], RESULTATS / "bulletin_lecon8.md"),
    ("lecon6", ["lecon6.py"], RESULTATS / "bulletin_lecon6.md"),
    ("lecon9", ["lecon9.py"], RESULTATS / "bulletin_lecon9.md"),
    ("lecon4_v2", ["lecon4.py", "--v2"], RESULTATS / "bulletin_lecon4_v2.md"),
    ("lecon6_v2", ["lecon6.py", "--v2"], RESULTATS / "bulletin_lecon6_v2.md"),
    ("assembler", ["assembler.py"], ICI / "modeles/roeh/fiche.json"),
    ("externe", ["externe.py"], RESULTATS / "bulletin_externe.md"),
    ("lecon10", ["lecon10.py"], RESULTATS / "bulletin_lecon10.md"),
    ("lecon4_v3", ["lecon4.py", "--v3"], RESULTATS / "bulletin_lecon4_v3.md"),
    ("lecon6_v3", ["lecon6.py", "--v3"], RESULTATS / "bulletin_lecon6_v3.md"),
    ("assembler_v3", ["assembler.py"], RESULTATS / "assemble_v3.txt"),
    ("externe_v3", ["externe.py"], RESULTATS / "bulletin_externe_0.10.0.md"),
    ("lecon11", ["lecon11.py"], RESULTATS / "bulletin_lecon11_fusion.md"),
    ("assembler_v12", ["assembler.py"], RESULTATS / "assemble_v3_fusion.txt"),
    ("externe_v12", ["externe.py"], RESULTATS / "bulletin_externe_0.12.0.md"),
    ("prudence", ["prudence.py", "--v3"], RESULTATS / "bulletin_prudence.md"),
    ("assembler_v13", ["assembler.py"], RESULTATS / "assemble_v3_fusion_prudence.txt"),
    ("externe_v13", ["externe.py"], RESULTATS / "bulletin_externe_0.13.0.md"),
    ("essai_nommeur", ["essai_nommeur.py"], RESULTATS / "bulletin_essai_nommeur.md"),
    ("lecon12", ["lecon12.py"], RESULTATS / "bulletin_lecon12.md"),
    ("lecon12b", ["lecon12b.py"], RESULTATS / "bulletin_lecon12b.md"),
    ("assembler_v14", ["assembler.py"], RESULTATS / "assemble_v3_fusion_noms.txt"),
    ("externe_v14", ["externe.py"], RESULTATS / "bulletin_externe_0.14.0.md"),
]


def noter(texte):
    ligne = f"[{datetime.now():%d/%m %H:%M:%S}] {texte}"
    print(ligne, flush=True)
    with open(JOURNAL, "a", encoding="utf-8") as f:
        f.write(ligne + "\n")


def arret():
    return time.time() > FIN or (RESULTATS / "STOP").exists()


def patienter():
    if arret():
        noter("Arrêt demandé ou durée maximale atteinte.")
        sys.exit()
    time.sleep(20)


def deja_lance(script):
    """Vrai si ce script tourne déjà dans une autre fenêtre."""
    for p in psutil.process_iter(["cmdline"]):
        if any(Path(a).name == script for a in (p.info["cmdline"] or [])[1:]):
            return True
    return False


def lancer(nom, commande):
    sortie = RESULTATS / f"pilote_{nom}.txt"
    with open(sortie, "w", encoding="utf-8") as f:
        p = subprocess.Popen([sys.executable, "-X", "utf8", "-u", *commande], cwd=ICI, stdout=f, stderr=subprocess.STDOUT)
        while p.poll() is None:
            if arret():
                for enfant in psutil.Process(p.pid).children(recursive=True):
                    enfant.kill()
                p.kill()
                noter(f"{nom} interrompu.")
                sys.exit()
            time.sleep(5)
    return p.returncode


def etape(nom, commande, preuve):
    script = ICI / commande[0] if commande[0].endswith(".py") else None
    if script and not script.exists():
        noter(f"{nom} : j'attends que son fichier arrive.")
        while not script.exists():
            patienter()
        time.sleep(15)  # le temps que les autres fichiers de la leçon arrivent
    if script and deja_lance(script.name):
        noter(f"{nom} tourne déjà dans une autre fenêtre, j'attends la fin.")
        while deja_lance(script.name):
            patienter()
    for essai in range(1, ESSAIS + 1):
        while script and deja_lance(script.name):
            patienter()
        if preuve.exists():
            break
        noter(f"{nom} : début (essai {essai}).")
        version = script.stat().st_mtime if script else None
        code = lancer(nom, commande)
        if preuve.exists() and code == 0:
            break
        noter(f"{nom} : ÉCHEC (code {code}), voir pilote_{nom}.txt. J'attends une correction.")
        while script and script.stat().st_mtime == version:
            patienter()
        time.sleep(10)
    if not preuve.exists():
        noter(f"{nom} : abandon après {ESSAIS} essais.")
        sys.exit(1)
    noter(f"{nom} : terminé.")


if __name__ == "__main__":
    RESULTATS.mkdir(exist_ok=True)
    if sys.platform == "win32":  # empêche la mise en veille tant que cette fenêtre est ouverte, sans changer de réglage
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    noter("Pilote démarré.")
    for e in ETAPES:
        etape(*e)
    noter("Toutes les étapes sont terminées.")
