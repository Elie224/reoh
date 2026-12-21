"""Voix de Windows, hors ligne. La description ne quitte jamais l'ordinateur."""
import os
import subprocess
import sys

_SCRIPT = (
    "Add-Type -AssemblyName System.Speech;"
    "$v = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
    "$fr = $v.GetInstalledVoices() | Where-Object {$_.Enabled -and $_.VoiceInfo.Culture.Name -like 'fr*'}"
    " | Select-Object -First 1;"
    "if ($fr) { $v.SelectVoice($fr.VoiceInfo.Name) };"
    "$v.Rate = 1; $v.Speak($env:IRIS_TEXTE)"
)


class Voix:
    def __init__(self, active=True):
        self.active = active and sys.platform == "win32"
        self.en_cours = None

    def occupee(self):
        return self.en_cours is not None and self.en_cours.poll() is None

    def dire(self, texte):
        print("Roeh :", texte)
        if self.active and not self.occupee():
            self.en_cours = subprocess.Popen(
                ["powershell", "-NoProfile", "-Command", _SCRIPT],
                env={**os.environ, "IRIS_TEXTE": texte},
                creationflags=subprocess.CREATE_NO_WINDOW)

    def attendre(self):
        if self.en_cours:
            self.en_cours.wait()
