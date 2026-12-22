# Déployer Roeh sur Hugging Face (Space gratuit)

1. Créer un compte sur huggingface.co, puis **New Space** : nom « roeh », SDK **Gradio**, matériel **CPU basic (gratuit)**, licence AGPL-3.0.
2. Installer git et git-lfs, puis dans ce dossier :

       git lfs install
       git init
       git remote add origin https://huggingface.co/spaces/VOTRE_NOM/roeh
       git add .
       git commit -m "Roeh 0.13.1"
       git push origin main

   (Le mot de passe demandé est un jeton « write » créé dans Settings > Access Tokens.)
3. Attendre la construction (5 à 10 minutes). Le Space gratuit s'endort après un temps sans visite ; la première photo le réveille.

Tester avant, sur ce PC (une seule fois : `..\..\.venv\Scripts\pip install gradio`), puis `..\..\.venv\Scripts\python app_gradio.py`, puis ouvrir http://127.0.0.1:7860
