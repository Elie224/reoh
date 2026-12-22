---
title: Roeh
emoji: 👁️
colorFrom: indigo
colorTo: yellow
sdk: gradio
app_file: app_gradio.py
pinned: false
license: agpl-3.0
short_description: Une photo, une description en français, en moins de 100 Mo.
---

# Roeh · le voyant

*« Celui qu'on appelle aujourd'hui le prophète, on l'appelait autrefois le voyant (roeh). »* — 1 Samuel 9:9

Roeh regarde une photo et la décrit en français : les personnes (genre apparent, tranche d'âge estimée, posture, couleur des vêtements),
les animaux, environ 160 sortes d'objets, le lieu, et quelques relations simples (« un homme à vélo »).
Il tient en **91 Mo** et décrit une photo en moins d'une seconde sur un processeur, en 0,06 s sur une carte graphique.

## Utilisation

- **Téléverser** une image, ou **prendre une photo** avec la caméra.
- Roeh affiche la phrase, les cadres de ce qu'il a repéré, et un détail JSON pour les programmes.
- Les photos ne sont pas conservées.

## Composants

| Composant | Rôle | Base |
|---|---|---|
| Roeh Core | Trouve les personnes, animaux et objets (165 classes) | YOLOv8m Open Images V7, spécialisé |
| Roeh Core : second œil | Vérifie et complète | YOLOv8s COCO |
| Roeh Scene | Lieu | appris sur les calculs internes de Core |
| Roeh Human | Posture ; âge apparent (sur le visage) | MobileNetV3-Large ; YuNet pour trouver les visages |
| Roeh Color | Couleurs | petit réseau sur les pixels |
| Roeh Relations | « tient », « à vélo »… | appris sur les calculs internes de Core |
| Roeh Engine | Phrases | règles écrites, sans réseau : il n'invente rien |

## Résultats mesurés

Version 0.13. Examen externe : 2 000 photos COCO val2017 jamais utilisées pour régler Roeh.

| | Trouve | A raison quand il le dit |
|---|---|---|
| Personnes | 66 % | 86 % |
| Animaux | 63 % | 92 % |
| Objets | 34 % | 87 % |

Âge : juste 84 % quand il le donne. Lieu 85 %, posture 89 %, couleur 83 %, relations environ 76 %.
Vitesse : 64 ms en médiane sur une RTX 5060 portable.

## Limites, honnêtement

- Il connaît environ 160 sortes d'objets : une chose hors de cette liste est ignorée ou mal nommée (une aubergine peut devenir « un couteau »).
- Les petits objets, les photos floues, sombres ou couchées le gênent.
- Il compte mal les foules ; au-delà de quelques personnes, il dit « un groupe d'au moins N personnes ».
- Le genre et l'âge sont une apparence estimée, jamais une identité.

## Usages exclus

Surveillance intrusive, identification biométrique, suivi de personnes à leur insu. Roeh ne reconnaît pas qui est une personne.

## Données et licences

- Code et modèle : **AGPL-3.0** (le modèle de départ, Ultralytics YOLOv8, est sous AGPL-3.0).
- Open Images V7, Visual Genome, COCO (annotations), FairFace : CC BY 4.0. Merci à leurs auteurs.
- Les données MIAP n'ont pas été utilisées (leur licence interdit de prédire l'âge et le genre).
