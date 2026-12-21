# Roeh

*Roeh : « le voyant », en hébreu (1 Samuel 9, 9).*

Un petit modèle qui regarde et raconte en français, à haute voix et sans Internet.

## Utiliser

Depuis ce dossier, dans PowerShell :

- Décrire une photo : `.venv\Scripts\python roeh.py --photo ma_photo.jpg`
- Lire aussi les textes visibles (plus lent) : ajouter `--lire`
- Données pour un programme : ajouter `--json`
- Vérifier la version et les composants : `modeles/roeh/fiche.json`
- Passer l'examen de départ : `.venv\Scripts\python examen.py`
- Suivre la leçon 1 : `.venv\Scripts\python lecon1.py`
- Suivre la leçon 2, examen compris : `.venv\Scripts\python lecon2.py`
- Comparer avant et après : `.venv\Scripts\python examen.py --modele modeles\iris_lecon1b.pt`

Les bulletins sont écrits dans `resultats`.

## Ce que Roeh reconnaît

- **Les personnes** (homme, femme, garçon, fille, ou « personne » quand il hésite), 58 animaux et 102 objets.
- **L'âge apparent**, quand le visage est visible : enfant, jeune, adulte, plutôt âgé.
- **Le lieu**, parmi 29, et **la posture** : assis, debout, allongé, en mouvement.
- **Les relations** entre une personne et un objet : à vélo, qui tient un téléphone, qui joue de la guitare...
- **Les couleurs** des vêtements, des objets et des animaux.

Chaque spécialiste se tait quand il n'est pas assez sûr.

| Spécialiste | Accepte de répondre | A raison quand il répond | Mesuré sur |
|---|---|---|---|
| Âge apparent | 67 % | 84 % | 10 954 visages FairFace |
| Lieu | 42 % | 85 % | 3 190 photos Open Images |
| Posture | - | 82 % | personnes trouvées par Roeh, Open Images |
| Couleurs | 31 % | 79 % | 1 914 zones Visual Genome |
| Relations | trouve 56 % | 73 % | 967 photos Open Images |

Les bulletins complets sont dans `resultats`. Le tout pèse 91 Mo, ou 104 Mo avec la lecture des textes.

## Leçon 1 : mieux voir

Le modèle passe de 601 à 165 classes sans perdre ce qu'il sait déjà, puis s'entraîne sur des photos Open Images équilibrées entre les classes, avec davantage de personnes. Les photos d'examen n'y figurent pas.

Les annotations d'âge MIAP d'Open Images ne sont volontairement pas utilisées : leurs auteurs interdisent de s'en servir pour construire des classifieurs d'âge ou de genre.

## Leçon 2 : mieux voir les gens

Le modèle passe de YOLOv8n (3,5 millions de paramètres) à YOLOv8s (11 millions). Un grand modèle, YOLOv8x, ajoute d'abord aux photos de cours les personnes que les annotations ont oubliées.

## Version 1

`modeles/iris_v1.pt` est la moyenne des poids de YOLOv8s avant et après la leçon 2 (`fusionner.py`).

| Modèle, sur les 983 photos du premier examen | Ensemble | Personnes | Animaux | Objets |
|---|---|---|---|---|
| YOLOv8n, départ | 48,7 | 46,8 | 53,6 | 46,0 |
| YOLOv8s, sans leçon | 62,3 | 51,2 | 72,7 | 57,0 |
| YOLOv8s, après la leçon 2 | 63,0 | 43,2 | 73,8 | 57,9 |
| **Roeh v1** | **65,6** | 49,7 | 75,4 | 60,7 |

## Versions 0.9

L'œil passe à YOLOv8m (26 millions de paramètres). La leçon 9 l'entraîne aussi sur 9 000 photos abîmées ; les poids gardés sont un mélange de 70 % d'avant et 30 % d'après la leçon.

| Sur les photos d'examen Open Images (mAP50) | Version 1 | Version 0.9 |
|---|---|---|
| Ensemble | 64,2 | **68,9** |
| Personnes | 50,4 | 51,6 |
| Animaux | 75,9 | 80,5 |
| Objets | 58,2 | 63,1 |

Ici, seules les classes présentes dans l'examen de la leçon 9 comptent, d'où un léger écart avec le tableau précédent. 
La version 0.9.1 corrige la confiance de l'œil, trop sûr de lui pour certaines classes et trop timide pour d'autres (`calibrer.py`, réglé sur 1 054 photos de contrôle). Roeh affirme ce qui a plus d'une chance sur deux d'être vrai, et dit « peut-être » juste en dessous.

| Sur 500 photos d'examen, trouve / a raison | 0.9.0 | 0.9.1 |
|---|---|---|
| Personnes | 59 % / 80 % | 58 % / 79 % |
| Animaux | 55 % / 72 % | 55 % / 75 % |
| Objets | 41 % / 65 % | 43 % / 70 % |

### Version 0.10.0

La leçon 10 ajoute 14 000 photos COCO et complète les objets oubliés dans les annotations des anciennes photos. Les poids gardés sont un mélange à parts égales d'avant et d'après la leçon. La note sur Open Images ne bouge presque pas (68,9 puis 68,7).

### Version 0.12.0

Un second œil, YOLOv8s préentraîné sur COCO (80 sortes de choses, 23 Mo), complète le premier sur les objets du quotidien. Roeh a appris quand croire chacun : accord, silence ou contradiction (`lecon11.py`). Le tout pèse 91 Mo, ou 104 Mo avec la lecture des textes.

### Version 0.13.1 : moins de mensonges

Roeh affirme les objets et les animaux à partir de 65 % de confiance et dit « peut-être » entre 35 et 65 %. Les détails (couleur, posture, relation) demandent plus de certitude (`prudence.py`) : posture juste à 89 % au lieu de 82 %, couleur 83 % au lieu de 79 %. Il parle donc moins.

### Examen externe

2 000 photos COCO de la partie « validation », jamais utilisées pour un cours ni un réglage (`externe.py`). Depuis la 0.10.0, l'œil a appris sur d'autres photos COCO : l'examen n'est donc plus d'une origine entièrement inconnue.

| Trouve / a raison | Version 1 | 0.9.1 | 0.10.0 | 0.12.0 | 0.13 |
|---|---|---|---|---|---|
| Personnes | 50 % / 85 % | 57 % / 82 % | 63 % / 79 % | 67 % / 85 % | 66 % / 86 % |
| Animaux | 54 % / 82 % | 62 % / 85 % | 65 % / 86 % | 68 % / 88 % | 63 % / 92 % |
| Objets | 17 % / 78 % | 16 % / 80 % | 26 % / 82 % | 40 % / 80 % | 34 % / 87 % |
| Compte juste, 1 / 2 / 3 personnes | 75 / 49 / 35 % | 79 / 57 / 45 % | 82 / 59 / 49 % | 86 / 69 / 53 % | 88 / 68 / 50 % |

Encore souvent ratés : sacs à main (8 %), livres (10 %), couteaux (13 %), cuillères (16 %).

Sur les photos Open Images, les animaux annoncés sont justes 78 % du temps (80 % avec un seul œil) et les objets 55 % (68 %) ; beaucoup de ces objets « faux » sont des oublis des annotateurs.

Une chose hors de son vocabulaire reçoit parfois le nom d'une autre : un pistolet a été pris pour des ciseaux, une théière pour un vase.

Vitesse sur une RTX 5060 portable, spécialistes compris : 63 ms pour la moitié des photos, moins de 105 ms pour 95 %. Avec la lecture des textes : 350 ms.

## Nom

Le projet s'est d'abord appelé Iris. Les fichiers d'entraînement (`iris_v1.pt`, `iris_v3.pt`...) gardent ce nom ; `assembler.py` en tire la version publiable dans `modeles/roeh`.

## Limites

- Le genre et l'âge sont des estimations d'après l'apparence, parfois fausses.
- Roeh ne reconnaît l'identité de personne.
- Ce n'est pas un outil de sécurité : ne pas s'y fier pour traverser une rue ou éviter un obstacle.

## Licences

Modèle de départ et bibliothèque : Ultralytics YOLOv8, sous AGPL-3.0. Publier Roeh implique d'en publier le code sous une licence compatible, ou d'acheter une licence commerciale. Photos et annotations : Open Images (Google), FairFace et Visual Genome (CC BY 4.0). Détecteur de visages : YuNet (MIT). Assistant d'étiquetage : SigLIP 2 (Apache 2.0).
