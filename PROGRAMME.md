# Programme de Roeh

But : une petite IA rapide et précise, qui regarde une photo et la raconte en français, sans Internet.

## Budget

- Moins de 100 Mo en tout.
- Moins de 0,1 seconde par photo sur une RTX 5060.
- Aucune nouveauté ne doit faire baisser la note de l'œil (68,7 pour Roeh 0.10.0).

## Architecture

Photo → **l'œil** (détection) → **petits spécialistes** (âge, lieu, posture, couleurs) → phrase assemblée par le code.

La phrase ne mentionne que ce que les modèles ont détecté. Les questions libres et le raisonnement sont hors de portée à cette taille : ils ne font plus partie du but.

## Qui fait quoi

- **Claude** conçoit les leçons, écrit le code et les examens, analyse les erreurs.
- **L'assistant**, un grand modèle ouvert, étiquette des milliers de photos. Il ne fait pas partie de Roeh à la fin.
- **Les humains** ont le dernier mot : les examens utilisent des réponses vérifiées par des personnes.

## Leçons

| Leçon | Contenu | Réponses de référence | État |
|---|---|---|---|
| 1. Voir | Animaux, objets, personnes | Open Images | Faite |
| 2. Cerveau plus gros | YOLOv8s, puis moyenne des poids | Open Images | Faite : Roeh v1 |
| 3. Âge apparent | Enfant, jeune, adulte, âgée, ou silence | FairFace (CC BY 4.0) | Faite |
| 4. Lieu et posture | À la plage, dans une cuisine ; assis, debout, allongé | Open Images (annotations CC BY 4.0) | Faite |
| 5. Couleurs | « une femme en rouge », « un vélo bleu » | Visual Genome (CC BY 4.0) | Faite |
| 6. Relations simples | À côté de, sur, tient | Open Images | Faite |
| 7. Raconter | Assembler une phrase naturelle | Relecture des phrases | Faite |
| 8. Lire | Texte visible | TextOCR (CC BY 4.0) | Faite avec un outil existant, en option car lente |
| 9. Points faibles | Photos abîmées, confusions, objets oubliés, œil plus gros si utile | Open Images | Faite |
| 10. Objets du quotidien | Photos COCO, annotations complétées par deux professeurs | COCO (CC BY 4.0), Open Images | Faite |
| 11. Deux avis | Un second œil pour les objets du quotidien, et quand le croire | COCO (CC BY 4.0), Open Images | Faite |

## Assistant

Candidat : SigLIP 2 So400m (Google, Apache 2.0). Il donne un score par étiquette, ce qui transmet aussi ses hésitations, et ne peut pas inventer une étiquette hors de la liste. Une étiquette qu'il maîtrise mal ne lui est pas confiée. Second choix, plus lent : Qwen3.5-4B (Apache 2.0).

## Règles

- Une licence est vérifiée avant chaque leçon. Écartés : MIAP, qui interdit les classifieurs d'âge et de genre, et les images de Places365, réservées à la recherche et à l'enseignement.
- Une seule leçon à la fois sur la carte, et aucun résultat annoncé sans examen sur des photos jamais vues.
- Les photos de validation d'Open Images servent aux examens, jamais aux leçons.
- Un élève qui progresse au total mais recule sur une matière est signalé comme tel.
- Roeh a le droit de se taire quand il doute.
- Roeh n'identifie personne et n'annonce pas l'origine des gens.

## Reste à faire

- Petits objets du quotidien (sacs, vaisselle, livres) : encore presque jamais trouvés à l'examen externe, malgré la leçon 10.
- Les 5 % de photos les plus lentes dépassent 100 ms.
- Photos réelles de téléphone.
- Fiche du modèle, démonstration, puis publication avec l'accord de l'auteur.

## Frontière

Roeh décrit ce qui se voit, jamais ce que cela signifie.

| Niveau | Exemple | Règle |
|---|---|---|
| Observation | « Une personne tient un téléphone. » | Permise au-dessus du seuil de confiance |
| Interprétation visuelle limitée | « Une personne semble marcher. » | Permise, avec un mot qui marque le doute |
| Déduction | « Cette personne vole un téléphone. » | Interdite |

Interdits aussi : identité, origine, émotion, état de santé, intention, âge exact.

Usages exclus : surveillance intrusive, identification biométrique, suivi de personnes à leur insu. Les autres applications légitimes de vision artificielle restent possibles.

## Composants

Un seul produit public, Roeh, fait de six composants.

| Composant | Contenu | Lit les calculs internes de Core |
|---|---|---|
| Roeh Core | L'œil : YOLOv8 spécialisé sur 165 classes | - |
| Roeh Scene | Lieu | Oui |
| Roeh Human | Posture et âge apparent | Posture oui, âge non |
| Roeh Color | Couleurs des vêtements, objets et animaux | Non |
| Roeh Relations | Liens entre personnes et objets | Oui |
| Roeh Engine | Seuils, règles et phrases, sans réseau de neurones | Non |

Dépendance externe facultative : PP-OCRv5, pour lire les textes.

## Versions

| Version | Signification |
|---|---|
| v1.0 | Première version stable |
| v1.1 | Amélioration d'un spécialiste, des seuils ou des règles |
| v1.2 | Ajout d'une capacité compatible |
| v2.0 | Changement majeur d'architecture ou rupture de compatibilité |

C'est la compatibilité réelle qui décide du numéro. Un changement de Core impose de réentraîner ou de revalider Scene, Relations et la posture, puis de repasser tous les examens.

## Leçon 12 : donner le bon nom

Pas une nouvelle fonction : la correction du plus gros défaut. L'œil trouve, un petit spécialiste (9 Mo) donne le nom parmi 583 mots.
Son professeur est SigLIP 2. Il n'est gardé que si Roeh nomme juste plus souvent sans se tromper davantage.
