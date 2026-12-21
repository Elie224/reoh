"""python tests.py"""
from collections import Counter

from noms import compter
from scene import Memoire, Vu, fusionner, phrase, recenser

B, C = (0, 0, 100, 200), (5, 0, 102, 200)
assert compter("Dog", 2) == "deux chiens"
assert compter("Horse", 3) == "trois chevaux"
assert compter("Woman", 1) == "une femme"
assert compter("Computer mouse", 2) == "deux souris d'ordinateur"
assert compter("Backpack", 2) == "deux sacs à dos"
assert compter("Laptop", 2) == "deux ordinateurs portables"
assert compter("Knife", 2) == "deux couteaux"
assert compter("Glasses", 1) == "des lunettes"
assert [v.classe for v in fusionner([Vu("Man", .6, B), Vu("Woman", .5, C)])] == ["Person"]
assert [v.classe for v in fusionner([Vu("Man", .9, B), Vu("Woman", .4, C)])] == ["Man"]
assert [v.classe for v in fusionner([Vu("Person", .9, B), Vu("Girl", .4, C)])] == ["Girl"]
assert len(fusionner([Vu("Man", .9, B), Vu("Man", .8, (300, 0, 400, 200))])) == 2
vus = [Vu("Boy", .9, (0, 0, 100, 99)), Vu("Dog", .9, (250, 0, 350, 99)), Vu("Chair", .9, (500, 0, 600, 99))]
assert phrase(recenser(vus, 600)) == "À gauche, un garçon. Devant, un chien. À droite, une chaise."
m = Memoire(3)
cle = ("devant", "Cat")
m.ajouter(Counter({cle: 1})); m.ajouter(Counter({cle: 1}))
assert m.ajouter(Counter())[cle] == 1 and m.ajouter(Counter())[cle] == 0
print("Tous les tests passent.")
from lecon2 import oubliees

annotees = [("Man", .1, .1, .4, .9)]
vus = [Vu("Man", .9, (.11, .1, .4, .9)), Vu("Person", .6, (.15, .2, .3, .5)), Vu("Woman", .8, (.6, .1, .9, .9))]
assert [o[0] for o in oubliees(vus, annotees)] == ["Woman"]
print("Leçon 2 : tests passés.")

from recit import Element, raconter

P = lambda c, x=250, **k: Element(c, .9, (x, 0, x + 100, 200), cote="gauche" if x < 200 else "droite" if x > 400 else "devant", **k)
assis, allonge = "/m/015c4z", "/m/051_dmw"
CAS = [
    (([P("Woman", 0, age="âgée", couleur="red", posture=assis), P("Dog", couleur="black")], "Park"),
     "Dans un parc. À gauche, une femme plutôt âgée en rouge assise. Au centre, un chien noir."),
    (([P("Boy", posture="mouvement")],), "Un garçon qui semble en mouvement."),
    (([P("Girl", 450, age="adulte")],), "À droite, une femme."),
    (([P("Person", age="enfant", posture=allonge)], "Beach"), "À la plage, un enfant allongé."),
    (([P("Chair", couleur="white"), P("Chair", couleur="white"), P("Vase", couleur="orange")],),
     "Deux chaises blanches et un vase orange."),
    (([P("Glasses", couleur="green")],), "Des lunettes vertes."),
    (([P("Man")] * 4 + [P("Dog", 0)], "Street"), "Dans une rue, un groupe d'au moins 4 personnes. À gauche, un chien."),
    (([], "Beach"), "À la plage."),
    (([], "Forest", ["Koala"]), "Dans une forêt, je crois voir un koala, mais je n'en suis pas sûr."),
    (([P("Dog")], None, ["Tree", "Bench"]), "Un chien. Peut-être aussi un arbre et un banc."),
    (([P("Car", couleur="red"), P("Car"), P("Car")],), "Trois voitures dont une rouge."),
    (([],), "Je ne reconnais rien sur cette photo."),
    (([], None, (), ["STOP"]), "Je lis : « STOP »."),
    (([P("Car")], None, (), ["TAXI", "PARIS"]), "Une voiture. Je lis : « TAXI », « PARIS »."),
    (([P("Woman", posture=assis, relations=[("tient", "Wine glass"), ("table", "Table")]), P("Wine glass", raconte=True)],),
     "Une femme assise à une table qui tient un verre à pied."),
    (([P("Man", posture="mouvement", relations=[("monte", "Bicycle"), ("porte", "Sunglasses")])],),
     "Un homme à vélo avec des lunettes de soleil."),
    (([P("Boy", relations=[("joue", "Guitar"), ("tient", "Dog")])],),
     "Un garçon qui joue de la guitare et qui tient un chien."),
    (([P("Man", posture="mouvement", relations=[("tient", "Dog"), ("porte", "Sunglasses")])],),
     "Un homme avec des lunettes de soleil qui semble en mouvement et qui tient un chien."),
    (([P("Man", relations=[("monte", "Car")])],), "Un homme dans une voiture."),
    (([P("Ostrich", 0), P("Ostrich"), P("Ostrich", 450)],), "Trois autruches."),
    (([P("Train", 0), P("Train")], "Train station"), "Dans une gare, deux trains."),
    (([P("Person", 0), P("Boat", 0), P("Boat"), P("Dog", 450)],), "Deux bateaux. À gauche, une personne. À droite, un chien."),
    (([P("Person"), P("Person")],), "Deux personnes."),
    (([P("Carrot", 0), P("Carrot"), P("Knife")],), "Deux carottes et un couteau."),
    (([P("Man")] * 4 + [P("Train", 0), P("Train", 450), P("Dog", 0)],), "Un groupe d'au moins 4 personnes. Deux trains. À gauche, un chien."),
    (([P("Eggplant"), P("Teapot", 0, couleur="white")],), "À gauche, une théière blanche. Au centre, une aubergine."),
]
for entree, attendu in CAS:
    assert raconter(*entree) == attendu, raconter(*entree)
print("Récit : tests passés.")

from mots import NEUFS, NOMS, convient
from nommeur import CAS as SITUATIONS
from nommeur import choisir, propositions
from recit import reliable
from scene import AFFIRMER_A_DEUX

assert len(NOMS) == len(set(NOMS)) and all(compter(n, 2) for n in NEUFS)
assert convient("Bird", "Owl") is True and convient("Owl", "Bird") is None and convient("Vase", "Teapot") is False
assert reliable("Sailboat") == "Boat" and reliable("Teapot") is None
avis = [0.0] * (len(NOMS) + 1)
avis[NOMS.index("Great grey owl")] = 0.9
cas = {n: SITUATIONS[c] for n, c, _ in propositions(Vu("Bird", .8, B), avis, .3)}
assert set(cas) == {"Bird", "Owl", "Great grey owl"} and set(cas.values()) == {"les deux d'accord"}
assert choisir([("Bird", .95), ("Owl", .8), ("Great grey owl", .5)], AFFIRMER_A_DEUX) == ("Owl", .8)
assert choisir([("Knife", .2), ("Eggplant", .4)], AFFIRMER_A_DEUX) == ("Eggplant", .4)
print("Nommeur : tests passés.")
