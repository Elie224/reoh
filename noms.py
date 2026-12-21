"""Ce que Roeh sait nommer : classe Open Images -> nom français et genre."""

PERSONNES = {
    "Man": ("homme", "m"), "Woman": ("femme", "f"),
    "Boy": ("garçon", "m"), "Girl": ("fille", "f"),
    "Person": ("personne", "f"),
}


def _lire(texte):
    sortie = {}
    for ligne in texte.strip().splitlines():
        anglais, francais, genre = (x.strip() for x in ligne.split("|"))
        sortie[anglais] = (francais, genre)
    return sortie


ANIMAUX = _lire("""
Dog|chien|m
Cat|chat|m
Horse|cheval|m
Cattle|vache|f
Bull|taureau|m
Sheep|mouton|m
Goat|chèvre|f
Pig|cochon|m
Chicken|poule|f
Duck|canard|m
Goose|oie|f
Turkey|dinde|f
Rabbit|lapin|m
Hamster|hamster|m
Mouse|souris|f
Squirrel|écureuil|m
Hedgehog|hérisson|m
Fox|renard|m
Deer|cerf|m
Brown bear|ours brun|m
Polar bear|ours polaire|m
Panda|panda|m
Lion|lion|m
Tiger|tigre|m
Leopard|léopard|m
Cheetah|guépard|m
Elephant|éléphant|m
Giraffe|girafe|f
Zebra|zèbre|m
Rhinoceros|rhinocéros|m
Hippopotamus|hippopotame|m
Camel|chameau|m
Kangaroo|kangourou|m
Koala|koala|m
Monkey|singe|m
Crocodile|crocodile|m
Snake|serpent|m
Lizard|lézard|m
Tortoise|tortue|f
Sea turtle|tortue marine|f
Frog|grenouille|f
Eagle|aigle|m
Owl|chouette|f
Parrot|perroquet|m
Swan|cygne|m
Penguin|manchot|m
Ostrich|autruche|f
Bird|oiseau|m
Fish|poisson|m
Goldfish|poisson rouge|m
Shark|requin|m
Dolphin|dauphin|m
Whale|baleine|f
Butterfly|papillon|m
Bee|abeille|f
Ladybug|coccinelle|f
Spider|araignée|f
Snail|escargot|m
""")

OBJETS = _lire("""
Chair|chaise|f
Couch|canapé|m
Table|table|f
Desk|bureau|m
Bed|lit|m
Stool|tabouret|m
Bench|banc|m
Bookcase|bibliothèque|f
Wardrobe|armoire|f
Door|porte|f
Window|fenêtre|f
Stairs|escalier|m
Curtain|rideau|m
Lamp|lampe|f
Mirror|miroir|m
Pillow|oreiller|m
Clock|horloge|f
Vase|vase|m
Houseplant|plante|f
Flower|fleur|f
Tree|arbre|m
Picture frame|cadre|m
Candle|bougie|f
Towel|serviette|f
Waste container|poubelle|f
Toilet|toilettes|fp
Sink|évier|m
Bathtub|baignoire|f
Tap|robinet|m
Refrigerator|réfrigérateur|m
Oven|four|m
Microwave oven|micro-ondes|m
Washing machine|machine à laver|f
Kettle|bouilloire|f
Toaster|grille-pain|m
Frying pan|poêle|f
Plate|assiette|f
Bowl|bol|m
Mug|tasse|f
Wine glass|verre à pied|m
Bottle|bouteille|f
Fork|fourchette|f
Knife|couteau|m
Spoon|cuillère|f
Book|livre|m
Pen|stylo|m
Scissors|ciseaux|mp
Laptop|ordinateur portable|m
Computer monitor|écran|m
Computer keyboard|clavier|m
Computer mouse|souris d'ordinateur|f
Mobile phone|téléphone|m
Television|télévision|f
Remote control|télécommande|f
Headphones|casque audio|m
Camera|appareil photo|m
Printer|imprimante|f
Watch|montre|f
Glasses|lunettes|fp
Sunglasses|lunettes de soleil|fp
Hat|chapeau|m
Backpack|sac à dos|m
Handbag|sac à main|m
Suitcase|valise|f
Umbrella|parapluie|m
Box|boîte|f
Plastic bag|sac en plastique|m
Teddy bear|ours en peluche|m
Doll|poupée|f
Ball|balle|f
Football|ballon de football|m
Guitar|guitare|f
Piano|piano|m
Car|voiture|f
Bus|bus|m
Truck|camion|m
Van|camionnette|f
Motorcycle|moto|f
Bicycle|vélo|m
Train|train|m
Boat|bateau|m
Airplane|avion|m
Wheelchair|fauteuil roulant|m
Crutch|béquille|f
Skateboard|skateboard|m
Traffic light|feu de circulation|m
Stop sign|panneau stop|m
Street light|lampadaire|m
Fire hydrant|bouche d'incendie|f
Ladder|échelle|f
Hammer|marteau|m
Screwdriver|tournevis|m
Toothbrush|brosse à dents|f
Apple|pomme|f
Banana|banane|f
Orange|orange|f
Strawberry|fraise|f
Tomato|tomate|f
Carrot|carotte|f
Bread|pain|m
Cake|gâteau|m
Pizza|pizza|f
""")

TOUT = {**PERSONNES, **ANIMAUX, **OBJETS}  # ce que l'œil sait dire ; l'ordre compte, ne rien y ajouter
LEXIQUE, _ANIMAUX = dict(TOUT), set(ANIMAUX)  # tout ce que Roeh sait dire, complété par mots.py

_PLURIELS = {
    "cheval": "chevaux",
    "orignal": "orignaux", "chou": "choux", "chou-fleur": "choux-fleurs", "lit de bébé": "lits de bébé", "jeu de bowling": "jeux de bowling",
    "jeu d'échecs": "jeux d'échecs", "cerf-volant": "cerfs-volants", "porc-épic": "porcs-épics", "rouge-gorge": "rouges-gorges",
    "orang-outan": "orangs-outans", "chasse-neige": "chasse-neige", "gratte-ciel": "gratte-ciel", "essuie-tout": "essuie-tout",
    "lave-vaisselle": "lave-vaisselle", "pop-corn": "pop-corn", "jus de fruits": "jus de fruits", "Rubik's Cube": "Rubik's Cubes",
    "table de chevet": "tables de chevet", "chariot de supermarché": "chariots de supermarché", "cabane dans un arbre": "cabanes dans un arbre",
    "bonhomme de neige": "bonshommes de neige", "poêle à bois": "poêles à bois", "panier pour chien": "paniers pour chien", "cocotte-minute": "cocottes-minute",
    "micro-ondes": "micro-ondes",
    "grille-pain": "grille-pain",
    "panneau stop": "panneaux stop",
}
_NOMBRES = ["zéro", "un", "deux", "trois", "quatre", "cinq", "six",
            "sept", "huit", "neuf", "dix"]
_LIAISONS = {"de", "à", "en"}


def pluriel(nom):
    if nom in _PLURIELS:
        return _PLURIELS[nom]
    mots, fini = [], False
    for mot in nom.split():
        fini = fini or mot in _LIAISONS or mot.startswith("d'")
        if not fini and mot[-1] not in "sxz":
            mot += "x" if mot.endswith("eau") else "s"
        mots.append(mot)
        # « souris d'ordinateur » : tout ce qui suit la liaison reste invariable
    return " ".join(mots)


def nombre(n):
    return _NOMBRES[n] if n < len(_NOMBRES) else str(n)


def compter(classe, n):
    """compter('Dog', 2) -> 'deux chiens'"""
    nom, genre = LEXIQUE[classe]
    if genre.endswith("p"):  # toujours au pluriel : lunettes, ciseaux
        return f"des {nom}"
    if n == 1:
        return f"{'un' if genre == 'm' else 'une'} {nom}"
    return f"{nombre(n)} {pluriel(nom)}"


def apprendre(animaux, objets):
    """Ajoute des mots au lexique, sans toucher à ceux de l'œil."""
    LEXIQUE.update({**animaux, **objets})
    _ANIMAUX.update(animaux)


def famille(classe):
    if classe in PERSONNES:
        return "Personnes"
    return "Animaux" if classe in _ANIMAUX else "Objets"
