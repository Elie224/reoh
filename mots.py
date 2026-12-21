"""Le vocabulaire du nommeur : les mots de l'œil (noms.py), et ceux que l'œil ne sait pas dire.

L'œil trouve les choses, le nommeur choisit leur nom ici. Les mots trop vagues (« outil ») n'y sont pas.
"""
from noms import PERSONNES, TOUT, _lire, apprendre

ANIMAUX_EN_PLUS = _lire("""
Alpaca|alpaga|m
Ant|fourmi|f
Antelope|antilope|f
Armadillo|tatou|m
Bat (Animal)|chauve-souris|f
Beetle|scarabée|m
Blue jay|geai bleu|m
Canary|canari|m
Caterpillar|chenille|f
Centipede|mille-pattes|m
Crab|crabe|m
Dragonfly|libellule|f
Falcon|faucon|m
Harbor seal|phoque|m
Jaguar (Animal)|jaguar|m
Jellyfish|méduse|f
Lobster|homard|m
Lynx|lynx|m
Magpie|pie|f
Mule|mulet|m
Otter|loutre|f
Oyster|huître|f
Porcupine|porc-épic|m
Raccoon|raton laveur|m
Raven|corbeau|m
Rays and skates|raie|f
Red panda|panda roux|m
Scorpion|scorpion|m
Sea lion|otarie|f
Seahorse|hippocampe|m
Shrimp|crevette|f
Skunk|mouffette|f
Sparrow|moineau|m
Squid|calmar|m
Starfish|étoile de mer|f
Woodpecker|pic|m
Worm|ver|m
Ferret|furet|m
Great grey owl|chouette lapone|f
Meerkat|suricate|m
Wolf|loup|m
Bison|bison|m
Donkey|âne|m
Gorilla|gorille|m
Chimpanzee|chimpanzé|m
Orangutan|orang-outan|m
Lemur|lémurien|m
Baboon|babouin|m
Flamingo|flamant rose|m
Peafowl|paon|m
Pigeons and doves|pigeon|m
Gull|mouette|f
Heron|héron|m
White stork|cigogne|f
European robin|rouge-gorge|m
Pelican|pélican|m
Toucan|toucan|m
Hummingbird|colibri|m
Vulture|vautour|m
Crane (Bird)|grue|f
Emu|émeu|m
Beaver|castor|m
Moose|élan|m
Reindeer|renne|m
Guinea pig|cochon d'Inde|m
Chameleon|caméléon|m
Iguana|iguane|m
Gecko|gecko|m
Toad|crapaud|m
Salamander|salamandre|f
Octopus|pieuvre|f
Llama|lama|m
Yak|yak|m
Grasshopper|sauterelle|f
Mosquito|moustique|m
Fly|mouche|f
Moth|papillon de nuit|m
Wasp|guêpe|f
Bumblebee|bourdon|m
Hyena|hyène|f
Warthog|phacochère|m
""")

OBJETS_EN_PLUS = _lire("""
Accordion|accordéon|m
Adhesive tape|rouleau de ruban adhésif|m
Alarm clock|réveil|m
Ambulance|ambulance|f
Artichoke|artichaut|m
Axe|hache|f
Bagel|bagel|m
Balloon|ballon gonflable|m
Banjo|banjo|m
Barge|péniche|f
Barrel|tonneau|m
Baseball bat|batte de baseball|f
Baseball glove|gant de baseball|m
Beaker|bécher|m
Beehive|ruche|f
Beer|bière|f
Bell pepper|poivron|m
Belt|ceinture|f
Bicycle helmet|casque de vélo|m
Billboard|panneau publicitaire|m
Billiard table|table de billard|f
Binoculars|jumelles|fp
Blender|mixeur|m
Boot|botte|f
Bottle opener|décapsuleur|m
Bow and arrow|arc|m
Bowling equipment|jeu de bowling|m
Briefcase|mallette|f
Broccoli|brocoli|m
Burrito|burrito|m
Bust|buste|m
Cabbage|chou|m
Calculator|calculatrice|f
Can opener|ouvre-boîte|m
Candy|bonbon|m
Cannon|canon|m
Canoe|canoë|m
Cantaloupe|melon|m
Cart|charrette|f
Cassette deck|lecteur de cassettes|m
Castle|château|m
Cat furniture|arbre à chat|m
Ceiling fan|ventilateur de plafond|m
Cello|violoncelle|m
Chainsaw|tronçonneuse|f
Cheese|fromage|m
Chest of drawers|commode|f
Chime|carillon|m
Chisel|ciseau à bois|m
Chopsticks|baguettes|fp
Christmas tree|sapin de Noël|m
Coat|manteau|m
Cocktail|cocktail|m
Cocktail shaker|shaker|m
Coconut|noix de coco|f
Coffee|café|m
Coffeemaker|cafetière|f
Coin|pièce de monnaie|f
Common fig|figue|f
Common sunflower|tournesol|m
Cookie|biscuit|m
Corded phone|téléphone à fil|m
Cricket ball|balle de cricket|f
Croissant|croissant|m
Crown|couronne|f
Cucumber|concombre|m
Cupboard|placard|m
Cutting board|planche à découper|f
Dice|dé|m
Dinosaur|dinosaure|m
Dishwasher|lave-vaisselle|m
Dog bed|panier pour chien|m
Door handle|poignée de porte|f
Doughnut|beignet|m
Dress|robe|f
Drill (Tool)|perceuse|f
Drinking straw|paille|f
Drum|tambour|m
Dumbbell|haltère|m
Earrings|boucles d'oreilles|fp
Egg (Food)|œuf|m
Envelope|enveloppe|f
Eraser|gomme|f
Fax|fax|m
Filing cabinet|classeur à tiroirs|m
Fireplace|cheminée|f
Flag|drapeau|m
Flashlight|lampe de poche|f
Flowerpot|pot de fleurs|m
Flute|flûte|f
Flying disc|frisbee|m
Food processor|robot de cuisine|m
Football helmet|casque de football américain|m
Fountain|fontaine|f
French fries|frites|fp
French horn|cor|m
Garden Asparagus|asperge|f
Gas stove|gazinière|f
Glove|gant|m
Goggles|lunettes de protection|fp
Golf ball|balle de golf|f
Golf cart|voiturette de golf|f
Gondola|gondole|f
Grape|grappe de raisin|f
Grapefruit|pamplemousse|m
Guacamole|bol de guacamole|m
Hair dryer|sèche-cheveux|m
Hamburger|hamburger|m
Handgun|pistolet|m
Harmonica|harmonica|m
Harp|harpe|f
Harpsichord|clavecin|m
Heater|radiateur|m
Helicopter|hélicoptère|m
Helmet|casque|m
High heels|chaussures à talons|fp
Honeycomb|rayon de miel|m
Hot dog|hot-dog|m
Ice cream|glace|f
Infant bed|lit de bébé|m
Ipod|baladeur|m
Jacket|veste|f
Jacuzzi|jacuzzi|m
Jeans|jean|m
Jet ski|jet-ski|m
Jug|cruche|f
Juice|jus de fruits|m
Kite|cerf-volant|m
Ladle|louche|f
Lantern|lanterne|f
Lavender (Plant)|pied de lavande|m
Lemon|citron|m
Light bulb|ampoule|f
Light switch|interrupteur|m
Lighthouse|phare|m
Lily|lys|m
Limousine|limousine|f
Lipstick|rouge à lèvres|m
Mango|mangue|f
Maracas|maracas|fp
Measuring cup|verre doseur|m
Mechanical fan|ventilateur|m
Microphone|micro|m
Milk|lait|m
Missile|missile|m
Mixer|batteur|m
Muffin|muffin|m
Mushroom|champignon|m
Musical keyboard|clavier de musique|m
Nail (Construction)|clou|m
Necklace|collier|m
Nightstand|table de chevet|f
Oboe|hautbois|m
Organ (Musical Instrument)|orgue|m
Paddle|pagaie|f
Palm tree|palmier|m
Pancake|pancake|m
Paper towel|essuie-tout|m
Parachute|parachute|m
Parking meter|parcmètre|m
Pasta|plat de pâtes|m
Pastry|pâtisserie|f
Peach|pêche|f
Pear|poire|f
Pencil case|trousse|f
Pencil sharpener|taille-crayon|m
Perfume|parfum|m
Personal flotation device|gilet de sauvetage|m
Picnic basket|panier de pique-nique|m
Pineapple|ananas|m
Pitcher (Container)|pichet|m
Pizza cutter|roulette à pizza|f
Platter|plat|m
Pomegranate|grenade|f
Popcorn|pop-corn|m
Poster|affiche|f
Potato|pomme de terre|f
Power plugs and sockets|prise électrique|f
Pressure cooker|cocotte-minute|f
Pretzel|bretzel|m
Pumpkin|citrouille|f
Punching bag|sac de frappe|m
Racket|raquette|f
Radish|radis|m
Ratchet (Device)|clé à cliquet|f
Rifle|fusil|m
Ring binder|classeur|m
Rocket|fusée|f
Roller skates|patins à roulettes|mp
Rose|rose|f
Rugby ball|ballon de rugby|m
Ruler|règle|f
Salad|salade|f
Salt and pepper shakers|salière|f
Sandal|sandale|f
Sandwich|sandwich|m
Saucer|soucoupe|f
Saxophone|saxophone|m
Scale|balance|f
Scarf|écharpe|f
Scoreboard|tableau d'affichage|m
Sculpture|sculpture|f
Segway|gyropode|m
Serving tray|plateau|m
Sewing machine|machine à coudre|f
Shirt|chemise|f
Shorts|short|m
Shower|douche|f
Ski|ski|m
Skirt|jupe|f
Skull|crâne|m
Skyscraper|gratte-ciel|m
Slow cooker|mijoteuse|f
Snowboard|snowboard|m
Snowman|bonhomme de neige|m
Snowmobile|motoneige|f
Snowplow|chasse-neige|m
Soap dispenser|distributeur de savon|m
Sock|chaussette|f
Spatula|spatule|f
Squash (Plant)|courge|f
Stapler|agrafeuse|f
Stationary bicycle|vélo d'appartement|m
Stethoscope|stéthoscope|m
Stretcher|brancard|m
Submarine|sous-marin|m
Suit|costume|m
Surfboard|planche de surf|f
Sushi|sushi|m
Swim cap|bonnet de bain|m
Swimming pool|piscine|f
Sword|épée|f
Syringe|seringue|f
Table tennis racket|raquette de ping-pong|f
Tablet computer|tablette|f
Taco|taco|m
Tank|char|m
Tart|tarte|f
Taxi|taxi|m
Tea|thé|m
Teapot|théière|f
Telephone|téléphone|m
Tennis ball|balle de tennis|f
Tennis racket|raquette de tennis|f
Tent|tente|f
Tiara|diadème|m
Tie|cravate|f
Tin can|boîte de conserve|f
Toilet paper|rouleau de papier toilette|m
Torch|torche|f
Tower|tour|f
Treadmill|tapis de course|m
Tree house|cabane dans un arbre|f
Tripod|trépied|m
Trombone|trombone|m
Trousers|pantalon|m
Trumpet|trompette|f
Unicycle|monocycle|m
Violin|violon|m
Volleyball (Ball)|ballon de volley|m
Waffle|gaufre|f
Waffle iron|gaufrier|m
Watermelon|pastèque|f
Whisk|fouet|m
Whiteboard|tableau blanc|m
Wine|verre de vin|m
Wine rack|casier à bouteilles|m
Wok|wok|m
Wood-burning stove|poêle à bois|m
Wrench|clé à molette|f
Zucchini|courgette|f
Eggplant|aubergine|f
Handheld game console|console de jeu portable|f
Onion|oignon|m
Garlic|tête d'ail|f
Cauliflower|chou-fleur|m
Lettuce|laitue|f
Pea|petits pois|mp
Corn on the cob|épi de maïs|m
Cherry|cerise|f
Raspberry|framboise|f
Blueberry|myrtille|f
Chili pepper|piment|m
Rice|plat de riz|m
Soup|soupe|f
Omelette|omelette|f
Baguette|baguette|f
Steak|steak|m
Sausage|saucisse|f
Macaroon|macaron|m
Cupcake|cupcake|m
Chocolate|chocolat|m
Loudspeaker|enceinte|f
Game controller|manette de jeu|f
Video game console|console de jeu|f
Hard disk drive|disque dur|m
Typewriter|machine à écrire|f
Radio|poste de radio|m
Globe|globe terrestre|m
Bucket|seau|m
Lawn mower|tondeuse à gazon|f
Fire extinguisher|extincteur|m
Ring|bague|f
Bracelet|bracelet|m
Slipper|chausson|m
Sneakers|baskets|fp
Mask|masque|m
Tractor|tracteur|m
Scooter|scooter|m
Tram|tramway|m
Bulldozer|bulldozer|m
Fire apparatus|camion de pompiers|m
Police car|voiture de police|f
Travel trailer|caravane|f
Hot air balloon|montgolfière|f
Sailboat|voilier|m
Kayak|kayak|m
Ferry|ferry|m
Windmill|moulin à vent|m
Wind turbine|éolienne|f
Chess|jeu d'échecs|m
Rubik's cube|Rubik's Cube|m
Ukulele|ukulélé|m
Bagpipes|cornemuse|f
Carpet|tapis|m
Blanket|couverture|f
Basket|panier|m
Hammock|hamac|m
Trophy|trophée|m
Medal|médaille|f
Banknote|billet de banque|m
Cactus|cactus|m
Orchid|orchidée|f
Daisy|marguerite|f
Tulip|tulipe|f
Bell|cloche|f
Mailbox|boîte aux lettres|f
Shopping cart|chariot de supermarché|m
Vending machine|distributeur automatique|m
Arcade game|borne d'arcade|f
Dartboard|cible de fléchettes|f
Barbecue grill|barbecue|m
Baby carriage|poussette|f
Robot|robot|m
Trampoline|trampoline|m
""")
apprendre(ANIMAUX_EN_PLUS, OBJETS_EN_PLUS)

NEUFS = {**ANIMAUX_EN_PLUS, **OBJETS_EN_PLUS}
# Deux mots d'Open Images, un seul mot chez nous.
IDENTIQUES = {
    "Studio couch": "Couch", "Sofa bed": "Couch", "Loveseat": "Couch", "Coffee cup": "Mug", "Coffee table": "Table",
    "Kitchen & dining room table": "Table", "Desk": "Table", "Digital clock": "Clock", "Wall clock": "Clock", "Kitchen knife": "Knife",
    "Dagger": "Knife", "Computer monitor": "Television", "Sombrero": "Hat", "Cowboy hat": "Hat", "Sun hat": "Hat", "Fedora": "Hat",
    "Goldfish": "Fish", "Cabinetry": "Cupboard", "Closet": "Wardrobe", "Bathroom cabinet": "Cupboard", "Winter melon": "Squash (Plant)",
    "Bronze sculpture": "Sculpture", "Turtle": "Tortoise", "Bear": "Brown bear", "Shotgun": "Rifle", "Submarine sandwich": "Sandwich",
    "Mixing bowl": "Bowl", "Miniskirt": "Skirt", "Computer printer": "Printer", "Table lamp": "Lamp", "Maple": "Tree", "Willow": "Tree"}
# Le mot général convient encore quand le mot précis n'est pas sûr.
GENERAL = {
    **dict.fromkeys("""Duck|Goose|Swan|Eagle|Owl|Parrot|Penguin|Ostrich|Chicken|Turkey|Blue jay|Canary|Falcon|Magpie|Raven|Sparrow|Woodpecker|Flamingo|Peafowl
Pigeons and doves|Gull|Heron|White stork|European robin|Pelican|Toucan|Hummingbird|Vulture|Crane (Bird)|Emu""".replace("\n", "|").split("|"), "Bird"),
    "Great grey owl": "Owl", "Bull": "Cattle", "Football": "Ball", "Van": "Car", "Taxi": "Car", "Limousine": "Car", "Police car": "Car", "Ambulance": "Car",
    "Fire apparatus": "Truck", "Snowplow": "Truck", "Stool": "Chair", "Infant bed": "Bed", "Mule": "Horse", "Gas stove": "Oven", "Alarm clock": "Clock",
    "Nightstand": "Table", "Billiard table": "Table", "Gorilla": "Monkey", "Chimpanzee": "Monkey", "Orangutan": "Monkey", "Lemur": "Monkey",
    "Baboon": "Monkey", "Iguana": "Lizard", "Gecko": "Lizard", "Chameleon": "Lizard", "Toad": "Frog", "Moth": "Butterfly", "Reindeer": "Deer", "Moose": "Deer",
    "Antelope": "Deer", "Bumblebee": "Bee", "Canoe": "Boat", "Barge": "Boat", "Gondola": "Boat", "Sailboat": "Boat", "Kayak": "Boat", "Ferry": "Boat",
    "Rose": "Flower", "Lily": "Flower", "Common sunflower": "Flower", "Orchid": "Flower", "Daisy": "Flower", "Tulip": "Flower", "Lavender (Plant)": "Flower",
    "Cactus": "Houseplant", "Palm tree": "Tree", "Christmas tree": "Tree", "Wine": "Wine glass", "Baguette": "Bread", "Cupcake": "Cake",
    "Scooter": "Motorcycle", "Tram": "Train", "Cricket ball": "Ball", "Golf ball": "Ball", "Tennis ball": "Ball", "Rugby ball": "Ball",
    "Volleyball (Ball)": "Ball", "Helmet": "Hat", "Bicycle helmet": "Helmet", "Football helmet": "Helmet", "Briefcase": "Suitcase",
    "Tennis racket": "Racket", "Table tennis racket": "Racket", "Corded phone": "Telephone", "Mobile phone": "Telephone", "Ukulele": "Guitar",
    "Picnic basket": "Basket", "Handheld game console": "Video game console", "Flashlight": "Lamp", "Lantern": "Lamp"}
del GENERAL["Helmet"]
# Les photos de ces mots ne sont pas encadrées : seul un « oui » humain pour toute la photo existe.
SANS_CADRE = sorted(set("""Ferret|Great grey owl|Meerkat|Wolf|Bison|Donkey|Gorilla|Chimpanzee|Orangutan|Lemur|Baboon|Flamingo|Peafowl|Pigeons and doves|Gull
Heron|White stork|European robin|Pelican|Toucan|Hummingbird|Vulture|Crane (Bird)|Emu|Beaver|Moose|Reindeer|Guinea pig|Chameleon|Iguana|Gecko|Toad|Salamander
Octopus|Llama|Yak|Grasshopper|Mosquito|Fly|Moth|Wasp|Bumblebee|Hyena|Warthog""".replace("\n", "|").split("|")) |
                    set(list(OBJETS_EN_PLUS)[list(OBJETS_EN_PLUS).index("Eggplant"):]))

NOMS = [n for n in {**TOUT, **NEUFS} if n not in PERSONNES and n not in IDENTIQUES]


def unique(classe):
    return IDENTIQUES.get(classe, classe)


def ancetres(classe):
    """« Great grey owl » -> {Owl, Bird}"""
    sortie, classe = set(), unique(classe)
    while classe in GENERAL:
        classe = GENERAL[classe]
        sortie.add(classe)
    return sortie


def convient(dit, vrai):
    """Le nom dit est-il juste, précis ou plus général que le vrai ? None : le vrai est trop vague pour juger."""
    dit, vrai = unique(dit), unique(vrai)
    if dit == vrai or dit in ancetres(vrai):
        return True
    return None if vrai in ancetres(dit) else False

