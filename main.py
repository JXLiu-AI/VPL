import argparse
import torch
import torchvision.datasets as datasets
import torch.nn.functional as F
# import open_clip as clip
import clip
import os
import torch
from scipy.stats import wasserstein_distance
import numpy as np
from scipy.optimize import linear_sum_assignment
import numpy as np
import logging
import torch
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import json

model_names = ['RN50', 'RN101', 'ViT-B/32', 'ViT-B/16', 'ViT-L/14', 'ViT-L/14@336px']
parser = argparse.ArgumentParser(description='VPL for medical dataset')
parser.add_argument('--data_path', default='/path/to/imagenet', type=str,
                    help='dataset path')
##########
parser.add_argument('--type', default='brain', type=str,
                    help='dataset path')
##########
parser.add_argument('-a', '--arch', metavar='ARCH', default='ViT-L/14',
                    choices=model_names,
                    help='model architecture: ' +
                        ' | '.join(model_names) +
                        ' (default: ViT-L/14)')
parser.add_argument('-j', '--workers', default=8, type=int, metavar='N',
                    help='number of data loading workers (default: 8)')
parser.add_argument('--iters_proxy', default=2000, type=int, metavar='N',
                    help='number of total iterations for learning vision proxy')
parser.add_argument('--iters_sinkhorn', default=20, type=int, metavar='N',
                    help='number of total iterations for optimizing Sinkhorn distance')
parser.add_argument('-b', '--batch-size', default=256, type=int,
                    metavar='N',
                    help='mini-batch size (default: 256)')


parser.add_argument('--lr', '--learning-rate', default=10, type=float,
                    metavar='LR', help='initial learning rate', dest='lr')
parser.add_argument('--tau_t', default=0.01, type=float)
parser.add_argument('--tau_i', default=0.04, type=float)
parser.add_argument('--alpha', default=0.6, type=float)
parser.add_argument('--gamma', default=0.0, type=float)
parser.add_argument('--k', default=10, type=int)

def main():
    ###############
    logging.basicConfig(filename='New_image_classification.log', level=logging.INFO, 
                        format='%(asctime)s %(levelname)s:%(message)s')
    args = parser.parse_args()
    logging.info(f"Running with args: {args}")
    ###############
    file_path = "./feature_50_imagenet.json"
    # Initialize a variable to hold the content of the file
    imagenet_templates = None

    # Try to open and read the file
    try:
        with open(file_path, "r") as file:
            imagenet_templates = json.load(file)
    except FileNotFoundError:
        print(f"The file {file_path} was not found.")
    except json.JSONDecodeError:
        print(f"The file {file_path} could not be decoded.")
    # import pdb;pdb.set_trace()
    if args.type == "imagenet":
        imagenet_classes = ["Afghan hound", "African chameleon", "African crocodile", "African elephant", "African grey", "African hunting dog", "Airedale", "American Staffordshire terrier", "American alligator", "American black bear", "American chameleon", "American coot", "American egret", "American lobster", "Angora", "Appenzeller", "Arabian camel", "Arctic fox", "Australian terrier", "Band Aid", "Bedlington terrier", "Bernese mountain dog", "Blenheim spaniel", "Border collie", "Border terrier", "Boston bull", "Bouvier des Flandres", "Brabancon griffon", "Brittany spaniel", "CD player", "Cardigan", "Chesapeake Bay retriever", "Chihuahua", "Christmas stocking", "Crock Pot", "Dandie Dinmont", "Doberman", "Dungeness crab", "Dutch oven", "Egyptian cat", "English foxhound", "English setter", "English springer", "EntleBucher", "Eskimo dog", "European fire salamander", "European gallinule", "French bulldog", "French horn", "French loaf", "German shepherd", "German short-haired pointer", "Gila monster", "Gordon setter", "Granny Smith", "Great Dane", "Great Pyrenees", "Greater Swiss Mountain dog", "Ibizan hound", "Indian cobra", "Indian elephant", "Irish setter", "Irish terrier", "Irish water spaniel", "Irish wolfhound", "Italian greyhound", "Japanese spaniel", "Kerry blue terrier", "Komodo dragon", "Labrador retriever", "Lakeland terrier", "Leonberg", "Lhasa", "Loafer", "Madagascar cat", "Maltese dog", "Mexican hairless dog (xoloitzcuintli)", "Model T", "Newfoundland", "Norfolk terrier", "Norwegian elkhound", "Norwich terrier", "Old English sheepdog", "Pekinese", "Pembroke", "Persian cat", "Petri dish", "Polaroid camera", "Pomeranian", "Rhodesian ridgeback", "Rottweiler", "Saint Bernard", "Saluki", "Samoyed", "Scotch terrier", "Scottish deerhound", "Sealyham terrier", "Shetland sheepdog", "Shih-Tzu", "Siamese cat", "Siberian husky", "Staffordshire bullterrier", "Sussex spaniel", "Tibetan mastiff", "Tibetan terrier", "Walker hound", "Weimaraner", "Welsh springer spaniel", "West Highland white terrier", "Windsor tie", "Yorkshire terrier", "abacus", "abaya", "academic gown", "accordion", "acorn", "acorn squash", "acoustic guitar", "admiral", "affenpinscher", "agama", "agaric", "aircraft carrier", "airliner", "airship", "albatross", "alligator lizard", "alp", "altar", "ambulance", "amphibian", "analog clock", "anemone fish", "ant", "apiary", "apron", "armadillo", "artichoke", "ashcan", "assault rifle", "axolotl", "baboon", "backpack", "badger", "bagel", "bakery", "balance beam", "bald eagle", "balloon", "ballplayer", "ballpoint", "banana", "banded gecko", "banjo", "bannister", "barbell", "barber chair", "barbershop", "barn", "barn spider", "barometer", "barracouta", "barrel", "barrow", "baseball", "basenji", "basketball", "basset", "bassinet", "bassoon", "bath towel", "bathing cap", "bathtub", "beach wagon", "beacon", "beagle", "beaker", "beaver", "bee", "bee eater", "beer bottle", "beer glass", "bell cote", "bell pepper", "bib", "bicycle-built-for-two", "bighorn", "bikini", "binder", "binoculars", "birdhouse", "bison", "bittern", "black and gold garden spider", "black grouse", "black stork", "black swan", "black widow", "black-and-tan coonhound", "black-footed ferret", "bloodhound", "bluetick", "boa constrictor", "boathouse", "bobsled", "bolete", "bolo tie", "bonnet", "book jacket", "bookcase", "bookshop", "borzoi", "bottlecap", "bow", "bow tie", "box turtle", "boxer", "brain coral", "brambling", "brass", "brassiere", "breakwater", "breastplate", "briard", "broccoli", "broom", "brown bear", "bubble", "bucket", "buckeye", "buckle", "bulbul", "bull mastiff", "bullet train", "bulletproof vest", "bullfrog", "burrito", "bustard", "butcher shop", "butternut squash", "cab", "cabbage butterfly", "cairn", "caldron", "can opener", "candle", "cannon", "canoe", "capuchin", "car mirror", "car wheel", "carbonara", "cardigan", "cardoon", "carousel", "carpenter's kit", "carton", "cash machine", "cassette", "cassette player", "castle", "catamaran", "cauliflower", "cello", "cellular telephone", "centipede", "chain", "chain mail", "chain saw", "chainlink fence", "chambered nautilus", "cheeseburger", "cheetah", "cherimoya (custard apple)", "chest", "chickadee", "chiffonier", "chime", "chimpanzee", "china cabinet", "chiton", "chocolate sauce", "chow", "church", "cicada", "cinema", "cleaver", "cliff", "cliff dwelling", "cloak", "clog", "clumber", "cock", "cocker spaniel", "cockroach", "cocktail shaker", "coffee mug", "coffeepot", "coho", "coil", "collie", "colobus", "combination lock", "comic book", "common iguana", "common newt", "computer keyboard", "conch", "confectionery", "consomme", "construction crane", "container ship", "convertible", "coral fungus", "coral reef", "corkscrew", "corn", "cornet", "coucal", "cougar", "cowboy boot", "cowboy hat", "coyote", "cradle", "crane bird", "crash helmet", "crate", "crayfish", "crib", "cricket", "croquet ball", "crossword puzzle", "crutch", "cucumber", "cuirass", "cup", "curly-coated retriever", "daisy", "dalmatian", "dam", "damselfly", "desk", "desktop computer", "dhole", "dial telephone", "diamondback", "diaper", "digital clock", "digital watch", "dingo", "dining table", "dishrag", "dishwasher", "disk brake", "dock", "dogsled", "dome", "doormat", "dough", "dowitcher", "dragonfly", "drake", "drilling platform", "drum", "drumstick", "dugong", "dumbbell", "dung beetle", "ear", "earthstar", "echidna", "eel", "eft", "eggnog", "electric fan", "electric guitar", "electric locomotive", "electric ray", "entertainment center", "envelope", "espresso", "espresso maker", "face powder", "feather boa", "fiddler crab", "fig", "file", "fire engine", "fire screen", "fireboat", "flagpole", "flamingo", "flat-coated retriever", "flatworm", "flute", "fly", "folding chair", "football helmet", "forklift", "fountain", "fountain pen", "four-poster", "fox squirrel", "freight car", "frilled lizard", "frying pan", "fur coat", "gar", "garbage truck", "garden spider", "garter snake", "gas pump", "gasmask", "gazelle", "geyser", "giant panda", "giant schnauzer", "gibbon", "go-kart", "goblet", "golden retriever", "goldfinch", "goldfish", "golf ball", "golfcart", "gondola", "gong", "goose", "gorilla", "gown", "grand piano", "grasshopper", "great grey owl", "great white shark", "green lizard", "green mamba", "green snake", "greenhouse", "grey fox", "grey whale", "grille", "grocery store", "groenendael", "groom", "ground beetle", "guacamole", "guenon", "guillotine", "guinea pig", "gyromitra", "hair slide", "hair spray", "half track", "hammer", "hammerhead", "hamper", "hamster", "hand blower", "hand-held computer", "handkerchief", "hard disc", "hare", "harmonica", "harp", "hartebeest", "harvester", "harvestman", "hatchet", "hay", "head cabbage", "hen", "hen-of-the-woods", "hermit crab", "hip", "hippopotamus", "hog", "hognose snake", "holster", "home theater", "honeycomb", "hook", "hoopskirt", "horizontal bar", "hornbill", "horned viper", "horse cart", "hot pot", "hotdog", "hourglass", "house finch", "howler monkey", "hummingbird", "hyena", "iPod", "ibex", "ice bear", "ice cream", "ice lolly", "impala (antelope)", "indigo bunting", "indri", "iron", "isopod", "jacamar", "jack-o'-lantern", "jackfruit", "jaguar", "jay", "jean", "jeep", "jellyfish", "jersey", "jigsaw puzzle", "jinrikisha", "joystick", "junco", "keeshond", "kelpie", "killer whale", "kimono", "king crab", "king penguin", "king snake", "kit fox", "kite (bird of prey)", "knee pad", "knot", "koala", "komondor", "kuvasz", "lab coat", "lacewing", "ladle", "ladybug", "lakeside", "lampshade", "langur", "laptop", "lawn mower", "leaf beetle", "leafhopper", "leatherback turtle", "lemon", "lens cap", "leopard", "lesser panda", "letter opener", "library", "lifeboat", "lighter", "limousine", "limpkin", "liner", "lion", "lionfish", "lipstick", "little blue heron", "llama", "loggerhead", "long-horned beetle", "lorikeet", "lotion", "loudspeaker", "loupe", "lumbermill", "lycaenid", "lynx", "macaque", "macaw", "magnetic compass", "magpie", "mailbag", "mailbox", "malamute", "malinois", "manhole cover", "mantis", "maraca", "marimba", "marmoset", "marmot", "mashed potato", "mask", "matchstick", "maypole", "maze", "measuring cup", "meat loaf", "medicine chest", "meerkat", "megalith", "menu", "microphone", "microwave", "military hat (bearskin or shako)", "military uniform", "milk can", "miniature pinscher", "miniature poodle", "miniature schnauzer", "minibus", "miniskirt", "minivan", "mink", "missile", "mitten", "mixing bowl", "mobile home", "modem", "monarch", "monastery", "mongoose", "monitor", "moped", "mortar", "mortarboard", "mosque", "mosquito net", "motor scooter", "mountain bike", "mountain tent", "mouse", "mousetrap", "moving van", "mud turtle", "mushroom", "muzzle", "nail", "neck brace", "necklace", "nematode", "night snake", "nipple", "notebook", "obelisk", "oboe", "ocarina", "odometer", "oil filter", "one-piece bathing suit", "orange", "orangutan", "organ", "oscilloscope", "ostrich", "otter", "otterhound", "overskirt", "ox", "oxcart", "oxygen mask", "oystercatcher", "packet", "paddle", "paddlewheel", "padlock", "paintbrush", "pajama", "palace", "panpipe", "paper towel", "papillon", "parachute", "parallel bars", "park bench", "parking meter", "partridge", "passenger car", "patas", "patio", "pay-phone", "peacock", "pedestal", "pelican", "pencil box", "pencil sharpener", "perfume", "photocopier", "pick", "pickelhaube", "picket fence", "pickup", "pier", "piggy bank", "pill bottle", "pillow", "pineapple", "ping-pong ball", "pinwheel", "pirate", "pitcher", "pizza", "plane", "planetarium", "plastic bag", "plate", "plate rack", "platypus", "plow", "plunger", "pole", "polecat", "police van", "pomegranate", "poncho", "pool table", "pop bottle", "porcupine", "pot", "potpie", "potter's wheel", "power drill", "prairie chicken", "prayer rug", "pretzel", "printer", "prison", "proboscis monkey", "projectile", "projector", "promontory", "ptarmigan", "puck", "puffer", "pug", "punching bag", "purse", "quail", "quill", "quilt", "racer", "racket", "radiator", "radio", "radio telescope", "rain barrel", "ram (adult male sheep)", "rapeseed", "recreational vehicle", "red fox", "red wine", "red wolf", "red-backed sandpiper", "red-breasted merganser", "redbone", "redshank", "reel", "reflex camera", "refrigerator", "remote control", "restaurant", "revolver", "rhinoceros beetle", "rifle", "ringlet", "ringneck snake", "robin", "rock beauty", "rock crab", "rock python", "rocking chair", "rotisserie", "rubber eraser", "ruddy turnstone", "ruffed grouse", "rugby ball", "rule", "running shoe", "safe", "safety pin", "saltshaker", "sandal", "sandbar", "sarong", "sax", "scabbard", "scale", "schipperke", "school bus", "schooner", "scoreboard", "scorpion", "screen", "screw", "screwdriver", "scuba diver", "sea anemone", "sea cucumber", "sea lion", "sea slug", "sea snake", "sea urchin", "seashore", "seat belt", "sewing machine", "shield", "shoe shop", "shoji", "shopping basket", "shopping cart", "shovel", "shower cap", "shower curtain", "siamang", "sidewinder", "silky terrier", "ski", "ski mask", "skunk", "sleeping bag", "slide rule", "sliding door", "slot", "sloth bear", "slug", "snail", "snorkel", "snow leopard", "snowmobile", "snowplow", "soap dispenser", "soccer ball", "sock", "soft-coated wheaten terrier", "solar dish", "sombrero", "sorrel", "soup bowl", "space bar", "space heater", "space shuttle", "spaghetti squash", "spatula", "speedboat", "spider monkey", "spider web", "spindle", "spiny lobster", "spoonbill", "sports car", "spotlight", "spotted salamander", "squirrel monkey", "stage", "standard poodle", "standard schnauzer", "starfish", "steam locomotive", "steel arch bridge", "steel drum", "stethoscope", "stingray", "stinkhorn", "stole", "stone wall", "stopwatch", "stove", "strainer", "strawberry", "street sign", "streetcar", "stretcher", "studio couch", "stupa", "sturgeon", "submarine", "suit", "sulphur butterfly", "sulphur-crested cockatoo", "sundial", "sunglass", "sunglasses", "sunscreen", "suspension bridge", "swab", "sweatshirt", "swimming trunks", "swing", "switch", "syringe", "tabby", "table lamp", "tailed frog", "tank", "tape player", "tarantula", "teapot", "teddy", "television", "tench", "tennis ball", "terrapin", "thatch", "theater curtain", "thimble", "three-toed sloth", "thresher", "throne", "thunder snake", "tick", "tiger", "tiger beetle", "tiger cat", "tiger shark", "tights", "tile roof", "timber wolf", "titi", "toaster", "tobacco shop", "toilet seat", "toilet tissue", "torch", "totem pole", "toucan", "tow truck", "toy poodle", "toy terrier", "toyshop", "tractor", "traffic light", "trailer truck", "tray", "tree frog", "trench coat", "triceratops", "tricycle", "trifle", "trilobite", "trimaran", "tripod", "triumphal arch", "trolleybus", "trombone", "tub", "turnstile", "tusker", "typewriter keyboard", "umbrella", "unicycle", "upright", "vacuum", "valley", "vase", "vault", "velvet", "vending machine", "vestment", "viaduct", "vine snake", "violin", "vizsla", "volcano", "volleyball", "vulture", "waffle iron", "walking stick", "wall clock", "wallaby", "wallet", "wardrobe", "warplane", "warthog", "washbasin", "washer", "water bottle", "water buffalo", "water jug", "water ouzel", "water snake", "water tower", "weasel", "web site", "weevil", "whippet", "whiptail", "whiskey jug", "whistle", "white stork", "white wolf", "wig", "wild boar", "window screen", "window shade", "wine bottle", "wing", "wire-haired fox terrier", "wok", "wolf spider", "wombat", "wood rabbit", "wooden spoon", "wool", "worm fence", "wreck", "yawl", "yellow lady's slipper", "yurt", "zebra", "zucchini"]
        # import pdb;pdb.set_trace()
        imagenet_templates = imagenet_templates["ImageNet_Features"]


    if args.type == "brain":
        imagenet_classes = ["Glioblastoma Multiforme", "Primary Central Nervous System Lymphoma"]
        imagenet_2_templates =[
        'Tumor location, contrast enhancement, necrosis, peritumoral edema, and diffusion characteristics {}.',
        'Contrast-enhancement, homogeneity, periventricular location, and absence of vasogenic edema {}."',          #New des
    ]
        imagenet_templates = imagenet_templates["Brain_Tumor_Features"]
    if args.type == "eyes":
        imagenet_classes = ["mild nonproliferative retinopathy", "moderate nonproliferative retinopathy", "no apparent retinopathy",  "proliferative retinopathy", "severe nonproliferative retinopathy"]
        imagenet_2_templates =[
        'The absence of microaneurysms, intraretinal hemorrhages, and hard exudates, along with clear retinal vasculature, indicates {}.',
        'The presence of microaneurysms, mild retinal hemorrhages, mild cotton wool spots, and mild venous beading indicates {}.',
        'Presence of retinal hemorrhages, Moderate cotton wool spots, Intraretinal microvascular abnormalities, Absence of neovascularization indicates {}',
        'The presence of more extensive areas of retinal hemorrhage, venous beading and loops, severe cotton wool spots, and neovascularization suggests {}.',
        'The presence of neovascularization, fibrous proliferation, vitreous hemorrhage, and tractional retinal detachment indicates {}.',
    ]
        imagenet_templates = imagenet_templates["Eyes_Features"]
    if args.type == "Lung":
        imagenet_classes = ["normal","pneumonia"]

        imagenet_2_templates =[
        'inflammation, increased opacity {}.',
        'a photo of a {}.',]
        imagenet_templates = imagenet_templates["Lung_Features"]

    if args.type == "Lungs_c":
        imagenet_classes = [ "normal", "tuberculosis"]
        imagenet_2_templates =[
        'a hazy, patchy, or streaky shadows {} Lung.',
        'a photo of a {}.',
    ]
        imagenet_templates = imagenet_templates["Lung_Features"]

    if args.type == "Lungs_m":
        imagenet_classes = [ "normal", "tuberculosis"]
        imagenet_2_templates =[
        'Presence of nodules or masses, cavitary lesions, infiltrates, and lymphadenopathy {}.',
        'a photo of a {}.',
    ]
        imagenet_templates = imagenet_templates["Lung_Features"]

    imagenet_single_template = [
        'a photo of a {}.',
    ]
    imagenet_7_templates = [
        'itap of a {}.',
        'a origami {}.',
        'a bad photo of the {}.',
        'a photo of the large {}.',
        'a {} in a video game.',
        'art of the {}.',
        'a photo of the small {}.',
    ]

    # args = parser.parse_args()
    print(args)

    print('load pre-trained model')


    model, preprocess = clip.load(args.arch)
    model = model.cuda()
    model.eval()
    ##########
    print('load data')
    valdir = os.path.join(args.data_path, 'val')
    val_set = datasets.ImageFolder(valdir, transform=preprocess)
    loader = torch.utils.data.DataLoader(val_set, batch_size=args.batch_size, num_workers=args.workers)
    class_to_idx = val_set.class_to_idx
    print("Class to index mapping:", class_to_idx)
    with torch.no_grad():
        image_feat = []
        image_label = []
        for i, (images, target) in enumerate(loader):
            images = images.cuda()
            target = target.cuda()
            image_features = model.encode_image(images)
            # import pdb;pdb.set_trace()
            image_feat.append(F.normalize(image_features, dim=1))
            image_label.append(target)
            
    
    image_feat = torch.cat(image_feat, dim=0)
    image_label = torch.cat(image_label, dim=0)
    n = len(image_label)
    # import pdb;pdb.set_trace()
    image_feat = image_feat.float() # can keep fp16 for efficiency on GPU

    logging.info('obtain text proxy')


    k = args.k
    text_classifier, k_zeroshot_weights = zeroshot_classifier(clip, model, imagenet_classes, imagenet_templates, image_feat , k)
    batch_size = 64  # Or adjust according to your GPU memory
    # import pdb;pdb.set_trace()
    # all_text_classifier, all_k_zeroshot_weights = process_in_batches(batch_size, clip, model, imagenet_classes, imagenet_templates, image_feat, k)
    # text_classifier = torch.cat([batch for batch in text_classifier], dim=0)
    # k_zeroshot_weights = torch.cat([batch for batch in k_zeroshot_weights], dim=0)
    # import pdb;pdb.set_trace()
    # text_classifier = text_classifier.float()
    # k_zeroshot_weights = k_zeroshot_weights.float()

    # logits_list = [] 
    # for i in range(k_zeroshot_weights.size(0)):
    # # Extract current weight component and ensure it is float type
    #     current_weights = k_zeroshot_weights[i].float()
    # # Perform matrix multiplication to get logits
    # # Note: Since dimension of current_weights is [768, 5], we need to transpose image_feat to match matrix multiplication requirements
    # # However, dimension of image_feat is [n, 768], which already meets requirements, no need to transpose
    #     logits_t = image_feat @ current_weights
    # # Add calculated logits_t to the list
    #     logits_list.append(logits_t)
    # logits_t = image_feat @ text_classifier

    # import torch

# Assuming k_zeroshot_weights and image_feat are already defined

    # Initialize an empty list to store logits for each iteration
    logits_list = []

    # Iterate through each set of weights
    for i in range(k_zeroshot_weights.size(0)):
        # Extract current weight component and ensure it is float type
        current_weights = k_zeroshot_weights[i].float()
        # Perform matrix multiplication to get logits
        logits_t = image_feat @ current_weights
        # Add the calculated logits_t to the list
        logits_list.append(logits_t)

    # Find the logits_t with maximum similarity from the list
    # import pdb;pdb.set_trace()
    logits_t = torch.max(torch.stack(logits_list), dim=0)[0]
    # max_logits_t now contains the logits with maximum similarity


    ########
    # import pdb;pdb.set_trace()
    acc1, acc5 = accuracy(logits_t, image_label, topk=(1, 2))
    top1 = (acc1 / n) * 100
    logging.info(f"accuracy with text proxy: {top1:.2f}")

    logging.info('obtain vision proxy without Sinkhorn distance')
    plabel = F.softmax(logits_t / args.tau_t, dim=1)
    image_classifier = image_opt(image_feat.float(), text_classifier.float(), plabel, args.lr, args.iters_proxy, args.tau_i, args.alpha)
    logits_i = image_feat @ image_classifier
    acc1, acc5 = accuracy(logits_i, image_label, topk=(1, 2))
    top1 = (acc1 / n) * 100
    logging.info(f"accuracy with image proxy: {top1:.2f}")
    ##############################

    ###################
    logging.info('obtain refined labels by Sinkhorn distance')

    # plabel_list = []  # To store plabel for each logits_t

    # # Iterate through each logits_t in logits_list
    # for logits_t1 in logits_list:
    #     # Execute greenkhorn function for each logits_t
    #     plabel = greenkhorn(logits_t1, args.tau_t, args.gamma, args.iters_sinkhorn)
    #     # Add the obtained plabel to the list
    #     plabel_list.append(plabel)
    # # import pdb;pdb.set_trace()
    # # Stack all plabels in plabel_list for further processing
    # # Assuming each plabel has dimension [n, c], where n is number of images, c is number of classes
    # # Stacked dimension will be [k, n, c], where k is number of elements in logits_list
    # plabels_stacked = torch.stack(plabel_list)

    # # Compute mean of all plabels to get final_plabel
    # # Use mean function along the first dimension (k dimension)
    # # This changes dimension from [k, n, c] to [n, c], getting final classification probability
    # final_plabel = plabels_stacked.mean(dim=0)
    # plabel = final_plabel
    plabel = greenkhorn(logits_t, args.tau_t, args.gamma, args.iters_sinkhorn)


    logging.info('obtain vision proxy with Sinkhorn distance')
    image_classifier = image_opt(image_feat.float(), text_classifier.float(), plabel, args.lr, args.iters_proxy, args.tau_i, args.alpha)
    logits_i = image_feat.float() @ image_classifier.float()
    # import pdb;pdb.set_trace()
    logits_i_2 = logits_i
    acc1, acc5 = accuracy(logits_i_2, image_label, topk=(1, 2))
    top1 = (acc1 / n) * 100
    logging.info(f"accuracy with image proxy + sinkhorn: {top1:.2f}")

import torch
import torch.nn.functional as F

def zeroshot_classifier(clip, model, classnames, templates, image_feat, k):
    with torch.no_grad():
        zeroshot_weights = []
        k_zeroshot_weights = []
        image_feat = F.normalize(image_feat, dim=-1)  # Ensure image features are normalized

        for classname in classnames:
            # texts = [feature["feature"] for feature in templates[classname]]
            # # import pdb;pdb.set_trace()
            # texts = [f"{classname} {text}" for text in texts]
            texts = [f"{classname} {template['feature']}" for template in templates[classname]]
            # texts = [f"{classname}"]
            # import pdb;pdb.set_trace()
            # import pdb;pdb.set_trace()
            texts = clip.tokenize(texts).cuda()  # Assuming tokenize fits your model
            class_embeddings = model.encode_text(texts)
            class_embeddings = F.normalize(class_embeddings, dim=-1)

            # Compute cosine similarity
            # cos_sim = torch.matmul(image_feat, class_embeddings.T)
            cos_sim = torch.matmul(image_feat, class_embeddings.to(torch.float32).T)
            # Compute the average similarity between all images and each text feature
            mean_cos_sim = cos_sim.mean(dim=0)

            # Select the top k most similar text features based on average similarity
            # import pdb;pdb.set_trace()
            # k = min(k, mean_cos_sim.size(0))
            top_k_values, top_k_indices = torch.topk(mean_cos_sim, k)
            
            # Get the embeddings of the top k most similar text features using the selected indices
            top_k_embeddings = class_embeddings[top_k_indices]
            
            # Average these k embeddings to get an embedding representing the category
            class_embedding = top_k_embeddings.mean(dim=0)
            class_embedding = F.normalize(class_embedding, dim=0)
            k_zeroshot_weights.append(top_k_embeddings)
            zeroshot_weights.append(class_embedding)
            # import pdb;pdb.set_trace()
        # Stack weights of all categories into a tensor
        # import pdb;pdb.set_trace()
        k_zeroshot_weights = torch.stack(k_zeroshot_weights, dim=2).cuda()
        zeroshot_weights = torch.stack(zeroshot_weights, dim=1).cuda()
        
    return zeroshot_weights, k_zeroshot_weights

def zeroshot_classifier_batch(clip, model, classnames, templates, image_feat_batch, k):
    with torch.no_grad():
        zeroshot_weights = []
        k_zeroshot_weights = []
        image_feat_batch = F.normalize(image_feat_batch, dim=-1)  # Ensure image features are normalized

        for classname in classnames:
            # texts = [feature["feature"] for feature in templates[classname]]
            # # import pdb;pdb.set_trace()
            # texts = [f"{classname} {text}" for text in texts]
            texts = [f"{classname} {template['feature']}" for template in templates[classname]]
            # import pdb;pdb.set_trace()
            texts = clip.tokenize(texts).cuda()  # Assuming tokenize fits your model
            class_embeddings = model.encode_text(texts)
            class_embeddings = F.normalize(class_embeddings, dim=-1)

            # Compute cosine similarity
            # cos_sim = torch.matmul(image_feat, class_embeddings.T)
            cos_sim = torch.matmul(image_feat_batch, class_embeddings.to(torch.float32).T)
            # Compute the average similarity between all images and each text feature
            mean_cos_sim = cos_sim.mean(dim=0)

            # Select the top k most similar text features based on average similarity
            # import pdb;pdb.set_trace()
            # k = min(k, mean_cos_sim.size(0))
            top_k_values, top_k_indices = torch.topk(mean_cos_sim, k)

            # Get the embeddings of the top k most similar text features using the selected indices
            top_k_embeddings = class_embeddings[top_k_indices]
            
            # Average these k embeddings to get an embedding representing the category
            class_embedding = top_k_embeddings.mean(dim=0)
            class_embedding = F.normalize(class_embedding, dim=0)
            k_zeroshot_weights.append(top_k_embeddings)
            zeroshot_weights.append(class_embedding)
            # import pdb;pdb.set_trace()
        # Stack weights of all categories into a tensor
        # import pdb;pdb.set_trace()
        k_zeroshot_weights = torch.stack(k_zeroshot_weights, dim=2).cuda()
        zeroshot_weights = torch.stack(zeroshot_weights, dim=1).cuda()
        
    return zeroshot_weights, k_zeroshot_weights

def process_in_batches(batch_size, clip, model, classnames, templates, image_feat, k):
    # Determine the number of batches
    num_batches = (len(image_feat) + batch_size - 1) // batch_size
    
    all_zeroshot_weights = []
    all_k_zeroshot_weights = []
    
    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size
        end_idx = min((batch_idx + 1) * batch_size, len(image_feat))
        image_feat_batch = image_feat[start_idx:end_idx]

        # Call the batched version of zeroshot_classifier
        zeroshot_weights, k_zeroshot_weights = zeroshot_classifier_batch(clip, model, classnames, templates, image_feat_batch, k)

        all_zeroshot_weights.append(zeroshot_weights)
        all_k_zeroshot_weights.append(k_zeroshot_weights)

    # Merge results from all batches as needed
    # Note that the specific merging method depends on your specific needs and the implementation of zeroshot_classifier_batch
    # For example, if the result is a list of tensors, you can use torch.cat to merge

    return all_zeroshot_weights, all_k_zeroshot_weights

# Assuming your classnames, templates, image_feat, and k are already defined
# You need to modify or provide these parameters according to your model and data
# zeroshot_weights = zeroshot_classifier(model, classnames, templates, image_feat, k)



def image_opt(feat, init_classifier, plabel, lr=10, iter=2000, tau_i=0.04, alpha=0.6):
    ins, dim = feat.shape
    val, idx = torch.max(plabel, dim=1)
    mask = val > alpha
    plabel[mask, :] = 0
    plabel[mask, idx[mask]] = 1
    base = feat.T @ plabel
    classifier = init_classifier.clone()
    pre_norm = float('inf')
    for i in range(0, iter):
        prob = F.softmax(feat @ classifier / tau_i, dim=1)
        grad = feat.T @ prob - base
        temp = torch.norm(grad)
        if temp > pre_norm:
            lr /= 2.
        pre_norm = temp
        classifier -= (lr / (ins * tau_i)) * grad
        classifier = F.normalize(classifier, dim=0)
    return classifier
###############


def barycentric_distance_optimization(image_feat, text_classifier, lr=10, iters=1000):
    # Adjust the size of text_classifier to match image_feat
    text_classifier_mean = text_classifier.mean(dim=1)  # Assuming the dimension of text_classifier is [num_classes, feature_dim]
    text_classifier_mean = text_classifier_mean.unsqueeze(1).expand(-1, image_feat.size(1))

    image_classifier = text_classifier.clone()
    for _ in range(iters):
        centroid_image = image_feat.mean(dim=0)
        centroid_text = text_classifier_mean.mean(dim=0)
        distance = torch.norm(centroid_image - centroid_text)

        # Update image classifier
        image_classifier -= lr * distance

    return image_classifier

def mahalanobis_distance(x, y, cov):
    """Compute Mahalanobis distance"""
    x_minus_y = x - y
    # Use matmul or @ operator for matrix multiplication
    distance = torch.sqrt((x_minus_y @ torch.inverse(cov)) @ x_minus_y.T)
    return distance

def mahalanobis_distance_optimization(image_feat, text_classifier, lr, iters):
    # Move all tensors to CPU
    image_feat_cpu = image_feat.cpu()
    text_classifier_cpu = text_classifier.cpu()

    # Compute covariance matrix of image features
    cov_matrix = torch.Tensor(np.cov(image_feat_cpu.numpy(), rowvar=False))

    # Initialize image classifier
    image_classifier = text_classifier_cpu.clone()

    for _ in range(iters):
        # Compute Mahalanobis distance between text features of each category and image features
        for i in range(text_classifier_cpu.shape[1]):
            distance = mahalanobis_distance(image_feat_cpu.mean(dim=0), text_classifier_cpu[:, i], cov_matrix)
            image_classifier[:, i] -= lr * distance

    # If the original text_classifier is on GPU, move the optimized image_classifier back to GPU
    if text_classifier.is_cuda:
        image_classifier = image_classifier.cuda()

    return image_classifier

from scipy.optimize import linear_sum_assignment
import numpy as np

def gromov_wasserstein_distance(C1, C2, p, q, epsilon=1e-3):
    """
    Compute Gromov-Wasserstein distance.
    :param C1: Cost matrix in the first metric space.
    :param C2: Cost matrix in the second metric space.
    :param p: Distribution of the first metric space.
    :param q: Distribution of the second metric space.
    :param epsilon: Calculation precision.
    :return: Gromov-Wasserstein distance.
    """
    # Ensure cost matrix is square
    n = C1.shape[0]
    m = C2.shape[0]

    # Initialize transition matrix
    T = np.outer(p, q)

    # Iterate until convergence
    while True:
        T_old = T.copy()

        # Compute distance matrix based on current transition matrix
        r = np.sum(T, axis=1)
        c = np.sum(T, axis=0)
        M = C1 / (r[:, None] + epsilon) + C2 / (c[None, :] + epsilon)

        # Solve linear assignment problem
        row_ind, col_ind = linear_sum_assignment(M)
        T = np.zeros_like(T)
        T[row_ind, col_ind] = p[row_ind] * q[col_ind]

        # Check convergence
        if np.linalg.norm(T - T_old) < epsilon:
            break

    return np.sum(T * M)
def image_opt_gw(image_feat, text_classifier, gw_distance, lr, iters):
    # Initialize image classifier
    image_classifier = text_classifier.clone()

    # Optimization process
    for _ in range(iters):
        # This is a simplified example, actual implementation may require more complex optimization strategies
        # Adjust image_classifier based on Gromov-Wasserstein distance
        # For example, gw_distance can be used to adjust learning rate or directly affect gradients
        adjusted_lr = lr * gw_distance
        image_classifier -= adjusted_lr

    return image_classifier

# def sinkhorn(M, tau_t=0.01, gamma=0, iter=20):
#     row, col = M.shape
#     P = F.softmax(M / tau_t, dim=1)
#     P /= row
#     if gamma > 0:
#         q = torch.sum(P, dim=0, keepdim=True)
#         q = q**gamma
#         q /= torch.sum(q)
#     for it in range(0, iter):
#         # total weight per column must be 1/col or q_j
#         P /= torch.sum(P, dim=0, keepdim=True)
#         if gamma > 0:
#             P *= q
#         else:
#             P /= col
#         # total weight per row must be 1/row
#         P /= torch.sum(P, dim=1, keepdim=True)
#         P /= row
#     P *= row  # keep each row sum to 1 as the pseudo label
#     return P

def sinkhorn(M, tau_t=0.01, gamma=0, iter=20):
    
    row, col = M.shape
    log_P = M / tau_t
    log_P -= torch.logsumexp(log_P, dim=1, keepdim=True)  # More stable softmax

    if gamma > 0:
        q = torch.exp(torch.logsumexp(log_P, dim=0, keepdim=True))
        q = q**gamma
        q /= q.sum()

    for _ in range(iter):
        # Update columns
        log_P -= torch.logsumexp(log_P, dim=0, keepdim=True)
        if gamma > 0:
            log_P += torch.log(q)
        else:
            log_P -= torch.log(torch.tensor(col, dtype=log_P.dtype, device=log_P.device))
        
        # Update rows
        log_P -= torch.logsumexp(log_P, dim=1, keepdim=True)
        log_P -= torch.log(torch.tensor(row, dtype=log_P.dtype, device=log_P.device))
        # import pdb;pdb.set_trace()
    return torch.exp(log_P)


import torch

def greenkhorn(M, tau_t=0.01, gamma=0, iter=20):
    row, col = M.shape
    log_P = M / tau_t
    # Apply more stable softmax to each row to initialize log_P
    log_P -= torch.logsumexp(log_P, dim=1, keepdim=True)

    if gamma > 0:
        q = torch.exp(torch.logsumexp(log_P, dim=0, keepdim=True))
        q = q**gamma
        q /= q.sum()
    else:
        q = torch.ones(col, dtype=log_P.dtype, device=log_P.device) / col

    r = torch.ones(row, dtype=log_P.dtype, device=log_P.device) / row

    for _ in range(iter):
        # Compute violation of rows and columns. Greenkhorn algorithm is an improvement on Sinkhorn algorithm. It uses a greedy strategy, updating only the row or column furthest from its target marginal distribution in each iteration. This strategy reduces the number of iterations required for convergence, thereby improving computational efficiency.
        col_violation = torch.abs(torch.sum(torch.exp(log_P), dim=0) - q)
        row_violation = torch.abs(torch.sum(torch.exp(log_P), dim=1) - r)

        # Select the row or column with the largest violation for update
        if torch.max(col_violation) > torch.max(row_violation):
            # Update columns
            j = torch.argmax(col_violation)
            log_P[:, j] -= torch.logsumexp(log_P[:, j], dim=0, keepdim=True)
            log_P[:, j] += torch.log(q[j])
        else:
            # Update rows
            i = torch.argmax(row_violation)
            log_P[i, :] -= torch.logsumexp(log_P[i, :], dim=0, keepdim=True)
            log_P[i, :] += torch.log(r[i])

    return torch.exp(log_P)



def accuracy(output, target, topk=(1,)):
    pred = output.topk(max(topk), 1, True, True)[1].t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    return [float(correct[:k].reshape(-1).float().sum(0, keepdim=True).cpu().numpy()) for k in topk]


if __name__ == '__main__':
    main()

