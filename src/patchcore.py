# Etapes 6, 7 et 8 : notre version de PatchCore
import glob
import random
import zlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from decalages import appliquer_decalage
from features import features_patchs, tf


# Etape 6 : banque memoire et coreset

def charger(chemins, type_decalage="reference", niveau=0):
    # ouvre les images, applique le decalage et les met dans un seul tenseur
    imgs = []
    for c in chemins:
        img = Image.open(c).convert("RGB")
        graine = zlib.crc32(c.encode())  # meme ombre pour la meme image
        img = appliquer_decalage(img, type_decalage, niveau, graine)
        imgs.append(tf(img))
    return torch.stack(imgs)


def coreset_glouton(patchs, ratio=0.1, graine=0):
    # garde ratio % des patchs en choisissant a chaque fois le plus eloigne
    n = patchs.shape[0]
    m = max(1, int(n * ratio))
    g = torch.Generator().manual_seed(graine)

    # projection aleatoire en 128 dimensions pour aller plus vite
    proj = torch.randn(patchs.shape[1], 128, generator=g).to(patchs.device)
    z = patchs @ proj

    premier = int(torch.randint(n, (1,), generator=g))
    choisis = [premier]
    dist_min = torch.cdist(z, z[premier:premier + 1]).squeeze(1)
    for _ in range(m - 1):
        nouveau = int(torch.argmax(dist_min))
        choisis.append(nouveau)
        d = torch.cdist(z, z[nouveau:nouveau + 1]).squeeze(1)
        dist_min = torch.minimum(dist_min, d)
    return patchs[choisis]


def decouper(racine, cat, ratio_calib=0.2, graine=0):
    # train/good -> calibration (20 %) et banque (80 %), sans image commune
    normales = sorted(glob.glob(f"{racine}/{cat}/train/good/*.png"))
    random.Random(graine).shuffle(normales)
    n = int(ratio_calib * len(normales))
    calib = normales[:n]
    pour_banque = normales[n:]
    assert len(set(calib) & set(pour_banque)) == 0
    return calib, pour_banque


def construire_banque(chemins, ratio=0.1, graine=0, lot=16):
    tous = []
    for i in range(0, len(chemins), lot):
        f = features_patchs(charger(chemins[i:i + lot]))
        tous.append(f.permute(0, 2, 3, 1).reshape(-1, f.shape[1]))  # une ligne par patch
    tous = torch.cat(tous)
    banque = coreset_glouton(tous, ratio, graine)
    return banque, tous.shape[0]


# Etape 7 : scores

@torch.no_grad()
def scorer(x, banque):
    # score de chaque patch = distance a son plus proche voisin dans la banque
    f = features_patchs(x)
    B, C, H, W = f.shape
    p = f.permute(0, 2, 3, 1).reshape(-1, C)
    distances = []
    for i in range(0, len(p), 4096):  # par morceaux pour la memoire
        distances.append(torch.cdist(p[i:i + 4096], banque).min(dim=1).values)
    cartes = torch.cat(distances).reshape(B, H, W)
    scores = cartes.flatten(1).max(dim=1).values  # score image = pire patch
    return scores.cpu().numpy(), cartes.cpu().numpy()


def scores_de(chemins, banque, type_decalage="reference", niveau=0, lot=16):
    scores = []
    for i in range(0, len(chemins), lot):
        x = charger(chemins[i:i + lot], type_decalage, niveau)
        scores.append(scorer(x, banque)[0])
    return np.concatenate(scores)


def lister_test(racine, cat):
    # chemins du dossier test et etiquettes (0 = normale, 1 = defaut)
    chemins, labels = [], []
    for dossier in sorted(Path(f"{racine}/{cat}/test").iterdir()):
        for p in sorted(dossier.glob("*.png")):
            chemins.append(str(p))
            labels.append(0 if dossier.name == "good" else 1)
    return chemins, np.array(labels)


# Etape 8 : tout preparer pour une categorie

def preparer(racine, cat, ratio_calib=0.2, ratio_coreset=0.1, graine=0):
    calib, pour_banque = decouper(racine, cat, ratio_calib, graine)
    banque, _ = construire_banque(pour_banque, ratio_coreset, graine)
    chemins_test, labels = lister_test(racine, cat)
    return banque, calib, chemins_test, labels