# Outils communs aux scripts d'experiences (semaines 9 a 11)
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

RACINE_DEPOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE_DEPOT / "src"))

from decalages import AUTRES, SEVERITES, appliquer_decalage   # noqa: E402
from features import device, extraire, tf                     # noqa: E402

CATEGORIES = ["bottle", "carpet", "hazelnut"]
GRAINES = [0, 1, 2]
NIVEAUX_TEST = [1, 3, 5]          # 2 et 4 restent reserves a la validation
NIVEAUX_TOUS = [1, 2, 3, 4, 5]

# conditions de la grille principale : reference, 5 eclairages x 5 niveaux, flou et perspective
CONDITIONS = ([("reference", 0)]
              + [(t, n) for t in SEVERITES for n in NIVEAUX_TOUS]
              + [(t, n) for t in AUTRES for n in NIVEAUX_TEST])

# conditions ou l'on calcule les cartes (AU-PRO, AUROC pixel) : decide dans protocole-v1
CONDITIONS_PIXEL = [("reference", 0)] + [(t, 3) for t in SEVERITES]


def nom_condition(t, n):
    return f"{t}|{n}"


def charger_images(chemins, type_decalage="reference", niveau=0):
    # identique a patchcore.charger : meme decalage (meme ombre) pour la meme image
    imgs = []
    for c in chemins:
        img = Image.open(c).convert("RGB")
        img = appliquer_decalage(img, type_decalage, niveau, zlib.crc32(c.encode()))
        imgs.append(tf(img))
    return torch.stack(imgs)


@torch.no_grad()
def passe(chemins, type_decalage="reference", niveau=0, lot=16, stats_layer3=False):
    # une seule passe dans le reseau :
    #  - patchs [N, 784, 1536] (identiques a features.features_patchs)
    #  - si demande, moyenne et moyenne des carres de chaque canal de layer3 (alerte de derive)
    patchs, moy, moy2 = [], [], []
    for i in range(0, len(chemins), lot):
        f2, f3 = extraire(charger_images(chemins[i:i + lot], type_decalage, niveau))
        if stats_layer3:
            moy.append(f3.mean(dim=(2, 3)).cpu())
            moy2.append((f3 ** 2).mean(dim=(2, 3)).cpu())
        f2 = F.avg_pool2d(f2, 3, stride=1, padding=1)
        f3 = F.avg_pool2d(f3, 3, stride=1, padding=1)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        f = torch.cat([f2, f3], dim=1)
        patchs.append(f.permute(0, 2, 3, 1).reshape(f.shape[0], -1, f.shape[1]))
    p = torch.cat(patchs)
    if stats_layer3:
        return p, torch.cat(moy).numpy(), torch.cat(moy2).numpy()
    return p


@torch.no_grad()
def distances(p, banque, morceau=4096):
    # distance de chaque patch a son plus proche voisin dans la banque : [N, P]
    N, P, C = p.shape
    q = p.reshape(-1, C)
    d = torch.cat([torch.cdist(q[i:i + morceau], banque).min(dim=1).values
                   for i in range(0, len(q), morceau)])
    return d.reshape(N, P).cpu().numpy()


def lister_test_detail(racine, cat):
    # chemins du test, etiquettes et type de defaut
    chemins, labels, types = [], [], []
    for dossier in sorted(Path(f"{racine}/{cat}/test").iterdir()):
        for p in sorted(dossier.glob("*.png")):
            chemins.append(str(p))
            labels.append(0 if dossier.name == "good" else 1)
            types.append(dossier.name)
    return chemins, np.array(labels), types


def relatif(chemin, racine):
    return os.path.relpath(chemin, racine).replace("\\", "/")


def lire_manifeste(dossier_resultats, cat, graine, racine):
    # roles des images figes dans protocole-v1 : banque, calib_b2, calib_b3, test
    import pandas as pd
    m = pd.read_csv(Path(dossier_resultats) / "manifestes" / f"{cat}_graine{graine}.csv")
    roles = {}
    for role, g in m.groupby("role"):
        roles[role] = [str(Path(racine) / r) for r in g["image"]]
    test = m[m.role == "test"]
    return roles, test["label"].to_numpy(), test["type_defaut"].tolist()


def sauver_csv(df, chemin):
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_name(chemin.name + ".tmp")
    df.to_csv(tmp, index=False, compression="gzip" if chemin.suffix == ".gz" else None)
    os.replace(tmp, chemin)
