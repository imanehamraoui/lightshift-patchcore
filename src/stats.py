# Etape 10 : moyenne et ecart-type de chaque canal, et derive (QR1)
import numpy as np
import torch

from features import extraire
from patchcore import charger


@torch.no_grad()
def stats_canaux(chemins, type_decalage="reference", niveau=0, lot=16):
    valeurs = {"layer2": [], "layer3": []}
    for i in range(0, len(chemins), lot):
        f2, f3 = extraire(charger(chemins[i:i + lot], type_decalage, niveau))
        # on met chaque canal sur une ligne : [canaux, toutes les positions]
        valeurs["layer2"].append(f2.transpose(0, 1).reshape(f2.shape[1], -1))
        valeurs["layer3"].append(f3.transpose(0, 1).reshape(f3.shape[1], -1))

    stats = {}
    for couche, liste in valeurs.items():
        v = torch.cat(liste, dim=1)
        stats[couche] = (v.mean(dim=1).cpu().numpy(), v.std(dim=1).cpu().numpy())
    return stats


def derive(src, cible):
    # 0 = rien n'a change ; plus la valeur est grande, plus les stats ont bouge
    resultat = {}
    for couche in src:
        mu_s, sd_s = src[couche]
        mu_c, sd_c = cible[couche]
        ecart_moyenne = np.mean(np.abs(mu_c - mu_s) / (sd_s + 1e-8))
        ecart_std = np.mean(np.abs(sd_c - sd_s) / (sd_s + 1e-8))
        resultat[couche] = float(ecart_moyenne + ecart_std)
    return resultat