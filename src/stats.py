# Etape 10 : moyenne et ecart-type de chaque canal, et derive (QR1)
import numpy as np
import torch

from features import extraire
from patchcore import charger


@torch.no_grad()
def stats_canaux(chemins, type_decalage="reference", niveau=0, lot=16):
    # moyenne et ecart-type de chaque canal de layer2 et layer3,
    # calcules sur toutes les positions de toutes les images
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


def derive(src, cible, seuil_relatif=0.01):
    # 0 = rien n'a change ; plus la valeur est grande, plus les stats ont bouge.
    # Chaque ecart est exprime en "nombre d'ecarts-types d'origine" (sans unite).
    # Les canaux eteints (ecart-type d'origine ~ 0, a cause de la ReLU) sont ignores :
    # diviser par presque 0 ferait exploser la mesure.
    # La mediane evite qu'un canal isole domine le resultat.
    resultat = {}
    for couche in src:
        mu_s, sd_s = src[couche]
        mu_c, sd_c = cible[couche]

        vivants = sd_s > seuil_relatif * np.median(sd_s)
        echelle = sd_s[vivants]

        ecart_moyenne = np.median(np.abs(mu_c - mu_s)[vivants] / echelle)
        ecart_std = np.median(np.abs(sd_c - sd_s)[vivants] / echelle)

        resultat[couche] = float(ecart_moyenne + ecart_std)
        resultat[couche + "_canaux_ignores"] = int((~vivants).sum())
    return resultat