# B1 : banque memoire "invariante" a l'eclairage, a budget de coreset constant
# Idee : on ajoute a la banque des copies des images normales sous un eclairage modifie,
# puis on reduit au MEME nombre de patchs que la banque vanilla (comparaison a budget egal).
import numpy as np
import torch

from decalages import SEVERITES
from features import features_patchs
from patchcore import charger

FAMILLES = list(SEVERITES)            # gamma, luminosite, contraste, temperature, ombrage


def tirer_decalages(chemins, familles=None, niveaux=(2, 4), graine=0):
    # une augmentation tiree au hasard (reproductible) pour chaque image de la banque
    # niveaux 2 et 4 = niveaux de VALIDATION : le test (1, 3, 5) reste jamais vu
    familles = familles or FAMILLES
    rng = np.random.default_rng(graine)
    return [(familles[rng.integers(len(familles))], int(rng.choice(niveaux))) for _ in chemins]


@torch.no_grad()
def patchs_banque(chemins, decalages=None, lot=16):
    # tous les patchs de ces images : [M, 1536] (sur le GPU)
    decalages = decalages or [("reference", 0)] * len(chemins)
    groupes = {}
    for c, d in zip(chemins, decalages):          # on regroupe par eclairage pour aller vite
        groupes.setdefault(d, []).append(c)
    morceaux = []
    for (t, niv), cs in groupes.items():
        for i in range(0, len(cs), lot):
            f = features_patchs(charger(cs[i:i + lot], t, niv))
            morceaux.append(f.permute(0, 2, 3, 1).reshape(-1, f.shape[1]))
    return torch.cat(morceaux)


@torch.no_grad()
def coreset(x, n, dim=128, graine=0):
    # coreset glouton k-center (comme PatchCore) : garde n patchs bien repartis
    # distances calculees apres projection aleatoire en 128 dimensions (plus rapide)
    torch.manual_seed(graine)
    proj = torch.randn(x.shape[1], dim, device=x.device) / dim ** 0.5
    z = x @ proj
    i = int(torch.randint(len(z), (1,)))
    choisis = [i]
    d_min = ((z - z[i]) ** 2).sum(1)
    for _ in range(n - 1):
        i = int(torch.argmax(d_min))
        choisis.append(i)
        d_min = torch.minimum(d_min, ((z - z[i]) ** 2).sum(1))
    return x[choisis]


@torch.no_grad()
def construire_banque_b1(chemins, taille, familles=None, graine=0):
    # banque B1 = patchs des images d'origine + patchs d'une copie augmentee de chaque image,
    # reduite par coreset a "taille" patchs (= taille de la banque vanilla)
    x = torch.cat([patchs_banque(chemins),
                   patchs_banque(chemins, tirer_decalages(chemins, familles, graine=graine))])
    return coreset(x, taille, graine=graine), len(x)
