# B2 : alignement des statistiques des features avant la comparaison a la banque
import torch

from features import features_patchs
from patchcore import charger


@torch.no_grad()
def patchs_images(chemins, type_decalage="reference", niveau=0, lot=16):
    # features de chaque image : [N images, 784 patchs, 1536 canaux] (sur le GPU)
    morceaux = []
    for i in range(0, len(chemins), lot):
        f = features_patchs(charger(chemins[i:i + lot], type_decalage, niveau))
        morceaux.append(f.permute(0, 2, 3, 1).reshape(f.shape[0], -1, f.shape[1]))
    return torch.cat(morceaux)


@torch.no_grad()
def stats_globales(p):
    # moyenne et ecart-type de chaque canal, sur toutes les images et positions : [C], [C]
    q = p.reshape(-1, p.shape[-1]).double()
    return q.mean(0).float(), q.std(0).float()


@torch.no_grad()
def stats_par_image(p):
    # moyenne et ecart-type de chaque canal, image par image : [N, 1, C]
    return p.mean(1, keepdim=True), p.std(1, keepdim=True)


@torch.no_grad()
def stats_source(chemins, lot=16):
    # statistiques de reference, calculees sur les images de la banque (eclairage d'origine),
    # par paquets pour ne pas garder toutes les features en memoire
    somme = somme2 = mu_img = sd_img = None
    n_patchs = n_images = 0
    for i in range(0, len(chemins), lot):
        p = patchs_images(chemins[i:i + lot])                 # [B, P, C]
        q = p.reshape(-1, p.shape[-1]).double()
        m, d = stats_par_image(p)
        somme = q.sum(0) if somme is None else somme + q.sum(0)
        somme2 = (q ** 2).sum(0) if somme2 is None else somme2 + (q ** 2).sum(0)
        mu_img = m.sum(0) if mu_img is None else mu_img + m.sum(0)
        sd_img = d.sum(0) if sd_img is None else sd_img + d.sum(0)
        n_patchs += q.shape[0]
        n_images += p.shape[0]
    mu = somme / n_patchs
    sd = torch.sqrt(torch.clamp(somme2 / n_patchs - mu ** 2, min=0))
    return {"mu": mu.float(), "sd": sd.float(),                       # pour B2a
            "mu_img": mu_img / n_images, "sd_img": sd_img / n_images}  # pour B2b (moyenne par image)


def aligner(p, mu_c, sd_c, mu_s, sd_s, seuil_relatif=0.01):
    # z' = (z - moyenne cible) / ecart-type cible * ecart-type source + moyenne source
    # plancher sur l'ecart-type cible : evite de diviser par ~0 (canaux eteints par la ReLU)
    plancher = float(seuil_relatif * sd_c.median())
    sd_c = torch.clamp(sd_c, min=plancher)
    return (p - mu_c) / sd_c * sd_s + mu_s


def transformer(p, methode, src, cible=None):
    # applique une variante de B2 a des features p : [N, P, C]
    if methode == "aucune":
        return p
    if methode == "a":   # stats cible estimees sur k images normales du nouvel eclairage
        return aligner(p, cible[0], cible[1], src["mu"], src["sd"])
    if methode == "b":   # stats cible = celles de l'image elle-meme (aucune image en plus)
        mu_c, sd_c = stats_par_image(p)
        return aligner(p, mu_c, sd_c, src["mu_img"], src["sd_img"])
    raise ValueError(f"methode inconnue : {methode}")


@torch.no_grad()
def scores_patchs(p, banque, morceau=4096):
    # score de chaque image = distance du pire patch a son plus proche voisin dans la banque
    N, P, C = p.shape
    q = p.reshape(-1, C)
    d = torch.cat([torch.cdist(q[i:i + morceau], banque).min(dim=1).values
                   for i in range(0, len(q), morceau)])
    return d.reshape(N, P).max(dim=1).values.cpu().numpy()