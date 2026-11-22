# B2 : alignement des statistiques des features avant la comparaison a la banque
# Variantes : (a) stats sur k images cibles (type AdaBN), (b) stats par image,
#             (c) alignement de covariance (type CORAL, Sun et al. 2016)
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
    somme = somme2 = produits = mu_img = sd_img = None
    n_patchs = n_images = 0
    for i in range(0, len(chemins), lot):
        p = patchs_images(chemins[i:i + lot])                 # [B, P, C]
        q = p.reshape(-1, p.shape[-1]).double()
        m, d = stats_par_image(p)
        somme = q.sum(0) if somme is None else somme + q.sum(0)
        somme2 = (q ** 2).sum(0) if somme2 is None else somme2 + (q ** 2).sum(0)
        produits = q.T @ q if produits is None else produits + q.T @ q   # pour la covariance (B2c)
        mu_img = m.sum(0) if mu_img is None else mu_img + m.sum(0)
        sd_img = d.sum(0) if sd_img is None else sd_img + d.sum(0)
        n_patchs += q.shape[0]
        n_images += p.shape[0]
    mu = somme / n_patchs
    sd = torch.sqrt(torch.clamp(somme2 / n_patchs - mu ** 2, min=0))
    cov = (produits - n_patchs * torch.outer(mu, mu)) / (n_patchs - 1)
    return {"mu": mu.float(), "sd": sd.float(),                       # pour B2a
            "mu_img": mu_img / n_images, "sd_img": sd_img / n_images,  # pour B2b (moyenne par image)
            "mu64": mu, "cov": cov}                                    # pour B2c (double precision)


def aligner(p, mu_c, sd_c, mu_s, sd_s, seuil_relatif=0.01):
    # z' = (z - moyenne cible) / ecart-type cible * ecart-type source + moyenne source
    # plancher sur l'ecart-type cible : evite de diviser par ~0 (canaux eteints par la ReLU)
    plancher = float(seuil_relatif * sd_c.median())
    sd_c = torch.clamp(sd_c, min=plancher)
    return (p - mu_c) / sd_c * sd_s + mu_s


# ---------- B2c : CORAL ----------

@torch.no_grad()
def ledoit_wolf(q):
    # covariance "retrecie" de Ledoit-Wolf (meme formule que sklearn) : [C, C]
    # utile car avec peu d'images cibles, la covariance brute est tres bruitee
    n, d = q.shape
    x = q - q.mean(0)
    emp = x.T @ x / n
    x2 = x ** 2
    trace_emp = x2.sum(0) / n
    mu = trace_emp.sum() / d
    beta_ = (x2.T @ x2).sum()
    delta_ = (emp ** 2).sum()
    beta = (beta_ / n - delta_) / (d * n)
    delta = (delta_ - 2 * mu * trace_emp.sum() + d * mu ** 2) / d
    beta = torch.minimum(beta, delta)
    retrait = 0.0 if float(beta) == 0 else float(beta / delta)
    cov = (1 - retrait) * emp + retrait * mu * torch.eye(d, dtype=q.dtype, device=q.device)
    return cov, retrait


@torch.no_grad()
def puissance(cov, a, plancher_relatif=1e-3):
    # cov ** a pour une matrice symetrique (a = 0.5 ou -0.5), valeurs propres planchees
    w, v = torch.linalg.eigh(cov)
    w = torch.clamp(w, min=plancher_relatif * float(w.clamp(min=0).mean()))
    return (v * w ** a) @ v.T


@torch.no_grad()
def cible_coral(p_cible, src):
    # prepare B2c a partir de k images normales du nouvel eclairage : renvoie (mu_c, A)
    # z' = (z - mu_c) @ A + mu_s   avec   A = Cov_cible^(-1/2) @ Cov_source^(1/2)
    q = p_cible.reshape(-1, p_cible.shape[-1]).double()
    cov_c, _ = ledoit_wolf(q)
    a = puissance(cov_c, -0.5) @ puissance(src["cov"], 0.5)
    return q.mean(0).float(), a.float()


def transformer(p, methode, src, cible=None):
    # applique une variante de B2 a des features p : [N, P, C]
    if methode == "aucune":
        return p
    if methode == "a":   # stats cible estimees sur k images normales du nouvel eclairage
        return aligner(p, cible[0], cible[1], src["mu"], src["sd"])
    if methode == "b":   # stats cible = celles de l'image elle-meme (aucune image en plus)
        mu_c, sd_c = stats_par_image(p)
        return aligner(p, mu_c, sd_c, src["mu_img"], src["sd_img"])
    if methode == "c":   # CORAL : aligne moyenne ET covariance (liens entre canaux)
        mu_c, a = cible
        return (p - mu_c) @ a + src["mu"]
    raise ValueError(f"methode inconnue : {methode}")


@torch.no_grad()
def scores_patchs(p, banque, morceau=4096):
    # score de chaque image = distance du pire patch a son plus proche voisin dans la banque
    N, P, C = p.shape
    q = p.reshape(-1, C)
    d = torch.cat([torch.cdist(q[i:i + morceau], banque).min(dim=1).values
                   for i in range(0, len(q), morceau)])
    return d.reshape(N, P).max(dim=1).values.cpu().numpy()
