# M10 : metriques de localisation (AU-PRO jusqu'a 30 % de FPR, AUROC pixel)
#
# Les deux metriques sont calculees a partir d'un "resume" de chaque image
# (comptes de pixels au-dessus de chaque seuil). Ce resume s'additionne d'une image
# a l'autre : on peut donc refaire le calcul sur un tirage bootstrap d'images
# sans recalculer les cartes, ce qui rend les intervalles de confiance rapides.
import numpy as np
from PIL import Image
from scipy import ndimage

TAILLE = 224                      # resolution des cartes et des masques (comme les images)
SIGMA = 4                         # flou gaussien des cartes, comme PatchCore



def _tf_masque(m):
    # meme recadrage que les images (Resize 256 puis CenterCrop 224), sans interpolation
    w, h = m.size
    if w <= h:
        nw, nh = 256, int(256 * h / w)
    else:
        nw, nh = int(256 * w / h), 256
    m = m.resize((nw, nh), Image.NEAREST)
    gauche, haut = int(round((nw - TAILLE) / 2.0)), int(round((nh - TAILLE) / 2.0))
    return m.crop((gauche, haut, gauche + TAILLE, haut + TAILLE))


def masque_de(chemin_image):
    # masque de verite terrain d'une image du test MVTec (zeros pour une image "good")
    chemin_image = str(chemin_image)
    if "/good/" in chemin_image.replace("\\", "/"):
        return np.zeros((TAILLE, TAILLE), dtype=bool)
    chemin_masque = chemin_image.replace("/test/", "/ground_truth/").replace(".png", "_mask.png")
    m = Image.open(chemin_masque).convert("L")
    return np.asarray(_tf_masque(m)) > 127


def carte_agrandie(distances, taille=TAILLE, sigma=SIGMA):
    # distances des patchs [h, w] (28 x 28) -> carte [taille, taille], lissee
    d = np.asarray(distances, dtype=np.float32)
    zoom = (taille / d.shape[0], taille / d.shape[1])
    carte = ndimage.zoom(d, zoom, order=1)
    return ndimage.gaussian_filter(carte, sigma=sigma)


def seuils_communs(cartes, masques, n=300, fpr_max=0.3):
    # seuils choisis pour couvrir finement les FPR de 0 a fpr_max (quantiles des pixels normaux)
    normaux = np.concatenate([c[~m].ravel() for c, m in zip(cartes, masques)])
    niveaux = np.linspace(0, min(1.0, fpr_max * 1.1), n)
    s = np.quantile(normaux, 1 - niveaux)
    s = np.concatenate([[np.max([c.max() for c in cartes]) + 1e-6], s])
    return np.unique(s)[::-1]                    # decroissants -> FPR croissant


def bornes_histogramme(cartes, n=2000):
    toutes = np.concatenate([c.ravel() for c in cartes])
    return np.linspace(toutes.min(), toutes.max() + 1e-6, n + 1)


def resume_image(carte, masque, seuils, bornes):
    # tout ce qu'il faut savoir de cette image pour l'AU-PRO et l'AUROC pixel
    normaux = carte[~masque]
    trie = np.sort(normaux)
    fp = len(trie) - np.searchsorted(trie, seuils, side="right")      # pixels normaux > seuil
    regions = []
    etiquettes, n_regions = ndimage.label(masque, structure=np.ones((3, 3)))
    for r in range(1, n_regions + 1):
        v = np.sort(carte[etiquettes == r])
        regions.append((len(v) - np.searchsorted(v, seuils, side="right")) / len(v))
    return {
        "fp": fp.astype(np.int64),
        "n_normaux": int(len(normaux)),
        "regions": np.array(regions).reshape(-1, len(seuils)),
        "h_normal": np.histogram(normaux, bornes)[0],
        "h_defaut": np.histogram(carte[masque], bornes)[0],
    }


def au_pro(resumes, fpr_max=0.3):
    # aire sous la courbe PRO(FPR) entre 0 et fpr_max, divisee par fpr_max (1 = parfait)
    fp = np.sum([r["fp"] for r in resumes], axis=0)
    n = sum(r["n_normaux"] for r in resumes)
    regions = [r["regions"] for r in resumes if len(r["regions"])]
    if n == 0 or not regions:
        return float("nan")
    fpr = fp / n
    pro = np.concatenate(regions).mean(axis=0)
    fpr, pro = np.concatenate([[0.0], fpr]), np.concatenate([[0.0], pro])
    garde = fpr <= fpr_max
    x, y = fpr[garde], pro[garde]
    if x[-1] < fpr_max:                              # on prolonge exactement jusqu'a fpr_max
        y_fin = np.interp(fpr_max, fpr, pro)
        x, y = np.append(x, fpr_max), np.append(y, y_fin)
    return float(np.trapezoid(y, x) / fpr_max)


def auroc_pixel(resumes):
    # AUROC calculee depuis les histogrammes (les ex aequo comptent pour moitie)
    hn = np.sum([r["h_normal"] for r in resumes], axis=0).astype(float)
    hd = np.sum([r["h_defaut"] for r in resumes], axis=0).astype(float)
    if hn.sum() == 0 or hd.sum() == 0:
        return float("nan")
    normaux_en_dessous = np.cumsum(hn) - hn
    return float((hd * (normaux_en_dessous + 0.5 * hn)).sum() / (hn.sum() * hd.sum()))


def localisation(cartes, masques, fpr_max=0.3, n_bootstrap=0, graine=0):
    # AU-PRO et AUROC pixel d'un ensemble d'images ; IC 95 % par bootstrap sur les images
    seuils = seuils_communs(cartes, masques, fpr_max=fpr_max)
    bornes = bornes_histogramme(cartes)
    resumes = [resume_image(c, m, seuils, bornes) for c, m in zip(cartes, masques)]
    res = {"au_pro": au_pro(resumes, fpr_max), "auroc_pixel": auroc_pixel(resumes)}
    if n_bootstrap:
        rng = np.random.default_rng(graine)
        tirages = [[resumes[i] for i in rng.integers(len(resumes), size=len(resumes))]
                   for _ in range(n_bootstrap)]
        for nom, f in [("au_pro", lambda r: au_pro(r, fpr_max)), ("auroc_pixel", auroc_pixel)]:
            v = np.array([f(t) for t in tirages])
            res[nom + "_ic_bas"], res[nom + "_ic_haut"] = np.nanpercentile(v, [2.5, 97.5])
    return res, resumes
