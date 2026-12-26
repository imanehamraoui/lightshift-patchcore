# Tests de M10 : AU-PRO et AUROC pixel sur des cas jouets dont on connait la reponse
import numpy as np
import pytest
from PIL import Image
from scipy import ndimage

import metriques_pixel as mp


def cas(n=8, graine=0, force=2.0, taille=64):
    # moitie des images avec deux defauts rectangulaires ; carte = bruit + signal sur le defaut
    rng = np.random.default_rng(graine)
    cartes, masques = [], []
    for i in range(n):
        m = np.zeros((taille, taille), bool)
        if i % 2:
            m[10:20, 10:25] = True
            m[40:50, 30:35] = True
        cartes.append(rng.normal(size=(taille, taille)) + force * m)
        masques.append(m)
    return cartes, masques


def au_pro_exact(cartes, masques, fpr_max=0.3):
    # calcul direct avec TOUS les seuils possibles (lent, mais sans approximation)
    s = np.unique(np.concatenate([c.ravel() for c in cartes]))[::-1]
    neg = np.sort(np.concatenate([c[~m] for c, m in zip(cartes, masques)]))
    fpr = (len(neg) - np.searchsorted(neg, s, side="right")) / len(neg)
    regions = []
    for c, m in zip(cartes, masques):
        lab, k = ndimage.label(m, np.ones((3, 3)))
        for r in range(1, k + 1):
            v = np.sort(c[lab == r])
            regions.append((len(v) - np.searchsorted(v, s, side="right")) / len(v))
    pro = np.mean(regions, axis=0)
    x, y = np.r_[0, fpr], np.r_[0, pro]
    g = x <= fpr_max
    xi, yi = np.r_[x[g], fpr_max], np.r_[y[g], np.interp(fpr_max, x, y)]
    return np.trapezoid(yi, xi) / fpr_max


def test_carte_parfaite_donne_1():
    cartes, masques = cas()
    parfaites = [m.astype(float) for m in masques]
    r, _ = mp.localisation(parfaites, masques)
    assert r["au_pro"] == pytest.approx(1.0, abs=1e-6)
    assert r["auroc_pixel"] == pytest.approx(1.0, abs=1e-6)


def test_carte_au_hasard_donne_015():
    # carte sans information : PRO(FPR) = FPR, aire 0,045 sur [0 ; 0,3], soit 0,15 une fois normalisee
    cartes, masques = cas(force=0.0, n=20, taille=96)
    r, _ = mp.localisation(cartes, masques)
    assert r["au_pro"] == pytest.approx(0.15, abs=0.02)
    assert r["auroc_pixel"] == pytest.approx(0.5, abs=0.02)


def test_proche_du_calcul_exact():
    cartes, masques = cas(force=1.0)
    r, _ = mp.localisation(cartes, masques)
    assert r["au_pro"] == pytest.approx(au_pro_exact(cartes, masques), abs=1e-3)


def test_auroc_pixel_comme_sklearn():
    from sklearn.metrics import roc_auc_score
    cartes, masques = cas(force=1.0)
    r, _ = mp.localisation(cartes, masques)
    attendu = roc_auc_score(np.concatenate([m.ravel() for m in masques]),
                            np.concatenate([c.ravel() for c in cartes]))
    assert r["auroc_pixel"] == pytest.approx(attendu, abs=2e-3)


def test_intervalle_contient_l_estimation():
    cartes, masques = cas(force=1.0, n=12)
    r, _ = mp.localisation(cartes, masques, n_bootstrap=100)
    assert r["au_pro_ic_bas"] <= r["au_pro"] <= r["au_pro_ic_haut"]
    assert r["auroc_pixel_ic_bas"] <= r["auroc_pixel"] <= r["auroc_pixel_ic_haut"]


def test_carte_agrandie_taille_et_lissage():
    d = np.zeros((28, 28))
    d[14, 14] = 10
    c = mp.carte_agrandie(d)
    assert c.shape == (224, 224)
    assert c.max() < 10                          # le flou etale le pic
    assert np.unravel_index(c.argmax(), c.shape) in [(i, j) for i in range(108, 124) for j in range(108, 124)]


def test_masque_recadre_comme_les_images():
    # meme geometrie que torchvision (Resize 256 + CenterCrop 224), verifiee si torchvision existe
    m = np.zeros((900, 900), np.uint8)
    m[400:500, 100:300] = 255
    img = Image.fromarray(m)
    r = np.asarray(mp._tf_masque(img)) > 127
    assert r.shape == (224, 224)
    T = pytest.importorskip("torchvision.transforms")
    ref = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.NEAREST), T.CenterCrop(224)])
    assert (r == (np.asarray(ref(img)) > 127)).mean() > 0.999
