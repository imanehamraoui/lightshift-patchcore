# M3 (partie calcul, Imane) : seuil de l'alerte de changement d'eclairage et son evaluation
#
# Mesure : la derive de layer3 de QR1 (src/stats.py, fonction derive), calculee sur une fenetre
# des 20 dernieres images recues, contre les statistiques de la banque (graine 0).
# Entree : CACHE/layer3_{cat}.npz ecrit par experiments/scores_par_image.py (graine 0) :
#   pour chaque image, moyenne et moyenne des carres de chaque canal de layer3.
# Regle (fixee avant le calcul) :
#   - seuil par categorie, choisi sur le PLI A : valeur qui maximise
#     (part des fenetres detectees aux severites 2 et 4) - (part de fausses alertes sans decalage),
#     milieu de l'intervalle en cas d'egalite ;
#   - evaluation une seule fois sur le PLI B, severites 1, 3, 5 ;
#   - delai : flux simule (20 images sans decalage, puis les images decalees), nombre d'images
#     decalees recues avant la premiere alerte.
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RACINE_DEPOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE_DEPOT / "src"))

FENETRE = 20
ECLAIRAGES = ["gamma", "luminosite", "contraste", "temperature", "ombrage"]


def derive(src, cible, seuil_relatif=0.01):
    # meme formule que src/stats.py (derive), pour une couche ; recopiee ici pour ne pas charger le reseau
    mu_s, sd_s = src
    mu_c, sd_c = cible
    vivants = sd_s > seuil_relatif * np.median(sd_s)
    echelle = sd_s[vivants]
    return float(np.median(np.abs(mu_c - mu_s)[vivants] / echelle) + np.median(np.abs(sd_c - sd_s)[vivants] / echelle))


def stats_groupe(m, m2):
    # m, m2 : [n images, C] -> moyenne et ecart-type de chaque canal sur toutes les positions du groupe
    mu = m.mean(0)
    return mu, np.sqrt(np.maximum(m2.mean(0) - mu ** 2, 0))


class Derives:
    def __init__(self, fichier_npz):
        self.z = np.load(fichier_npz)
        b = self.z["banque|reference|0"]
        self.src = stats_groupe(b[0], b[1])

    def images(self, t, niv):
        cle = "test|reference|0" if t == "reference" else f"test|{t}|{niv}"
        a = self.z[cle]
        return a[0], a[1]

    def fenetre(self, m, m2, idx):
        return derive(self.src, stats_groupe(m[idx], m2[idx]))


def fenetres(D, t, niv, garde, n_fenetres, rng):
    m, m2 = D.images(t, niv)
    idx = np.flatnonzero(garde)
    return np.array([D.fenetre(m, m2, rng.choice(idx, FENETRE, replace=False)) for _ in range(n_fenetres)])


def choisir_seuil(ref, decales):
    # maximise detection - fausses alertes ; si plusieurs seuils font aussi bien, on prend le milieu
    # de cet intervalle (ni colle aux fenetres sans decalage, ni colle aux fenetres decalees)
    candidats = np.unique(np.concatenate([ref, decales]))
    j = np.array([(decales > s).mean() - (ref > s).mean() for s in candidats])
    ex_aequo = candidats[np.isclose(j, j.max())]
    bas = ex_aequo.min()
    haut = candidats[candidats > ex_aequo.max()].min() if (candidats > ex_aequo.max()).any() else ex_aequo.max()
    return float((bas + haut) / 2)


def delai(D, t, niv, garde, seuil, rng, n_flux=50):
    m_r, m2_r = D.images("reference", 0)
    m_d, m2_d = D.images(t, niv)
    idx = np.flatnonzero(garde)
    res = []
    for _ in range(n_flux):
        avant = rng.choice(idx, FENETRE, replace=False)
        apres = rng.permutation(idx)
        flux_m = np.concatenate([m_r[avant], m_d[apres]])
        flux_m2 = np.concatenate([m2_r[avant], m2_d[apres]])
        trouve = np.nan
        for k in range(1, len(apres) + 1):
            w = slice(k, k + FENETRE)
            if derive(D.src, stats_groupe(flux_m[w], flux_m2[w])) > seuil:
                trouve = k
                break
        res.append(trouve)
    return np.array(res, dtype=float)


def main(cache, resultats, categories, sortie, n_fenetres, graine):
    rng = np.random.default_rng(graine)
    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(Path(resultats) / "manifestes" / "manifeste_graine0.csv")
    seuils, choix, evaluation = {}, [], []
    for cat in categories:
        D = Derives(Path(cache) / f"layer3_{cat}.npz")
        test = man[(man.categorie == cat) & (man.role == "test")].reset_index(drop=True)
        n = D.images("reference", 0)[0].shape[0]
        assert n == len(test), f"{cat} : {n} images dans le cache, {len(test)} dans le manifeste"
        pli_a, pli_b = (test.pli == "A").to_numpy(), (test.pli == "B").to_numpy()

        # choix du seuil : pli A, severites 2 et 4
        ref_a = fenetres(D, "reference", 0, pli_a, n_fenetres, rng)
        dec_a = np.concatenate([fenetres(D, t, s, pli_a, n_fenetres, rng) for t in ECLAIRAGES for s in (2, 4)])
        s = choisir_seuil(ref_a, dec_a)
        seuils[cat] = s
        choix.append({"categorie": cat, "seuil": s, "detection_sev_2_4": (dec_a > s).mean(),
                      "fausses_alertes": (ref_a > s).mean()})

        # evaluation : pli B, severites 1, 3, 5 (une seule fois)
        ref_b = fenetres(D, "reference", 0, pli_b, n_fenetres, rng)
        fa = (ref_b > s).mean()
        for t in ECLAIRAGES:
            for niv in (1, 3, 5):
                dec_b = fenetres(D, t, niv, pli_b, n_fenetres, rng)
                d = delai(D, t, niv, pli_b, s, rng)
                evaluation.append({"categorie": cat, "decalage": t, "severite": niv,
                                   "detection": (dec_b > s).mean(), "fausses_alertes": fa,
                                   "delai_median_images": float(np.nanmedian(d)) if np.isfinite(d).any() else np.nan,
                                   "jamais_detecte": float(np.isnan(d).mean())})
        print(f"{cat} : seuil {s:.4f}", flush=True)

    pd.DataFrame(choix).to_csv(sortie / "choix_seuil.csv", index=False)
    ev = pd.DataFrame(evaluation)
    ev.to_csv(sortie / "evaluation.csv", index=False)
    json.dump({"fenetre": FENETRE, "seuils": seuils, "couche": "layer3",
               "mesure": "stats.derive (ecart des moyennes + ecart des ecarts-types, medianes, en ecarts-types source)",
               "regle": "seuil qui maximise detection (severites 2 et 4) - fausses alertes (sans decalage), milieu de l'intervalle en cas d'egalite, pli A, graine 0",
               "graine_banque": 0},
              open(sortie / "seuil_alerte.json", "w"), ensure_ascii=False, indent=2)
    return pd.DataFrame(choix), ev


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--resultats", default="results")
    ap.add_argument("--categories", nargs="+", default=["bottle", "carpet", "hazelnut"])
    ap.add_argument("--sortie", default="results/alerte")
    ap.add_argument("--fenetres", type=int, default=200)
    ap.add_argument("--graine", type=int, default=0)
    a = ap.parse_args()
    main(a.cache, a.resultats, a.categories, a.sortie, a.fenetres, a.graine)
