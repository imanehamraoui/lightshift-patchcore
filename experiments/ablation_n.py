# M11 : courbe en n, combien d'images normales du nouvel eclairage faut-il ? (QR4)
#
#  - B3 : seuil conforme sur n images de calib_b3, n in {1, 5, 9, 19, max}, 50 tirages,
#         alpha = 5 % et 10 % ; pour vanilla + B3 et pour B2b + B3
#  - B2 : B2a avec k images de calib_b2, k in {1, 5, 10, toutes}, puis B3 sur tout calib_b3
#         (B2b n'a besoin d'aucune image cible : c'est le point k = 0 de la courbe)
# Protocole-v1 : eclairages de test (severites 1, 3, 5), pli B du test, 3 graines.
# Les scores PAR IMAGE sont gardes (results/ablations/courbe_n/scores_*.csv.gz) pour les IC.
import argparse
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from alignement import aligner, patchs_images, scores_patchs, stats_globales, stats_source, transformer  # noqa: E402
from decalages import SEVERITES                                              # noqa: E402
from inference import Detecteur, lire_manifeste                              # noqa: E402
from metriques import seuil_conforme                                         # noqa: E402

CATEGORIES = ["bottle", "carpet", "hazelnut"]
CONDITIONS = [(t, n) for t in SEVERITES for n in (1, 3, 5)]
VALEURS_N = [1, 5, 9, 19]                  # + le maximum disponible
VALEURS_K = [1, 5, 10]                     # + toutes les images de calib_b2
TIRAGES = 50


def mesures(labels, scores, seuil):
    pred = scores > seuil
    vp = int((pred & (labels == 1)).sum())
    fp = int((pred & (labels == 0)).sum())
    fn = int(((~pred) & (labels == 1)).sum())
    rappel = vp / max((labels == 1).sum(), 1)
    f1 = 2 * vp / max(2 * vp + fp + fn, 1)
    return {"fpr": fp / max((labels == 0).sum(), 1), "rappel": rappel, "f1": f1, "manques": fn}


@torch.no_grad()
def scores_condition(banque, src, p_test, p_b3, p_b2, ks):
    out = {}
    for nom, f in [("vanilla", lambda p: p), ("B2b", lambda p: transformer(p, "b", src))]:
        out[nom] = (scores_patchs(f(p_test), banque), scores_patchs(f(p_b3), banque))
    for k in ks:
        mu_c, sd_c = stats_globales(p_b2[:k])
        f = lambda p: aligner(p, mu_c, sd_c, src["mu"], src["sd"])           # noqa: E731
        out[f"B2a k={k}"] = (scores_patchs(f(p_test), banque), scores_patchs(f(p_b3), banque))
    return out


def traiter(racine, cat, g, modeles, manifestes, resultats, pli):
    sortie = Path(resultats) / "ablations" / "courbe_n" / f"scores_{cat}_graine{g}.csv.gz"
    if sortie.exists():
        print(f"{cat} graine {g} : deja fait")
        return pd.read_csv(sortie)
    t0 = time.time()
    roles, test = lire_manifeste(cat, g, racine, manifestes)
    garde = [i for i, p in enumerate(test["plis"]) if pli in ("tous", p)]
    chemins = [roles["test"][i] for i in garde]
    labels = test["labels"][garde]
    det = Detecteur(cat, racine, graine=g, dossier_modeles=modeles, dossier_manifestes=manifestes)
    banque = det.banque
    src = stats_source(roles["banque"])                    # mu, sd globales (B2a) et par image (B2b)
    b2, b3 = roles["calib_b2"], roles["calib_b3"]
    ks = sorted(set([k for k in VALEURS_K if k < len(b2)] + [len(b2)]))
    lignes = []
    for t, niv in CONDITIONS:
        p_test, p_b3, p_b2 = patchs_images(chemins, t, niv), patchs_images(b3, t, niv), patchs_images(b2, t, niv)
        for methode, (s_test, s_b3) in scores_condition(banque, src, p_test, p_b3, p_b2, ks).items():
            lignes += [("test", Path(c).as_posix(), int(l), t, niv, methode, float(s))
                       for c, l, s in zip(chemins, labels, s_test)]
            lignes += [("calib_b3", Path(c).as_posix(), 0, t, niv, methode, float(s)) for c, s in zip(b3, s_b3)]
        del p_test, p_b3, p_b2
    df = pd.DataFrame(lignes, columns=["ensemble", "image", "label", "decalage", "severite", "methode", "score"])
    df.insert(0, "graine", g)
    df.insert(0, "categorie", cat)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(sortie, index=False, compression="gzip")
    print(f"{cat} graine {g} : scores faits en {(time.time() - t0) / 60:.1f} min")
    return df


def courbes(df):
    # a partir des scores par image : courbe B3 en n (tirages) et courbe B2a en k
    rng = np.random.default_rng(0)
    lignes = []
    for (cat, g), d in df.groupby(["categorie", "graine"]):
        for (t, niv), dc in d.groupby(["decalage", "severite"]):
            test = {m: x for m, x in dc[dc.ensemble == "test"].groupby("methode")}
            cal = {m: x.score.to_numpy() for m, x in dc[dc.ensemble == "calib_b3"].groupby("methode")}
            n_max = len(cal["vanilla"])
            for alpha in (0.05, 0.10):
                for methode in ("vanilla", "B2b"):
                    lab = test[methode].label.to_numpy()
                    sc = test[methode].score.to_numpy()
                    for n in sorted(set([v for v in VALEURS_N if v < n_max] + [n_max])):
                        for tir in range(TIRAGES if n < n_max else 1):
                            choix = rng.choice(n_max, size=n, replace=False)
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore")
                                s = seuil_conforme(cal[methode][choix], alpha)
                            lignes.append({"courbe": "B3 en n", "categorie": cat, "graine": g, "decalage": t,
                                           "severite": niv, "methode": methode + " + B3", "alpha": alpha,
                                           "n": n, "n_max": n_max, "tirage": tir, "seuil_fini": math.isfinite(s),
                                           **mesures(lab, sc, s)})
                for methode in [m for m in test if m.startswith("B2a")] + ["B2b"]:
                    lab, sc = test[methode].label.to_numpy(), test[methode].score.to_numpy()
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        s = seuil_conforme(cal[methode], alpha)
                    k = 0 if methode == "B2b" else int(methode.split("=")[1])
                    lignes.append({"courbe": "B2 en k", "categorie": cat, "graine": g, "decalage": t,
                                   "severite": niv, "methode": methode + " + B3", "alpha": alpha, "n": k,
                                   "n_max": n_max, "tirage": 0, "seuil_fini": math.isfinite(s), **mesures(lab, sc, s)})
    return pd.DataFrame(lignes)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--donnees", default="data/MVTecAD")
    ap.add_argument("--modeles", default="modeles")
    ap.add_argument("--manifestes", default="results/manifestes")
    ap.add_argument("--resultats", default="results")
    ap.add_argument("--categories", nargs="+", default=CATEGORIES)
    ap.add_argument("--graines", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--pli", default="B", choices=["A", "B", "tous"])
    args = ap.parse_args()
    df = pd.concat([traiter(args.donnees, c, g, args.modeles, args.manifestes, args.resultats, args.pli)
                    for g in args.graines for c in args.categories])
    c = courbes(df)
    dossier = Path(args.resultats) / "ablations" / "courbe_n"
    c.to_csv(dossier / "courbe_n_detail.csv", index=False)
    resume = (c.groupby(["courbe", "methode", "alpha", "n"])[["fpr", "rappel", "f1", "manques"]]
              .agg(["mean", "std"]).round(4))
    resume.columns = ["_".join(x) for x in resume.columns]
    resume.reset_index().to_csv(dossier / "courbe_n_resume.csv", index=False)
    print(resume.to_string())
