# M10 : localisation des defauts, AU-PRO (jusqu'a 30 % de FPR) et AUROC pixel
#
# Cartes calculees avec le Detecteur (le meme code que l'API) : distances des patchs agrandies
# a 224 x 224, flou gaussien sigma = 4. Protocole-v1 :
#   conditions : reference + severite 3 des 5 eclairages
#   methodes   : vanilla et B2b
#   images     : pli B du test (resultats finaux), 3 graines
# Intervalle de confiance : bootstrap PAR IMAGE, les memes images tirees pour les 3 graines
# et pour les 2 methodes (comparaison appariee).
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from decalages import SEVERITES                                              # noqa: E402
from inference import Detecteur, lire_manifeste                              # noqa: E402
from metriques_pixel import (au_pro, auroc_pixel, bornes_histogramme, masque_de,  # noqa: E402
                             resume_image, seuils_communs)

CATEGORIES = ["bottle", "carpet", "hazelnut"]
CONDITIONS = [("reference", 0)] + [(t, 3) for t in SEVERITES]
METHODES = ["vanilla", "B2b"]


def resumes_condition(det, chemins, masques, t, niv):
    cartes = {m: [] for m in METHODES}
    for c in chemins:
        r = det.predire_plusieurs(c, METHODES, t, niv)
        for m in METHODES:
            cartes[m].append(r[m]["carte"])
    out = {}
    for m in METHODES:
        seuils = seuils_communs(cartes[m], masques)
        bornes = bornes_histogramme(cartes[m])
        out[m] = [resume_image(cm, mk, seuils, bornes) for cm, mk in zip(cartes[m], masques)]
    return out


def traiter(racine, cat, graines, modeles, manifestes, resultats, n_bootstrap, pli):
    t0 = time.time()
    par_graine = {}                    # graine -> (condition, methode) -> resumes par image
    for g in graines:
        roles, test = lire_manifeste(cat, g, racine, manifestes)
        garde = [i for i, p in enumerate(test["plis"]) if pli in ("tous", p)]
        chemins = [roles["test"][i] for i in garde]
        masques = [masque_de(c) for c in chemins]
        det = Detecteur(cat, racine, graine=g, dossier_modeles=modeles, dossier_manifestes=manifestes)
        par_graine[g] = {}
        for t, niv in CONDITIONS:
            for m, res in resumes_condition(det, chemins, masques, t, niv).items():
                par_graine[g][(t, niv, m)] = res
        print(f"  {cat} graine {g} : cartes faites ({time.time() - t0:.0f} s)")
        del det

    n_img = len(next(iter(par_graine[graines[0]].values())))
    rng = np.random.default_rng(0)
    tirages = [rng.integers(n_img, size=n_img) for _ in range(n_bootstrap)]
    lignes = []
    for t, niv in CONDITIONS:
        boot = {}
        for m in METHODES:
            ligne = {"categorie": cat, "decalage": t, "severite": niv, "methode": m, "pli": pli,
                     "images": n_img, "graines": len(graines)}
            for nom, f in (("au_pro", au_pro), ("auroc_pixel", auroc_pixel)):
                par_g = [f(par_graine[g][(t, niv, m)]) for g in graines]
                ligne[nom] = float(np.mean(par_g))
                for g, v in zip(graines, par_g):
                    ligne[f"{nom}_graine{g}"] = v
                b = np.array([np.mean([f([par_graine[g][(t, niv, m)][i] for i in idx]) for g in graines])
                              for idx in tirages])
                boot[(m, nom)] = b
                ligne[f"{nom}_ic_bas"], ligne[f"{nom}_ic_haut"] = np.nanpercentile(b, [2.5, 97.5])
            lignes.append(ligne)
        # difference appariee B2b - vanilla (memes images tirees)
        for nom in ("au_pro", "auroc_pixel"):
            d = boot[("B2b", nom)] - boot[("vanilla", nom)]
            lignes[-1][f"{nom}_diff_vs_vanilla"] = lignes[-1][nom] - lignes[-2][nom]
            lignes[-1][f"{nom}_diff_ic_bas"], lignes[-1][f"{nom}_diff_ic_haut"] = np.nanpercentile(d, [2.5, 97.5])
    df = pd.DataFrame(lignes)
    sortie = Path(resultats) / "localisation" / f"localisation_{cat}.csv"
    sortie.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(sortie, index=False)
    print(f"{cat} : termine en {(time.time() - t0) / 60:.1f} min")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--donnees", default="data/MVTecAD")
    ap.add_argument("--modeles", default="modeles")
    ap.add_argument("--manifestes", default="results/manifestes")
    ap.add_argument("--resultats", default="results")
    ap.add_argument("--categories", nargs="+", default=CATEGORIES)
    ap.add_argument("--graines", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--pli", default="B", choices=["A", "B", "tous"])
    args = ap.parse_args()
    tout = []
    for cat in args.categories:
        sortie = Path(args.resultats) / "localisation" / f"localisation_{cat}.csv"
        if sortie.exists():
            print(f"{cat} : deja fait")
            tout.append(pd.read_csv(sortie))
            continue
        tout.append(traiter(args.donnees, cat, args.graines, args.modeles, args.manifestes,
                            args.resultats, args.bootstrap, args.pli))
    df = pd.concat(tout)
    df.to_csv(Path(args.resultats) / "localisation" / "localisation.csv", index=False)
    print(df[["categorie", "decalage", "methode", "au_pro", "au_pro_ic_bas", "au_pro_ic_haut",
              "auroc_pixel"]].round(3).to_string(index=False))
