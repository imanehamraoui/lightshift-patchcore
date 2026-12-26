# I2 : tableau principal avec intervalles de confiance (3 graines) et comparaisons appariees
#
# Entree : results/par_image/{cat}_graine{g}.csv.gz (I1) et results/manifestes (protocole-v1).
# Pour chaque configuration (methode + seuil) :
#   seuil source = seuil conforme sur calib_b3 SANS decalage ; B3 = seuil conforme sur calib_b3
#   SOUS l'eclairage teste (alpha = 5 %). Une image est declaree defectueuse si score > seuil.
# Resultats finaux : pli B, eclairages photometriques, severites 1, 3, 5 (protocole-v1).
# Choix de la configuration : pli A, severites 2 et 4 (regle ecrite dans HYPOTHESES.md).
# IC 95 % : bootstrap apparie par image (src/statistiques.py) ; Wilcoxon + correction de Holm.
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RACINE_DEPOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE_DEPOT / "src"))
from decalages import SEVERITES                                          # noqa: E402
from metriques import seuil_conforme                                     # noqa: E402
from statistiques import bootstrap_apparie, holm, wilcoxon_images        # noqa: E402

ALPHA = 0.05
CONFIGS = {                      # nom affiche : (methode des scores, seuil)
    "vanilla": ("vanilla", "source"),
    "vanilla + B3": ("vanilla", "b3"),
    "B2b": ("B2b", "source"),
    "B2b + B3": ("B2b", "b3"),
    "B1": ("B1", "source"),
    "B1 + B3": ("B1", "b3"),
    "B1 + B2b + B3": ("B1+B2b", "b3"),
}
COMPARAISONS = [                 # (A, B, ce que la comparaison teste)
    ("vanilla", "B2b + B3", "P1 : methode proposee contre vanilla"),
    ("vanilla", "vanilla + B3", "effet de B3 seul"),
    ("vanilla + B3", "B2b + B3", "P3 : effet de B2b quand B3 est la"),
    ("B2b + B3", "B1 + B2b + B3", "P2 : B1 ajoute-t-il quelque chose ?"),
]
METRIQUES = ["f1", "fpr", "rappel", "manques", "auroc"]


def charger(resultats, cat, graines):
    m = pd.read_csv(Path(resultats) / "manifestes" / f"manifeste_graine{graines[0]}.csv")
    plis = m[(m.categorie == cat) & (m.role == "test")].set_index("chemin")["pli"]
    morceaux = [pd.read_csv(Path(resultats) / "par_image" / f"{cat}_graine{g}.csv.gz") for g in graines]
    d = pd.concat(morceaux, ignore_index=True)
    d["pli"] = d.image.map(plis)
    return d


def construire(d, config, pli, severites):
    """{"labels": [N], "pred": [K, N], "score": [K, N]} avec K = graines x conditions retenues."""
    methode, seuil = CONFIGS[config]
    dm = d[d.methode == methode]
    test_ref = dm[(dm.ensemble == "test") & (dm.decalage == "reference") & (dm.graine == dm.graine.min())]
    images = sorted(test_ref[test_ref.pli == pli].image) if pli in ("A", "B") else sorted(test_ref.image)
    labels = test_ref.set_index("image").loc[images, "label"].to_numpy()
    preds, scores = [], []
    for g, dg in dm.groupby("graine"):
        ref_b3 = dg[(dg.ensemble == "calib_b3") & (dg.decalage == "reference")].score.to_numpy()
        s_source = seuil_conforme(ref_b3, ALPHA)
        grille = dg[dg.decalage.isin(list(SEVERITES)) & dg.severite.isin(severites)]
        for (t, niv), dc in grille.groupby(["decalage", "severite"]):
            cb = dc[dc.ensemble == "calib_b3"].score.to_numpy()
            s = s_source if seuil == "source" else seuil_conforme(cb, ALPHA)
            sc = dc[dc.ensemble == "test"].set_index("image").loc[images, "score"].to_numpy()
            scores.append(sc)
            preds.append((sc > s).astype(int))
    return {"labels": labels, "pred": np.array(preds), "score": np.array(scores)}


def tableau(donnees, configs, pli, severites, n_bootstrap):
    lignes = []
    for c in configs:
        cfg = {cat: construire(d, c, pli, severites) for cat, d in donnees.items()}
        r = bootstrap_apparie(cfg, n_bootstrap=n_bootstrap)
        ligne = {"configuration": c}
        for m in METRIQUES:
            ligne[m], ligne[f"{m}_ic_bas"], ligne[f"{m}_ic_haut"] = r[f"{m}_a"], r[f"{m}_a_ic_bas"], r[f"{m}_a_ic_haut"]
        lignes.append(ligne)
    return pd.DataFrame(lignes)


def main(resultats, categories, graines, sortie, n_bootstrap):
    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    donnees = {cat: charger(resultats, cat, graines) for cat in categories}
    TEST, VALID = [1, 3, 5], [2, 4]

    # 1) tableau principal : pli B, severites 1, 3, 5, moyenne des categories (chacune compte pareil)
    principal = tableau(donnees, CONFIGS, "B", TEST, n_bootstrap)
    principal.to_csv(sortie / "tableau_principal.csv", index=False)

    # 2) par categorie (on rapporte TOUTES les categories)
    par_cat = pd.concat([tableau({cat: d}, CONFIGS, "B", TEST, n_bootstrap).assign(categorie=cat)
                         for cat, d in donnees.items()], ignore_index=True)
    par_cat.to_csv(sortie / "par_categorie.csv", index=False)

    # 3) par graine (estimations seules) : stabilite entre graines
    par_graine = []
    for g in graines:
        dg = {cat: d[d.graine == g] for cat, d in donnees.items()}
        for c in CONFIGS:
            cfg = {cat: construire(d, c, "B", TEST) for cat, d in dg.items()}
            r = bootstrap_apparie(cfg, n_bootstrap=2)
            par_graine.append({"graine": g, "configuration": c, **{m: r[f"{m}_a"] for m in METRIQUES}})
    par_graine = pd.DataFrame(par_graine)
    par_graine.to_csv(sortie / "par_graine.csv", index=False)

    # 4) comparaisons appariees (memes tirages d'images), Wilcoxon sur les images, correction de Holm
    comp = []
    for a, b, quoi in COMPARAISONS:
        ca = {cat: construire(d, a, "B", TEST) for cat, d in donnees.items()}
        cb = {cat: construire(d, b, "B", TEST) for cat, d in donnees.items()}
        r = bootstrap_apparie(ca, cb, n_bootstrap=n_bootstrap)
        ligne = {"A": a, "B": b, "test": quoi, "p_wilcoxon": wilcoxon_images(ca, cb)}
        for m in METRIQUES:
            ligne[f"{m}_diff"] = r[f"{m}_diff"]
            ligne[f"{m}_diff_ic_bas"], ligne[f"{m}_diff_ic_haut"] = r[f"{m}_diff_ic_bas"], r[f"{m}_diff_ic_haut"]
        comp.append(ligne)
    comp = pd.DataFrame(comp)
    comp["p_holm"] = holm(comp.p_wilcoxon.to_numpy())
    comp.to_csv(sortie / "comparaisons.csv", index=False)

    # 5) regle de choix, appliquee sur le pli A (severites 2 et 4) aux configurations avec B3
    avec_b3 = [c for c, (_, s) in CONFIGS.items() if s == "b3"]
    choix = tableau(donnees, avec_b3, "A", VALID, n_bootstrap)
    choix["nb_briques"] = choix.configuration.str.count(r"\+") + 1
    choix["eligible"] = choix.fpr <= 2 * ALPHA
    el = choix[choix.eligible]
    meilleure = el.loc[el.f1.idxmax()]
    proches = el[el.f1_ic_haut >= meilleure.f1_ic_bas]                 # IC qui recouvrent celui du meilleur
    retenue = proches.sort_values(["nb_briques", "f1"], ascending=[True, False]).iloc[0].configuration
    choix["retenue"] = choix.configuration == retenue
    choix.to_csv(sortie / "choix_pli_A.csv", index=False)

    info = {"categories": categories, "graines": graines, "n_bootstrap": n_bootstrap, "alpha": ALPHA,
            "pli_resultats": "B", "severites_resultats": TEST, "pli_choix": "A", "severites_choix": VALID,
            "configuration_retenue": retenue}
    json.dump(info, open(sortie / "parametres.json", "w"), ensure_ascii=False, indent=2)
    return principal, par_cat, par_graine, comp, choix, retenue


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--resultats", default="results")
    ap.add_argument("--categories", nargs="+", default=["bottle", "carpet", "hazelnut"])
    ap.add_argument("--graines", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--sortie", default="results/s9")
    ap.add_argument("--bootstrap", type=int, default=1000)
    a = ap.parse_args()
    _, _, _, _, _, retenue = main(a.resultats, a.categories, a.graines, a.sortie, a.bootstrap)
    print("Configuration retenue sur le pli A :", retenue)
