# grid (quatrieme piece, traitee a part) : toutes les methodes sur les memes images et les memes graines.
# Pli B, severites 1, 3, 5, bootstrap apparie par image. Aucun GPU : lit results/baselines/grid/.
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from comparer_stfpm import MESURES, RACINE, fpr_a_rappel_fixe, preparer
from statistiques import bootstrap_apparie

GRID = ["grid"]
CONFIGS = [("vanilla", False), ("vanilla", True), ("B2b", True), ("STFPM", False), ("STFPM", True),
           ("AdaBN", True), ("AdaBN complet", True)]


def lire_scores(dossier):
    df = pd.concat([pd.read_csv(f) for f in sorted(Path(dossier).glob("*_graine*.csv.gz"))], ignore_index=True)
    # STFPM contient les deux plis : on garde le pli B, comme pour les autres methodes
    df = df[(df.methode != "STFPM") | (df.ensemble == "calib_b3") | (df.pli == "B")].copy()
    df["image"] = df.image.str.replace("data/MVTecAD/", "", regex=False)
    return df


def tableau(df):
    lignes, comparaisons = [], []
    reference = preparer(df, "vanilla", True, (1, 3, 5), GRID)
    for m, b3 in CONFIGS:
        nom = m + (" + B3" if b3 else "")
        conf = preparer(df, m, b3, (1, 3, 5), GRID)
        r = bootstrap_apparie(reference, conf)
        ligne = {"configuration": nom}
        for q in MESURES:
            ligne.update({q: r[f"{q}_b"], f"{q}_ic_bas": r[f"{q}_b_ic_bas"], f"{q}_ic_haut": r[f"{q}_b_ic_haut"]})
        ligne["fpr_a_rappel_95"] = fpr_a_rappel_fixe(conf)
        lignes.append(ligne)
        if nom != "vanilla + B3":
            c = {"configuration": nom, "reference": "vanilla + B3"}
            for q in MESURES:
                c.update({f"{q}_{s}": r[f"{q}_{s}"] for s in ("diff", "diff_ic_bas", "diff_ic_haut")})
            comparaisons.append(c)
    return pd.DataFrame(lignes), pd.DataFrame(comparaisons)


def auroc_par_graine(df):
    lignes = []
    for m in ("vanilla", "B2b", "STFPM", "AdaBN", "AdaBN complet"):
        for nom, sev in (("non", (0,)), ("oui", (1, 3, 5))):
            d = preparer(df, m, True, sev, GRID)["grid"]
            for g, s in enumerate(np.array_split(d["score"], 3)):
                lignes.append({"methode": m, "decalage": nom, "graine": g,
                               "auroc": np.mean([roc_auc_score(d["labels"], v) for v in s])})
    return pd.DataFrame(lignes)


if __name__ == "__main__":
    dossier = RACINE / "results" / "baselines" / "grid"
    scores = lire_scores(dossier)
    principal, comparaisons = tableau(scores)
    graines = auroc_par_graine(scores)
    principal.round(4).to_csv(dossier / "tableau_grid.csv", index=False)
    comparaisons.round(4).to_csv(dossier / "comparaisons_grid.csv", index=False)
    graines.round(4).to_csv(dossier / "auroc_par_graine_grid.csv", index=False)
    print(principal[["configuration", *MESURES, "fpr_a_rappel_95"]].round(3).to_string(index=False))
    print("\nEcart avec vanilla + B3 :")
    print(comparaisons[["configuration", "f1_diff", "f1_diff_ic_bas", "f1_diff_ic_haut", "rappel_diff",
                        "rappel_diff_ic_bas", "rappel_diff_ic_haut"]].round(3).to_string(index=False))
    print("\nAUROC par graine :")
    print(graines.pivot_table(index="graine", columns=["methode", "decalage"], values="auroc").round(3).to_string())
