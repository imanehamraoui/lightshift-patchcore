# Compare les deux versions d'AdaBN a notre methode (B2b), toutes avec le seuil conforme B3.
# Pli B, severites 1, 3, 5, 3 graines, bootstrap apparie par image. Prediction P16.
# Aucun GPU : lit seulement les scores de results/baselines/.
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))
from metriques import seuil_conforme                                   # noqa: E402
from statistiques import bootstrap_apparie, holm, wilcoxon_images      # noqa: E402

CATEGORIES = ["bottle", "carpet", "hazelnut"]
METHODES = ["vanilla", "AdaBN", "AdaBN complet"]
MESURES = ["f1", "fpr", "rappel", "auroc"]


def lire_scores(dossier):
    fichiers = sorted(Path(dossier).glob("adabn_*_graine*.csv.gz"))
    return pd.concat([pd.read_csv(f) for f in fichiers], ignore_index=True)


def preparer(df, methode, categories):
    # une ligne par (graine, eclairage) et une colonne par image de test
    config = {}
    for c in categories:
        pred, score, labels = [], [], None
        x = df[(df.categorie == c) & (df.methode == methode) & (df.severite > 0)]
        for _, y in x.groupby(["graine", "decalage", "severite"]):
            test = y[y.ensemble == "test"].sort_values("image")
            seuil = seuil_conforme(y[y.ensemble == "calib_b3"].score)
            if labels is None:
                labels = test.label.to_numpy()
            assert (labels == test.label.to_numpy()).all()
            pred.append((test.score.to_numpy() > seuil).astype(int))
            score.append(test.score.to_numpy())
        config[c] = {"labels": labels, "pred": np.array(pred), "score": np.array(score)}
    return config


def comparer(df):
    lignes = []
    for nom, cats in [("toutes", CATEGORIES)] + [(c, [c]) for c in CATEGORIES]:
        nous = preparer(df, "B2b", cats)
        for m in METHODES:
            autre = preparer(df, m, cats)
            r = bootstrap_apparie(nous, autre)
            ligne = {"categorie": nom, "methode": f"{m} + B3", "reference": "B2b + B3",
                     "p_wilcoxon": wilcoxon_images(nous, autre)}
            for q in MESURES:
                ligne[q] = r[f"{q}_b"]
                ligne[f"{q}_reference"] = r[f"{q}_a"]
                for s in ("diff", "diff_ic_bas", "diff_ic_haut"):
                    ligne[f"{q}_{s}"] = r[f"{q}_{s}"]
            lignes.append(ligne)
    t = pd.DataFrame(lignes)
    t["p_holm"] = holm(t.p_wilcoxon)
    return t


def seuils(df):
    # rapport seuil / mediane des normales : montre les images normales au score tres eleve
    x = df[df.ensemble == "calib_b3"].groupby(["methode", "categorie", "graine", "decalage", "severite"]).score
    t = x.agg(n="size", mediane="median", seuil=seuil_conforme).reset_index()
    t["rapport"] = t.seuil / t.mediane
    return t


if __name__ == "__main__":
    dossier = RACINE / "results" / "baselines"
    scores = lire_scores(dossier)
    tableau = comparer(scores)
    tableau.round(4).to_csv(dossier / "comparaison_adabn.csv", index=False)
    s = seuils(scores)
    s.round(3).to_csv(dossier / "seuils_adabn.csv", index=False)
    print(tableau[["categorie", "methode", "f1", "fpr", "rappel", "auroc", "f1_diff", "f1_diff_ic_bas",
                   "f1_diff_ic_haut"]].round(3).to_string(index=False))
    print("\nRapport seuil / mediane (moyenne) :")
    print(s.groupby(["methode", "categorie"]).rapport.mean().unstack().round(2).to_string())
    a = tableau[(tableau.categorie == "toutes") & tableau.methode.str.startswith("AdaBN")]
    print("\nP16 (AdaBN + B3 ne bat pas B2b + B3) :", "confirmee" if (a.f1_diff_ic_bas <= 0).all() else "refutee")
