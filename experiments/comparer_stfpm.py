# Compare STFPM a PatchCore (vanilla) et a notre methode (B2b), memes images et memes dossiers.
# Pli B, severites 1, 3, 5, 3 graines, bootstrap apparie par image. Prediction P12.
# Aucun GPU : lit seulement les scores de results/baselines/.
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))
from metriques import seuil_conforme               # noqa: E402
from statistiques import bootstrap_apparie         # noqa: E402

CATEGORIES = ["bottle", "carpet", "hazelnut"]
MESURES = ["f1", "fpr", "rappel", "auroc"]
CONFIGS = [("vanilla", False), ("STFPM", False), ("vanilla", True), ("STFPM", True), ("B2b", True)]


def lire_scores(dossier):
    # PatchCore et B2b viennent des fichiers adabn_*, calcules sur le meme dossier d'images que STFPM
    pc = pd.concat([pd.read_csv(f) for f in sorted(Path(dossier).glob("adabn_*_graine*.csv.gz"))])
    pc = pc[pc.methode.isin(["vanilla", "B2b"])]
    st = pd.concat([pd.read_csv(f) for f in sorted(Path(dossier).glob("stfpm_*_graine*.csv.gz"))])
    st = st[(st.ensemble == "calib_b3") | (st.pli == "B")]
    df = pd.concat([pc, st], ignore_index=True)
    df["image"] = df.image.str.replace("data/MVTecAD/", "", regex=False)
    return df


def preparer(df, methode, b3, severites, categories=CATEGORIES):
    # b3 = False : seuil calcule sur les normales sans decalage ; True : recalcule sous l'eclairage teste
    config = {}
    for c in categories:
        x = df[(df.categorie == c) & (df.methode == methode)]
        pred, score, images, labels = [], [], None, None
        for g in sorted(x.graine.unique()):
            y = x[x.graine == g]
            calib = y[y.ensemble == "calib_b3"]
            source = seuil_conforme(calib[calib.severite == 0].score)
            for (t, n), z in y[y.severite.isin(severites)].groupby(["decalage", "severite"]):
                test = z[z.ensemble == "test"].sort_values("image")
                if images is None:
                    images, labels = test.image.to_list(), test.label.to_numpy()
                assert images == test.image.to_list()
                seuil = seuil_conforme(z[z.ensemble == "calib_b3"].score) if b3 else source
                pred.append((test.score.to_numpy() > seuil).astype(int))
                score.append(test.score.to_numpy())
        config[c] = {"labels": labels, "pred": np.array(pred), "score": np.array(score), "images": images}
    return config


def fpr_a_rappel_fixe(config, rappel=0.95):
    # part des normales rejetees si on place le seuil pour trouver 95 % des defauts
    # (diagnostic : ce seuil utilise les etiquettes du test, il n'est pas utilisable en usine)
    res = []
    for d in config.values():
        pos, neg = d["score"][:, d["labels"] == 1], d["score"][:, d["labels"] == 0]
        k = int(np.ceil(rappel * pos.shape[1]))
        seuil = np.sort(pos, axis=1)[:, pos.shape[1] - k]
        res.append((neg >= seuil[:, None]).mean())
    return float(np.mean(res))


def tableaux(df):
    principal = []
    for nom, cats in [("toutes", CATEGORIES)] + [(c, [c]) for c in CATEGORIES]:
        for m, b3 in CONFIGS:
            conf = preparer(df, m, b3, (1, 3, 5), cats)
            r = bootstrap_apparie(conf)
            ligne = {"categorie": nom, "configuration": m + (" + B3" if b3 else "")}
            for q in MESURES:
                ligne.update({q: r[f"{q}_a"], f"{q}_ic_bas": r[f"{q}_a_ic_bas"], f"{q}_ic_haut": r[f"{q}_a_ic_haut"]})
            ligne["fpr_a_rappel_95"] = fpr_a_rappel_fixe(conf)
            principal.append(ligne)
    comp = []
    for nom, a, b in [("STFPM + B3 contre B2b + B3", ("B2b", True), ("STFPM", True)),
                      ("STFPM + B3 contre vanilla + B3", ("vanilla", True), ("STFPM", True)),
                      ("effet de B3 sur STFPM", ("STFPM", False), ("STFPM", True)),
                      ("STFPM contre vanilla", ("vanilla", False), ("STFPM", False))]:
        r = bootstrap_apparie(preparer(df, *a, (1, 3, 5)), preparer(df, *b, (1, 3, 5)))
        ligne = {"comparaison": nom}
        for q in MESURES:
            ligne.update({f"{q}_{s}": r[f"{q}_{s}"] for s in ("diff", "diff_ic_bas", "diff_ic_haut")})
        comp.append(ligne)
    graines = []
    for m in ("vanilla", "B2b", "STFPM"):
        for sev in [(0,), (1, 3, 5)]:
            for c, d in preparer(df, m, True, sev).items():
                for g, s in enumerate(np.array_split(d["score"], 3)):
                    graines.append({"categorie": c, "graine": g, "methode": m, "decalage": "non" if sev == (0,) else "oui",
                                    "auroc": np.mean([roc_auc_score(d["labels"], v) for v in s])})
    return pd.DataFrame(principal), pd.DataFrame(comp), pd.DataFrame(graines)


if __name__ == "__main__":
    dossier = RACINE / "results" / "baselines"
    principal, comp, graines = tableaux(lire_scores(dossier))
    principal.round(4).to_csv(dossier / "stfpm_tableau.csv", index=False)
    comp.round(4).to_csv(dossier / "stfpm_comparaisons.csv", index=False)
    graines.round(4).to_csv(dossier / "stfpm_auroc_par_graine.csv", index=False)
    print(principal[["categorie", "configuration", *MESURES, "fpr_a_rappel_95"]].round(3).to_string(index=False))
    print("\n" + comp.round(3).T.to_string(header=False))
    print("\n" + graines.pivot_table(index=["categorie", "graine"], columns=["methode", "decalage"], values="auroc").round(3).to_string())
