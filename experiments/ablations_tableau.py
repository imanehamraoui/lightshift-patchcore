# I4 : tableaux et verdicts des ablations (P5 a P8), a partir de results/ablations/par_image/.
# Memes regles que I2 : pli B, eclairages aux severites 1, 3, 5, toutes les graines disponibles,
# seuil source = seuil conforme sur calib_b3 sans decalage, B3 = seuil conforme sous l'eclairage teste,
# IC 95 % par bootstrap apparie par image (memes tirages pour les deux methodes comparees).
#
# Lecture des predictions (fixee ici AVANT de regarder le pli B des ablations) :
#   P5 : layer2 + layer3 a la meilleure AUROC des trois ; FPR au seuil source de L3 seule > L2 seule.
#   P6 : AUROC de vanilla : max - min < 1 point entre 1 %, 10 %, 25 % ; gain d'AUROC de B1 a budget
#        egal le plus grand a 1 %, et <= 1 point.
#   P7 : (FPR au seuil source) l'ombrage donne la plus forte baisse de FPR parmi les familles et au
#        moins la moitie de la baisse de B1 complet ; aucune famille seule n'a un FPR < 10 %.
#   P8 : (AUROC) B2b >= B2a : la borne haute de l'IC de (B2b - B2a) est >= 0 ;
#        B2a > B2c : la borne basse de l'IC de (B2a - B2c) est > 0.
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RACINE_DEPOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE_DEPOT / "src"))
from decalages import SEVERITES                                  # noqa: E402
from metriques import seuil_conforme                             # noqa: E402
from statistiques import bootstrap_apparie                       # noqa: E402

ALPHA = 0.05
TEST = [1, 3, 5]
METRIQUES = ["f1", "fpr", "rappel", "manques", "auroc"]
FAMILLES = list(SEVERITES)
METHODES = (["vanilla", "L2 seule", "L3 seule", "vanilla c1", "vanilla c25", "B1", "B1 c1", "B1 c25"]
            + [f"B1 {f}" for f in FAMILLES] + ["B2a", "B2b", "B2c"])


def charger(dossier, cat, graines):
    morceaux = [pd.read_csv(Path(dossier) / f"{cat}_graine{g}.csv.gz") for g in graines
                if (Path(dossier) / f"{cat}_graine{g}.csv.gz").exists()]
    if not morceaux:
        raise FileNotFoundError(f"aucun fichier d'ablation pour {cat}")
    d = pd.concat(morceaux, ignore_index=True)
    m = pd.read_csv(Path(dossier).parents[1] / "manifestes" / "manifeste_graine0.csv")
    pli = dict(zip(m[m.categorie == cat].chemin, m[m.categorie == cat].pli))
    d["pli"] = d.image.map(pli)
    return d


def construire(d, methode, seuil, pli="B"):
    """Predictions [K, N] d'une methode : K = graines x eclairages x severites de test, N = images du pli."""
    dm = d[d.methode == methode]
    ref = dm[(dm.ensemble == "test") & (dm.decalage == "reference") & (dm.graine == dm.graine.min())]
    images = sorted(ref[ref.pli == pli].image)
    labels = ref.set_index("image").loc[images, "label"].to_numpy()
    preds, scores = [], []
    for _, dg in dm.groupby("graine"):
        s_source = seuil_conforme(dg[(dg.ensemble == "calib_b3") & (dg.decalage == "reference")].score, ALPHA)
        grille = dg[dg.decalage.isin(FAMILLES) & dg.severite.isin(TEST)]
        for _, dc in grille.groupby(["decalage", "severite"]):
            s = s_source if seuil == "source" else seuil_conforme(dc[dc.ensemble == "calib_b3"].score, ALPHA)
            sc = dc[dc.ensemble == "test"].set_index("image").loc[images, "score"].to_numpy()
            scores.append(sc)
            preds.append((sc > s).astype(int))
    return {"labels": labels, "pred": np.array(preds), "score": np.array(scores)}


def config(donnees, methode, seuil):
    return {cat: construire(d, methode, seuil) for cat, d in donnees.items()}


def tableau(donnees, n_bootstrap):
    out = []
    for m in METHODES:
        for seuil in ("source", "B3"):
            r = bootstrap_apparie(config(donnees, m, seuil), n_bootstrap=n_bootstrap)
            ligne = {"methode": m, "seuil": seuil}
            for k in METRIQUES:
                ligne[k], ligne[f"{k}_ic_bas"], ligne[f"{k}_ic_haut"] = r[f"{k}_a"], r[f"{k}_a_ic_bas"], r[f"{k}_a_ic_haut"]
            out.append(ligne)
    return pd.DataFrame(out)


def comparer(donnees, a, b, seuil, n_bootstrap, nom):
    r = bootstrap_apparie(config(donnees, a, seuil), config(donnees, b, seuil), n_bootstrap=n_bootstrap)
    ligne = {"comparaison": nom, "A": a, "B": b, "seuil": seuil}
    for k in ("auroc", "f1", "fpr"):
        ligne[f"{k}_diff"] = r[f"{k}_diff"]
        ligne[f"{k}_diff_ic_bas"], ligne[f"{k}_diff_ic_haut"] = r[f"{k}_diff_ic_bas"], r[f"{k}_diff_ic_haut"]
    return ligne


def verdicts(t, comp):
    v = lambda m, k, s="source": float(t[(t.methode == m) & (t.seuil == s)][k].iloc[0])
    c = comp.set_index("comparaison")
    out = []
    # P5
    a = {m: v(m, "auroc") for m in ("vanilla", "L2 seule", "L3 seule")}
    f2, f3 = v("L2 seule", "fpr"), v("L3 seule", "fpr")
    out.append({"prediction": "P5",
                "mesure": f"AUROC L2+L3 {a['vanilla']:.3f}, L2 {a['L2 seule']:.3f}, L3 {a['L3 seule']:.3f} ; "
                          f"FPR source L2 {f2:.3f}, L3 {f3:.3f}",
                "confirmee": bool(a["vanilla"] >= max(a["L2 seule"], a["L3 seule"]) and f3 > f2)})
    # P6
    av = {p: v(m, "auroc") for p, m in (("1 %", "vanilla c1"), ("10 %", "vanilla"), ("25 %", "vanilla c25"))}
    gains = {p: c.loc[f"P6 gain B1 a {p}", "auroc_diff"] for p in ("1 %", "10 %", "25 %")}
    ecart = max(av.values()) - min(av.values())
    out.append({"prediction": "P6",
                "mesure": "AUROC vanilla " + ", ".join(f"{p} {x:.3f}" for p, x in av.items())
                          + f" (ecart {ecart:.3f}) ; gain B1 " + ", ".join(f"{p} {x:+.3f}" for p, x in gains.items()),
                "confirmee": bool(ecart < 0.01 and max(gains, key=gains.get) == "1 %" and gains["1 %"] <= 0.01)})
    # P7
    f_v, f_b1 = v("vanilla", "fpr"), v("B1", "fpr")
    baisses = {f: f_v - v(f"B1 {f}", "fpr") for f in FAMILLES}
    fpr_f = {f: v(f"B1 {f}", "fpr") for f in FAMILLES}
    out.append({"prediction": "P7",
                "mesure": f"FPR source vanilla {f_v:.3f}, B1 {f_b1:.3f} ; par famille "
                          + ", ".join(f"{f} {x:.3f}" for f, x in fpr_f.items()),
                "confirmee": bool(max(baisses, key=baisses.get) == "ombrage"
                                  and baisses["ombrage"] >= 0.5 * (f_v - f_b1)
                                  and min(fpr_f.values()) >= 0.10)})
    # P8
    ba, ac = c.loc["P8 B2b - B2a"], c.loc["P8 B2a - B2c"]
    out.append({"prediction": "P8",
                "mesure": f"AUROC B2b - B2a {ba.auroc_diff:+.4f} [{ba.auroc_diff_ic_bas:+.4f} ; {ba.auroc_diff_ic_haut:+.4f}] ; "
                          f"B2a - B2c {ac.auroc_diff:+.4f} [{ac.auroc_diff_ic_bas:+.4f} ; {ac.auroc_diff_ic_haut:+.4f}]",
                "confirmee": bool(ba.auroc_diff_ic_haut >= 0 and ac.auroc_diff_ic_bas > 0)})
    return pd.DataFrame(out)


def main(resultats, categories, graines, n_bootstrap):
    dossier = Path(resultats) / "ablations" / "par_image"
    sortie = Path(resultats) / "ablations" / "i4"
    sortie.mkdir(parents=True, exist_ok=True)
    donnees = {cat: charger(dossier, cat, graines) for cat in categories}
    t = tableau(donnees, n_bootstrap)
    t.to_csv(sortie / "tableau_ablations.csv", index=False)
    comp = [comparer(donnees, f"vanilla{s}", f"B1{s}", "source", n_bootstrap, f"P6 gain B1 a {p}")
            for p, s in (("1 %", " c1"), ("10 %", ""), ("25 %", " c25"))]
    comp += [comparer(donnees, "B2a", "B2b", "B3", n_bootstrap, "P8 B2b - B2a"),
             comparer(donnees, "B2c", "B2a", "B3", n_bootstrap, "P8 B2a - B2c")]
    comp = pd.DataFrame(comp)
    comp.to_csv(sortie / "comparaisons.csv", index=False)
    v = verdicts(t, comp)
    v.to_csv(sortie / "verdicts.csv", index=False)
    graines_vues = sorted(set().union(*[set(d.graine) for d in donnees.values()]))
    json.dump({"categories": categories, "graines": graines_vues, "n_bootstrap": n_bootstrap, "alpha": ALPHA,
               "pli": "B", "severites": TEST}, open(sortie / "parametres.json", "w"), ensure_ascii=False, indent=2)
    return t, comp, v


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--resultats", default="results")
    ap.add_argument("--categories", nargs="+", default=["bottle", "carpet", "hazelnut"])
    ap.add_argument("--graines", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--bootstrap", type=int, default=1000)
    a = ap.parse_args()
    t, comp, v = main(a.resultats, a.categories, a.graines, a.bootstrap)
    pd.set_option("display.width", 220)
    print(v.to_string(index=False))
