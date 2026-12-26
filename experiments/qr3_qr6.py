# I6 : QR3 (role de chaque brique, eclairage par eclairage), QR6 (flou, perspective, verdict P10),
# analyse des echecs (images manquees, fausses alarmes, seuils B3 par graine) et cas carpet.
#
# Entree : results/par_image/{cat}_graine{g}.csv.gz (I1), manifestes de protocole-v1.
# Memes regles que I2 (experiments/tableau_principal.py) : pli B, severites 1, 3, 5, 3 graines,
# seuil source = seuil conforme sur calib_b3 sans decalage, B3 = seuil conforme sous l'eclairage teste,
# IC 95 % par bootstrap apparie par image. Aucun choix de methode n'est fait ici.
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RACINE_DEPOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE_DEPOT / "src"))
sys.path.insert(0, str(RACINE_DEPOT / "experiments"))
from decalages import AUTRES, SEVERITES                                  # noqa: E402
from metriques import seuil_conforme                                     # noqa: E402
from statistiques import bootstrap_apparie                               # noqa: E402
from tableau_principal import ALPHA, CONFIGS, METRIQUES, charger          # noqa: E402

TEST = [1, 3, 5]
ECLAIRAGES = list(SEVERITES)
NON_PHOTO = list(AUTRES)


def construire(d, config, types, pli="B", severites=TEST):
    """Comme tableau_principal.construire, mais pour une liste de decalages choisie.
    Renvoie aussi, pour chaque ligne K, (graine, decalage, severite)."""
    methode, seuil = CONFIGS[config]
    dm = d[d.methode == methode]
    test_ref = dm[(dm.ensemble == "test") & (dm.decalage == "reference") & (dm.graine == dm.graine.min())]
    images = sorted(test_ref[test_ref.pli == pli].image)
    labels = test_ref.set_index("image").loc[images, "label"].to_numpy()
    preds, scores, lignes = [], [], []
    for g, dg in dm.groupby("graine"):
        s_source = seuil_conforme(dg[(dg.ensemble == "calib_b3") & (dg.decalage == "reference")].score, ALPHA)
        grille = dg[dg.decalage.isin(types) & dg.severite.isin(severites)]
        for (t, niv), dc in grille.groupby(["decalage", "severite"]):
            s = s_source if seuil == "source" else seuil_conforme(dc[dc.ensemble == "calib_b3"].score, ALPHA)
            sc = dc[dc.ensemble == "test"].set_index("image").loc[images, "score"].to_numpy()
            scores.append(sc)
            preds.append((sc > s).astype(int))
            lignes.append((g, t, niv))
    return {"labels": labels, "pred": np.array(preds), "score": np.array(scores),
            "images": images, "lignes": lignes}


def _sans_meta(c):
    return {k: c[k] for k in ("labels", "pred", "score")}


def tableau_types(donnees, groupes, n_bootstrap):
    """Une ligne par (groupe de decalages, configuration), moyenne des categories, IC 95 %."""
    out = []
    for nom, types in groupes.items():
        for c in CONFIGS:
            cfg = {cat: _sans_meta(construire(d, c, types)) for cat, d in donnees.items()}
            r = bootstrap_apparie(cfg, n_bootstrap=n_bootstrap)
            ligne = {"decalage": nom, "configuration": c}
            for m in METRIQUES:
                ligne[m], ligne[f"{m}_ic_bas"], ligne[f"{m}_ic_haut"] = r[f"{m}_a"], r[f"{m}_a_ic_bas"], r[f"{m}_a_ic_haut"]
            out.append(ligne)
    return pd.DataFrame(out)


def verdict_p10(qr6, par_cat_qr6):
    """P10 : sous flou et perspective, B2b n'ameliore pas l'AUROC (|ecart| <= 0,5 point) ;
    pour B2b + B3, en moyenne sur les 3 categories, le FPR reste <= 10 %."""
    lignes = []
    for t in NON_PHOTO:
        q = qr6[qr6.decalage == t].set_index("configuration")
        ecart = q.loc["B2b", "auroc"] - q.loc["vanilla", "auroc"]
        fpr = q.loc["B2b + B3", "fpr"]
        lignes.append({"decalage": t, "auroc_vanilla": q.loc["vanilla", "auroc"], "auroc_B2b": q.loc["B2b", "auroc"],
                       "ecart_auroc": ecart, "fpr_B2b_B3": fpr, "fpr_B2b_B3_ic_haut": q.loc["B2b + B3", "fpr_ic_haut"],
                       "auroc_ok": abs(ecart) <= 0.005, "fpr_ok": fpr <= 0.10})
    v = pd.DataFrame(lignes)
    confirmee = bool(v.auroc_ok.all() and v.fpr_ok.all())
    return v, confirmee


def echecs_par_image(d, cat, config="B2b + B3", types=ECLAIRAGES):
    """Pour chaque image du pli B : part des conditions (graines x eclairages x severites) ou elle est
    mal classee (defaut manque ou normale rejetee), et la condition ou elle echoue le plus."""
    c = construire(d, config, types)
    lab = c["labels"]
    err = np.where(lab[None, :] == 1, c["pred"] == 0, c["pred"] == 1)        # [K, N]
    meta = pd.DataFrame(c["lignes"], columns=["graine", "decalage", "severite"])
    types_img = d[(d.ensemble == "test") & (d.decalage == "reference")].drop_duplicates("image") \
        .set_index("image")["type_defaut"]
    out = []
    for j, img in enumerate(c["images"]):
        e = err[:, j]
        pire = meta[e].groupby("decalage").size()
        out.append({"categorie": cat, "image": img, "label": int(lab[j]), "type_defaut": types_img.get(img, ""),
                    "taux_erreur": float(e.mean()), "conditions": int(len(e)),
                    "erreurs_graine": "/".join(str(int(e[meta.graine.to_numpy() == g].sum())) for g in sorted(meta.graine.unique())),
                    "pire_decalage": pire.idxmax() if len(pire) else ""})
    return pd.DataFrame(out)


def seuils_b3(d, cat, methode="B2b"):
    """Seuil B3 sans decalage par graine, et l'image de calibration qui le fixe."""
    out = []
    for g, dg in d[(d.methode == methode) & (d.ensemble == "calib_b3") & (d.decalage == "reference")].groupby("graine"):
        s = dg.sort_values("score", ascending=False)
        seuil = seuil_conforme(s.score, ALPHA)
        fixe = s[s.score == seuil].image.iloc[0] if np.isfinite(seuil) else ""
        out.append({"categorie": cat, "graine": g, "methode": methode, "n_calib_b3": len(s),
                    "seuil": seuil, "mediane": s.score.median(), "rapport_seuil_mediane": seuil / s.score.median(),
                    "image_qui_fixe_le_seuil": fixe, "seuil_est_le_maximum": bool(seuil == s.score.max())})
    return pd.DataFrame(out)


def rappel_par_type(d, cat, configs=("vanilla + B3", "B2b + B3")):
    """Rappel par type de defaut (pli B, eclairages, 3 graines) : quels defauts sont manques ?"""
    out = []
    for cfg in configs:
        c = construire(d, cfg, ECLAIRAGES)
        types_img = d[(d.ensemble == "test") & (d.decalage == "reference")].drop_duplicates("image") \
            .set_index("image").loc[c["images"], "type_defaut"].to_numpy()
        for t in sorted(set(types_img[c["labels"] == 1])):
            m = types_img == t
            out.append({"categorie": cat, "configuration": cfg, "type_defaut": t, "images": int(m.sum()),
                        "rappel": float(c["pred"][:, m].mean())})
        m0 = c["labels"] == 0
        out.append({"categorie": cat, "configuration": cfg, "type_defaut": "good (taux de fausses alarmes)",
                    "images": int(m0.sum()), "rappel": float(c["pred"][:, m0].mean())})
    return pd.DataFrame(out)


def fpr_par_eclairage(d, cat, configs=("vanilla", "vanilla + B3", "B2b + B3")):
    out = []
    for cfg in configs:
        c = construire(d, cfg, ECLAIRAGES)
        meta = pd.DataFrame(c["lignes"], columns=["graine", "decalage", "severite"])
        m0 = c["labels"] == 0
        for (t, niv), idx in meta.groupby(["decalage", "severite"]).groups.items():
            out.append({"categorie": cat, "configuration": cfg, "decalage": t, "severite": niv,
                        "fpr": float(c["pred"][list(idx)][:, m0].mean())})
    return pd.DataFrame(out)


def planche(echecs, racine, fichier, n_defauts=8, n_normales=4):
    """Planche des echecs : defauts les plus souvent manques et normales les plus souvent rejetees
    par B2b + B3, avec le contour du masque de verite terrain."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    choix = pd.concat([echecs[echecs.label == 1].nlargest(n_defauts, "taux_erreur"),
                       echecs[echecs.label == 0].nlargest(n_normales, "taux_erreur")])
    choix = choix[choix.taux_erreur > 0]
    if choix.empty:
        return 0
    ncol = 4
    nlig = int(np.ceil(len(choix) / ncol))
    fig, axes = plt.subplots(nlig, ncol, figsize=(3.2 * ncol, 4.1 * nlig), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, r) in zip(axes.ravel(), choix.iterrows()):
        chemin = Path(racine) / r.image
        ax.imshow(Image.open(chemin).convert("RGB").resize((256, 256)))
        p = Path(r.image)
        masque = Path(racine) / r.categorie / "ground_truth" / p.parent.name / f"{p.stem}_mask.png"
        if r.label == 1 and masque.exists():
            ax.contour(np.array(Image.open(masque).convert("L").resize((256, 256))) > 0, colors="red", linewidths=1)
        quoi = "défaut manqué" if r.label == 1 else "normale rejetée"
        ax.set_title(f"{r.categorie} / {r.type_defaut} {p.stem}\n{quoi} : {r.taux_erreur:.0%} des conditions\n"
                     f"(surtout {r.pire_decalage})", fontsize=8)
    fig.suptitle("B2b + B3, pli B, sévérités 1, 3, 5, 3 graines : images le plus souvent mal classées", fontsize=10)
    fig.tight_layout()
    fig.savefig(fichier, dpi=120)
    plt.close(fig)
    return len(choix)


def main(resultats, categories, graines, sortie, n_bootstrap, racine=None):
    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    donnees = {cat: charger(resultats, cat, graines) for cat in categories}

    # QR3 : chaque eclairage separement, puis tous ensemble (doit redonner le tableau principal de I2)
    groupes = {t: [t] for t in ECLAIRAGES}
    groupes["tous les eclairages"] = ECLAIRAGES
    qr3 = tableau_types(donnees, groupes, n_bootstrap)
    qr3.to_csv(sortie / "qr3_par_eclairage.csv", index=False)

    # QR6 : flou et perspective (non photometriques), moyenne des categories et par categorie
    qr6 = tableau_types(donnees, {t: [t] for t in NON_PHOTO}, n_bootstrap)
    qr6.to_csv(sortie / "qr6.csv", index=False)
    par_cat_qr6 = pd.concat([tableau_types({cat: d}, {t: [t] for t in NON_PHOTO}, n_bootstrap).assign(categorie=cat)
                             for cat, d in donnees.items()], ignore_index=True)
    par_cat_qr6.to_csv(sortie / "qr6_par_categorie.csv", index=False)
    v10, p10 = verdict_p10(qr6, par_cat_qr6)
    v10.to_csv(sortie / "verdict_P10.csv", index=False)

    # Echecs : par image (B2b + B3), seuils B3 par graine, rappel par type, FPR par eclairage
    echecs = pd.concat([echecs_par_image(d, cat) for cat, d in donnees.items()], ignore_index=True)
    echecs.sort_values(["label", "taux_erreur"], ascending=[False, False]).to_csv(sortie / "echecs_par_image.csv", index=False)
    s3 = pd.concat([seuils_b3(d, cat, m) for cat, d in donnees.items() for m in ("vanilla", "B2b")], ignore_index=True)
    s3.to_csv(sortie / "seuils_b3_par_graine.csv", index=False)
    rpt = pd.concat([rappel_par_type(d, cat) for cat, d in donnees.items()], ignore_index=True)
    rpt.to_csv(sortie / "rappel_par_type.csv", index=False)
    fpe = pd.concat([fpr_par_eclairage(d, cat) for cat, d in donnees.items()], ignore_index=True)
    fpe.to_csv(sortie / "fpr_par_eclairage.csv", index=False)

    n_planche = planche(echecs, racine, sortie / "planche_echecs.png") if racine else 0
    info = {"categories": categories, "graines": graines, "n_bootstrap": n_bootstrap, "alpha": ALPHA,
            "pli": "B", "severites": TEST, "P10_confirmee": p10, "images_planche": n_planche}
    json.dump(info, open(sortie / "parametres.json", "w"), ensure_ascii=False, indent=2)
    return qr3, qr6, v10, p10, echecs, s3, rpt, fpe


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--resultats", default="results")
    ap.add_argument("--categories", nargs="+", default=["bottle", "carpet", "hazelnut"])
    ap.add_argument("--graines", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--sortie", default="results/qr3_qr6")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--racine", default=None, help="dossier des images MVTec AD (pour la planche des echecs)")
    a = ap.parse_args()
    _, _, v10, p10, *_ = main(a.resultats, a.categories, a.graines, a.sortie, a.bootstrap, a.racine)
    print(v10.round(4).to_string(index=False))
    print("P10 :", "confirmee" if p10 else "refutee")
