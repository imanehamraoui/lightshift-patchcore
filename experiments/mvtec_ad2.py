# I5 : validation externe sur MVTec AD 2 (vrais changements d'eclairage, images jamais vues pendant
# les reglages). Repris du brouillon de Maroua (branche s9/protocole-v1), complete par Imane :
# resultats par eclairage, figure, image entiere redimensionnee.
#
# Partie notee ici : "test_public". D'apres la page de telechargement de MVTec, elle contient des
# images de CHAQUE eclairage avec leurs masques ; l'eclairage est dans le nom du fichier
# (regular, overexposed, underexposed, shift_1, shift_2, ...). Les parties test_private et
# test_private_mixed ne sont notees que par le serveur officiel (2 soumissions au plus, plus tard).
#
# Protocole fige AVANT de regarder test_public (protocole-v1, HYPOTHESES.md) :
#   banque     : 200 images de train/good au plus (tirage graine 0), coreset 10 %
#   seuil      : seuil conforme (alpha = 5 %) sur validation/good (eclairage normal)
#   methodes   : vanilla et B2b (B2b n'a besoin d'aucune image en plus : stats de l'image elle-meme)
#   regarde UNE seule fois ; aucun reglage.
# Pretraitement (decide avant le calcul, ecrit dans JOURNAL.md) : les images d'AD 2 ne sont pas
# carrees ; au lieu de Resize(256) + CenterCrop(224), qui couperait une grande partie de l'objet,
# l'image ENTIERE est redimensionnee en 224 x 224, pour la banque, la validation et le test.
import argparse
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

RACINE_DEPOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE_DEPOT / "src"))
sys.path.insert(0, str(RACINE_DEPOT / "experiments"))

EXT = ("*.png", "*.jpg", "*.jpeg", "*.tiff", "*.bmp")
ALPHA = 0.05
MOTIF = re.compile(r"(regular|overexposed|underexposed|shift_\d+)")


def eclairage(nom):
    """Eclairage d'une image de test_public d'apres son nom (ex. 000_overexposed.png)."""
    m = MOTIF.search(Path(nom).stem)
    return m.group(1) if m else "inconnu"


def images(dossier):
    return sorted(str(p) for e in EXT for p in Path(dossier).glob(e))


def image_entiere():
    """Toute l'image en 224 x 224 (pas de recadrage) : modifie la transformation partagee par tous les modules."""
    from torchvision import transforms as T
    import features
    features.tf.transforms[0] = T.Resize((224, 224))
    features.tf.transforms[1] = T.CenterCrop(224)          # sans effet sur une image deja en 224 x 224


def lister(racine, cat, max_banque=200):
    base = Path(racine) / cat
    train = images(base / "train" / "good")
    random.Random(0).shuffle(train)
    return {"banque": sorted(train[:max_banque]),
            "validation": images(base / "validation" / "good"),
            "test_good": images(base / "test_public" / "good"),
            "test_bad": images(base / "test_public" / "bad")}


def metriques(labels, scores, seuil):
    from metriques import evaluer
    if len(set(labels)) < 2:
        pred = scores > seuil
        return {"auroc": np.nan, "fpr": float(pred[labels == 0].mean()) if (labels == 0).any() else np.nan,
                "rappel": float(pred[labels == 1].mean()) if (labels == 1).any() else np.nan}
    r = evaluer(labels, scores, seuil, ALPHA)
    return {"auroc": r["auroc"], "f1": r["f1_seuil_source"], "fpr": r["fpr"], "rappel": r["rappel"],
            "f1_oracle": r["f1_oracle"]}


def traiter(racine, cat, resultats):
    import torch
    from commun import distances, passe, relatif, sauver_csv
    from alignement import stats_source, transformer
    from metriques import seuil_conforme
    from patchcore import coreset_glouton
    from banque_invariante import patchs_banque

    L = lister(racine, cat)
    assert all(L.values()), f"{cat} : dossiers incomplets " + str({k: len(v) for k, v in L.items()})
    t0 = time.time()
    banque = coreset_glouton(patchs_banque(L["banque"]), 0.1, 0)
    src = stats_source(L["banque"])
    test = L["test_good"] + L["test_bad"]
    labels = np.array([0] * len(L["test_good"]) + [1] * len(L["test_bad"]))
    ecl = np.array([eclairage(c) for c in test])
    p_test, p_val = passe(test), passe(L["validation"])

    scores, lignes = [], []
    for nom, f in (("vanilla", lambda p: p), ("B2b", lambda p: transformer(p, "b", src))):
        s_val = distances(f(p_val), banque).max(1)
        s_test = distances(f(p_test), banque).max(1)
        seuil = seuil_conforme(s_val, ALPHA)
        for c, v in zip(L["validation"], s_val):
            scores.append((cat, nom, "validation", relatif(c, racine), "regular", 0, float(v)))
        for c, e, l, v in zip(test, ecl, labels, s_test):
            scores.append((cat, nom, "test_public", relatif(c, racine), e, int(l), float(v)))
        groupes = [("tous", np.ones(len(test), bool))] + [(e, ecl == e) for e in sorted(set(ecl))]
        for g, m in groupes:
            lignes.append({"categorie": cat, "methode": nom, "eclairage": g, "normales": int((labels[m] == 0).sum()),
                           "defauts": int((labels[m] == 1).sum()), "seuil": seuil,
                           **metriques(labels[m], s_test[m], seuil)})
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    duree = (time.time() - t0) / 60
    print(f"{cat} : {len(L['banque'])} images de banque, {len(banque)} patchs, {len(L['validation'])} de validation, "
          f"{len(test)} de test ; termine en {duree:.1f} min", flush=True)
    d = pd.DataFrame(scores, columns=["categorie", "methode", "ensemble", "image", "eclairage", "label", "score"])
    sauver_csv(d, Path(resultats) / "mvtec_ad2" / f"scores_{cat}.csv.gz")
    return pd.DataFrame(lignes), d, duree


def figure(d, res, racine, fichier):
    """Une meme scene avec defaut sous chaque eclairage, scores vanilla et B2b contre leur seuil."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    t = d[(d.ensemble == "test_public") & (d.label == 1)].copy()
    t["scene"] = t.image.map(lambda c: Path(c).stem.split("_")[0])
    n_ecl = t[t.methode == "vanilla"].groupby("scene").eclairage.nunique()
    scene = n_ecl.idxmax()
    v = t[t.scene == scene].pivot_table(index=["image", "eclairage"], columns="methode", values="score").reset_index()
    v = v.sort_values("eclairage", key=lambda s: s.map(lambda e: (e != "regular", e)))
    seuils = res[res.eclairage == "tous"].set_index("methode").seuil
    fig, axes = plt.subplots(1, len(v), figsize=(3.3 * len(v), 3.8), squeeze=False)
    for ax, (_, r) in zip(axes[0], v.iterrows()):
        im = Image.open(Path(racine) / r.image).convert("RGB")
        im.thumbnail((480, 360))
        ax.imshow(im)
        ax.axis("off")
        etat = lambda m: "détecté" if r[m] > seuils[m] else "manqué"
        ax.set_title(f"{r.eclairage}\nvanilla {r['vanilla']:.2f} ({etat('vanilla')})\nB2b {r['B2b']:.2f} ({etat('B2b')})",
                     fontsize=8)
    cat = d.categorie.iloc[0]
    fig.suptitle(f"MVTec AD 2, {cat}, scène {scene} avec défaut : seuils vanilla {seuils['vanilla']:.2f}, "
                 f"B2b {seuils['B2b']:.2f} (validation/good, α = 5 %)", fontsize=9)
    fig.tight_layout()
    fig.savefig(fichier, dpi=110)
    plt.close(fig)


def main(racine, categories, resultats, faire_figure=True):
    image_entiere()
    sortie = Path(resultats) / "mvtec_ad2"
    sortie.mkdir(parents=True, exist_ok=True)
    tout, durees = [], {}
    for cat in categories:
        res, d, duree = traiter(racine, cat, resultats)
        tout.append(res)
        durees[cat] = duree
        if faire_figure:
            figure(d, res, racine, sortie / f"figure_{cat}.png")
    res = pd.concat(tout, ignore_index=True)
    res.to_csv(sortie / "resultats.csv", index=False)
    # P14 (premiere partie) : AUROC image de vanilla sur test_public < 0,90
    v = res[(res.methode == "vanilla") & (res.eclairage == "tous")]
    p14 = pd.DataFrame([{"prediction": "P14 (test_public)", "enonce": "AUROC image de vanilla sur test_public < 0,90",
                         "mesure": "; ".join(f"{r.categorie} {r.auroc:.3f}" for r in v.itertuples())
                         + f" ; moyenne {v.auroc.mean():.3f}",
                         "confirmee": bool(v.auroc.mean() < 0.90)}])
    p14.to_csv(sortie / "verdict_P14_test_public.csv", index=False)
    pd.Series(durees, name="minutes").to_csv(sortie / "durees.csv")
    return res, p14


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--donnees", default="data/MVTecAD2")
    ap.add_argument("--resultats", default="results")
    ap.add_argument("--categories", nargs="+", default=["fruit_jelly", "sheet_metal"])
    a = ap.parse_args()
    res, p14 = main(a.donnees, a.categories, a.resultats)
    print(res.round(3).to_string(index=False))
    print(p14.to_string(index=False))
