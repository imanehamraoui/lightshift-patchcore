# I5 : validation externe sur MVTec AD 2 (images reelles, jamais vues pendant les reglages)
#
# Ce qui est possible sans le serveur officiel : la partie "test_public", qui a ses etiquettes.
# Les parties test_private et test_private_mixed (eclairages changeants) ne sont notees que par
# le serveur de MVTec : elles ne sont pas utilisees ici (repli documente dans le rapport).
#
# Protocole fige AVANT de regarder test_public (protocole-v1) :
#   banque     : 200 images de train/good au plus (tirage graine 0), coreset 10 %
#   seuil      : seuil conforme (alpha = 5 %) sur validation/good
#   methodes   : vanilla et B2b (les memes seuils, sans aucun reglage)
#   regarde UNE seule fois.
import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from commun import distances, passe, sauver_csv
from alignement import stats_source, transformer
from metriques import evaluer, seuil_conforme
from patchcore import coreset_glouton
from banque_invariante import patchs_banque

EXT = ("*.png", "*.jpg", "*.jpeg", "*.tiff", "*.bmp")


def images(dossier):
    return sorted(str(p) for e in EXT for p in Path(dossier).glob(e))


def traiter(racine, cat, resultats, max_banque=200, alpha=0.05):
    base = Path(racine) / cat
    train = images(base / "train" / "good")
    random.Random(0).shuffle(train)
    banque_img = sorted(train[:max_banque])
    valid = images(base / "validation" / "good")
    bonnes, mauvaises = images(base / "test_public" / "good"), images(base / "test_public" / "bad")
    if not (banque_img and valid and bonnes and mauvaises):
        print(f"{cat} : dossiers incomplets, categorie ignoree")
        return None
    t0 = time.time()
    banque = coreset_glouton(patchs_banque(banque_img), 0.1, 0)
    src = stats_source(banque_img)
    test = bonnes + mauvaises
    labels = np.array([0] * len(bonnes) + [1] * len(mauvaises))
    p_test, p_val = passe(test), passe(valid)
    lignes, scores = [], []
    for nom, f in (("vanilla", lambda p: p), ("B2b", lambda p: transformer(p, "b", src))):
        s_test = distances(f(p_test), banque).max(1)
        s_val = distances(f(p_val), banque).max(1)
        seuil = seuil_conforme(s_val, alpha)
        r = evaluer(labels, s_test, seuil, alpha)
        lignes.append({"categorie": cat, "methode": nom, "images_banque": len(banque_img),
                       "images_validation": len(valid), "test_normales": len(bonnes),
                       "test_defauts": len(mauvaises), "seuil": seuil, **r,
                       "defauts_manques": int(((s_test <= seuil) & (labels == 1)).sum())})
        scores += [(cat, nom, Path(c).name, int(l), float(v)) for c, l, v in zip(test, labels, s_test)]
    print(f"{cat} : termine en {(time.time() - t0) / 60:.1f} min")
    sauver_csv(pd.DataFrame(scores, columns=["categorie", "methode", "image", "label", "score"]),
               Path(resultats) / "mvtec_ad2" / f"scores_{cat}.csv.gz")
    return lignes


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--donnees", default="data/MVTecAD2")
    ap.add_argument("--resultats", default="results")
    ap.add_argument("--categories", nargs="*", default=None)
    args = ap.parse_args()
    cats = args.categories or sorted(p.name for p in Path(args.donnees).iterdir() if p.is_dir())
    tout = []
    for cat in cats:
        tout += traiter(args.donnees, cat, args.resultats) or []
    df = pd.DataFrame(tout)
    sauver_csv(df, Path(args.resultats) / "mvtec_ad2" / "resultats.csv")
    print(df.round(3).to_string(index=False))
