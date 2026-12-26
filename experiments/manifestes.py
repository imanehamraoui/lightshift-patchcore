# I0 : manifestes de partition (protocole-v1)
# Pour chaque categorie et chaque graine, le role de chaque image est ecrit dans un CSV :
#   banque    : images normales de la banque memoire (80 % de train/good)
#   calib_b2  : premiere moitie de la calibration (statistiques cibles de B2a/B2c)
#   calib_b3  : seconde moitie de la calibration (seuil conforme B3 et seuil source)
#   test      : dossier test de MVTec AD (evaluation uniquement), avec le pli A ou B
# Toutes les experiences de la semaine 9 a la fin lisent ces fichiers : personne ne
# refait un decoupage a la main.
import argparse

import numpy as np
import pandas as pd

from commun import CATEGORIES, GRAINES, lister_test_detail, relatif, sauver_csv
from patchcore import decouper


def manifeste(racine, cat, graine):
    calib, pour_banque = decouper(racine, cat, ratio_calib=0.2, graine=graine)
    moitie = len(calib) // 2
    lignes = [(c, "banque", 0, "good", "") for c in pour_banque]
    lignes += [(c, "calib_b2", 0, "good", "") for c in calib[:moitie]]
    lignes += [(c, "calib_b3", 0, "good", "") for c in calib[moitie:]]

    # plis A/B du test : moitie de chaque type de defaut, tiree avec une graine fixe (0)
    chemins, labels, types = lister_test_detail(racine, cat)
    rng = np.random.default_rng(0)
    pli = {}
    for t in sorted(set(types)):
        idx = [i for i, x in enumerate(types) if x == t]
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            pli[i] = "A" if j < (len(idx) + 1) // 2 else "B"
    lignes += [(c, "test", int(l), t, pli[i]) for i, (c, l, t) in enumerate(zip(chemins, labels, types))]

    df = pd.DataFrame(lignes, columns=["image", "role", "label", "type_defaut", "pli"])
    df["image"] = [relatif(c, racine) for c in df["image"]]
    df.insert(0, "graine", graine)
    df.insert(0, "categorie", cat)

    # verifications anti-fuite
    for a in ["banque", "calib_b2", "calib_b3", "test"]:
        for b in ["banque", "calib_b2", "calib_b3", "test"]:
            if a < b:
                commun = set(df.image[df.role == a]) & set(df.image[df.role == b])
                assert not commun, f"{cat} graine {graine} : image commune {a} / {b}"
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--donnees", default="data/MVTecAD")
    ap.add_argument("--resultats", default="results")
    args = ap.parse_args()
    resume = []
    for cat in CATEGORIES:
        for g in GRAINES:
            df = manifeste(args.donnees, cat, g)
            sauver_csv(df, f"{args.resultats}/manifestes/{cat}_graine{g}.csv")
            resume.append({"categorie": cat, "graine": g,
                           **df.role.value_counts().to_dict()})
    print(pd.DataFrame(resume).to_string(index=False))
