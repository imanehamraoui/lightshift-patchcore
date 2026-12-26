# I1 : grille principale, 3 graines, scores PAR IMAGE (base de I2, I6 et de l'alerte M3)
#
# Ecrit par Maroua (branche s9/protocole-v1), repris par Imane. Changements pour I1 :
#   - plus de cartes ni d'AU-PRO (M10, calcule par Maroua avec Detecteur) ;
#   - plus de B2a avec k images (courbe en n, M11, Maroua) ;
#   - statistiques de layer3 gardees pour la graine 0 (alerte de derive, M3, Imane).
#
# Pour chaque categorie et chaque graine (decoupage, coreset et tirage de B1) :
#   - banque vanilla (coreset 10 %) et banque B1 de meme taille (budget egal)
#   - pour chaque condition (reference, 5 eclairages x 5 severites, flou et perspective 1, 3, 5) :
#     score de chaque image du test et de calib_b3, pour vanilla, B2b, B1 et B1+B2b
# Les seuils (source et B3) et toutes les metriques sont calcules ensuite (I2), a partir de ces
# scores : un chiffre du rapport = un CSV.
#
# Reprise automatique : une (categorie, graine) deja faite est sautee.
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from commun import (CATEGORIES, CONDITIONS, GRAINES, distances, lire_manifeste, nom_condition,
                    passe, relatif, sauver_csv)
from alignement import stats_source, transformer
from banque_invariante import coreset, patchs_banque, tirer_decalages
from patchcore import coreset_glouton


def traiter(racine, cat, graine, resultats, cache):
    sortie = Path(resultats) / "par_image" / f"{cat}_graine{graine}.csv.gz"
    if sortie.exists():
        print(f"{cat} graine {graine} : deja fait")
        return
    t0 = time.time()
    roles, labels, types = lire_manifeste(resultats, cat, graine, racine)
    test, b2, b3, banque_img = roles["test"], roles["calib_b2"], roles["calib_b3"], roles["banque"]
    assert not (set(test) | set(b3)) & set(banque_img), "fuite : une image de test ou de calib_b3 est dans la banque"

    # --- banques (meme budget memoire pour vanilla et B1) ---
    x = patchs_banque(banque_img)
    banque_v = coreset_glouton(x, 0.1, graine)
    x_aug = patchs_banque(banque_img, tirer_decalages(banque_img, graine=graine))
    banque_b1 = coreset(torch.cat([x, x_aug]), len(banque_v), graine=graine)
    del x, x_aug
    src = stats_source(banque_img)
    t_banques = time.time() - t0
    print(f"{cat} graine {graine} : banques pretes ({len(banque_v)} patchs, {t_banques:.0f} s)")

    lignes, l3 = [], {}
    for t, niv in CONDITIONS:
        cond = nom_condition(t, niv)
        if graine == 0:                     # statistiques de layer3 pour l'alerte de derive (M3)
            p_test, m_t, m2_t = passe(test, t, niv, stats_layer3=True)
            p_b3, m_3, m2_3 = passe(b3, t, niv, stats_layer3=True)
            _, m_2, m2_2 = passe(b2, t, niv, stats_layer3=True)
            l3[f"test|{cond}"] = np.stack([m_t, m2_t])
            l3[f"calib_b3|{cond}"] = np.stack([m_3, m2_3])
            l3[f"calib_b2|{cond}"] = np.stack([m_2, m2_2])
        else:
            p_test, p_b3 = passe(test, t, niv), passe(b3, t, niv)

        methodes = {"vanilla": (banque_v, lambda p: p),
                    "B2b": (banque_v, lambda p: transformer(p, "b", src)),
                    "B1": (banque_b1, lambda p: p),
                    "B1+B2b": (banque_b1, lambda p: transformer(p, "b", src))}
        for nom, (banque, f) in methodes.items():
            for ens, chemins, p in (("test", test, p_test), ("calib_b3", b3, p_b3)):
                d = distances(f(p), banque)
                for i, c in enumerate(chemins):
                    lignes.append((ens, relatif(c, racine), t, niv, nom, float(d[i].max())))
        del p_test, p_b3
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"  {cat} graine {graine} : {cond} fait", flush=True)

    df = pd.DataFrame(lignes, columns=["ensemble", "image", "decalage", "severite", "methode", "score"])
    lab = dict(zip([relatif(c, racine) for c in test], labels))
    typ = dict(zip([relatif(c, racine) for c in test], types))
    df["label"] = df.image.map(lab).fillna(0).astype(int)
    df["type_defaut"] = df.image.map(typ).fillna("good")
    df.insert(0, "graine", graine)
    df.insert(0, "categorie", cat)

    Path(cache).mkdir(parents=True, exist_ok=True)
    if graine == 0:
        _, m_s, m2_s = passe(banque_img, stats_layer3=True)
        l3["banque|reference|0"] = np.stack([m_s, m2_s])
        np.savez_compressed(Path(cache) / f"layer3_{cat}.npz", **l3)
    sauver_csv(df, sortie)                       # ecrit en dernier : marque la fin du travail
    duree = time.time() - t0
    with open(Path(resultats) / "par_image" / "durees.jsonl", "a") as fichier:
        fichier.write(json.dumps({"categorie": cat, "graine": graine, "banques_s": round(t_banques, 1),
                                  "total_s": round(duree, 1), "patchs_banque": len(banque_v)}) + "\n")
    print(f"{cat} graine {graine} : termine en {duree / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--donnees", default="data/MVTecAD")
    ap.add_argument("--resultats", default="results")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--categories", nargs="+", default=CATEGORIES)
    ap.add_argument("--graines", nargs="+", type=int, default=GRAINES)
    args = ap.parse_args()
    for g in args.graines:                  # graine 0 d'abord : resultats utiles plus tot
        for cat in args.categories:
            traiter(args.donnees, cat, g, args.resultats, args.cache)
