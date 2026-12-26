# I1 + I2 + M10 + M11 + M3 + QR6 : grille principale, 3 graines, scores PAR IMAGE
#
# Pour chaque categorie et chaque graine (decoupage, coreset et tirage de B1) :
#   - banque vanilla (coreset 10 %) et banque B1 de meme taille (budget egal)
#   - pour chaque eclairage de la grille : score de chaque image du test et de calib_b3,
#     pour vanilla, B2b, B1, B1+B2b et B2a avec k images cibles (courbe en n)
#   - cartes d'anomalie -> resumes pour l'AU-PRO et l'AUROC pixel (conditions de protocole-v1)
#   - graine 0 : statistiques de layer3 par image (alerte de derive, M3)
# Les seuils (source et B3) et toutes les metriques sont calcules ensuite, a partir de ces
# scores, par tableau_principal.py : un chiffre du rapport = un CSV.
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

from commun import (CATEGORIES, CONDITIONS, CONDITIONS_PIXEL, GRAINES, NIVEAUX_TEST,
                    distances, lire_manifeste, nom_condition, passe, relatif, sauver_csv)
from alignement import stats_globales, stats_source, transformer, aligner
from banque_invariante import coreset, patchs_banque, tirer_decalages
from metriques_pixel import (bornes_histogramme, carte_agrandie, masque_de, resume_image,
                             seuils_communs, au_pro, auroc_pixel)
from patchcore import coreset_glouton

K_B2A = [1, 5, 10]        # + k = toutes les images de calib_b2 (ajoute automatiquement)


def b2a(p, p_cible, src):
    mu_c, sd_c = stats_globales(p_cible)
    return aligner(p, mu_c, sd_c, src["mu"], src["sd"])


def traiter(racine, cat, graine, resultats, cache):
    sortie = Path(resultats) / "par_image" / f"{cat}_graine{graine}.csv.gz"
    if sortie.exists():
        print(f"{cat} graine {graine} : deja fait")
        return
    t0 = time.time()
    roles, labels, types = lire_manifeste(resultats, cat, graine, racine)
    test, b2, b3, banque_img = roles["test"], roles["calib_b2"], roles["calib_b3"], roles["banque"]

    # --- banques (meme budget memoire pour vanilla et B1) ---
    x = patchs_banque(banque_img)
    banque_v = coreset_glouton(x, 0.1, graine)
    x_aug = patchs_banque(banque_img, tirer_decalages(banque_img, graine=graine))
    banque_b1 = coreset(torch.cat([x, x_aug]), len(banque_v), graine=graine)
    del x, x_aug
    src = stats_source(banque_img)
    t_banques = time.time() - t0
    print(f"{cat} graine {graine} : banques pretes ({len(banque_v)} patchs, {t_banques:.0f} s)")

    ks = sorted(set([k for k in K_B2A if k < len(b2)] + [len(b2)]))
    masques = [masque_de(c) for c in test]
    lignes, pixels, resumes_npz = [], [], {}
    l3 = {}

    for t, niv in CONDITIONS:
        cond = nom_condition(t, niv)
        stats3 = graine == 0
        if stats3:
            p_test, m_t, m2_t = passe(test, t, niv, stats_layer3=True)
            p_b3, m_3, m2_3 = passe(b3, t, niv, stats_layer3=True)
            p_b2, m_2, m2_2 = passe(b2, t, niv, stats_layer3=True)
            l3[f"test|{cond}"] = np.stack([m_t, m2_t])
            l3[f"calib_b3|{cond}"] = np.stack([m_3, m2_3])
            l3[f"calib_b2|{cond}"] = np.stack([m_2, m2_2])
        else:
            p_test, p_b3, p_b2 = passe(test, t, niv), passe(b3, t, niv), passe(b2, t, niv)

        methodes = {"vanilla": (banque_v, lambda p: p),
                    "B2b": (banque_v, lambda p: transformer(p, "b", src)),
                    "B1": (banque_b1, lambda p: p),
                    "B1+B2b": (banque_b1, lambda p: transformer(p, "b", src))}
        if t in ("reference",) or niv in NIVEAUX_TEST:
            for k in ks:
                methodes[f"B2a k={k}"] = (banque_v, lambda p, k=k: b2a(p, p_b2[:k], src))

        for nom, (banque, f) in methodes.items():
            d_test = distances(f(p_test), banque)
            d_b3 = distances(f(p_b3), banque)
            for ens, chemins, d in (("test", test, d_test), ("calib_b3", b3, d_b3)):
                for i, c in enumerate(chemins):
                    lignes.append((ens, relatif(c, racine), t, niv, nom, float(d[i].max())))

            # cartes -> AU-PRO et AUROC pixel (vanilla, B2b, B1+B2b ; conditions fixees)
            if (t, niv) in CONDITIONS_PIXEL and nom in ("vanilla", "B2b", "B1+B2b"):
                h = int(round(d_test.shape[1] ** 0.5))
                cartes = [carte_agrandie(d.reshape(h, h)) for d in d_test]
                seuils = seuils_communs(cartes, masques)
                bornes = bornes_histogramme(cartes)
                res = [resume_image(c, m, seuils, bornes) for c, m in zip(cartes, masques)]
                pixels.append({"categorie": cat, "graine": graine, "decalage": t, "severite": niv,
                               "methode": nom, "au_pro": au_pro(res), "auroc_pixel": auroc_pixel(res)})
                cle = f"{t}|{niv}|{nom}"
                resumes_npz[cle + "|fp"] = np.stack([r["fp"] for r in res])
                resumes_npz[cle + "|n"] = np.array([r["n_normaux"] for r in res])
                resumes_npz[cle + "|hn"] = np.stack([r["h_normal"] for r in res])
                resumes_npz[cle + "|hd"] = np.stack([r["h_defaut"] for r in res])
                regions = [r["regions"] for r in res]
                resumes_npz[cle + "|reg"] = (np.concatenate(regions) if any(len(r) for r in regions)
                                             else np.zeros((0, len(seuils))))
                resumes_npz[cle + "|reg_image"] = np.concatenate(
                    [np.full(len(r), i) for i, r in enumerate(regions)]).astype(int)
        del p_test, p_b3, p_b2
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df = pd.DataFrame(lignes, columns=["ensemble", "image", "decalage", "severite", "methode", "score"])
    lab = dict(zip([relatif(c, racine) for c in test], labels))
    typ = dict(zip([relatif(c, racine) for c in test], types))
    df["label"] = df.image.map(lab).fillna(0).astype(int)
    df["type_defaut"] = df.image.map(typ).fillna("good")
    df.insert(0, "graine", graine)
    df.insert(0, "categorie", cat)

    Path(cache).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(cache) / f"pixel_{cat}_graine{graine}.npz", **resumes_npz)
    if graine == 0:
        _, m_s, m2_s = passe(banque_img, stats_layer3=True)
        l3["banque|reference|0"] = np.stack([m_s, m2_s])
        np.savez_compressed(Path(cache) / f"layer3_{cat}.npz", **l3)
    sauver_csv(pd.DataFrame(pixels), Path(resultats) / "localisation" / f"{cat}_graine{graine}.csv")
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
