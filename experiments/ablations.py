# I4 : ablations obligatoires du sujet (graine 0, eclairages de test 1, 3, 5 + reference)
#   1. couches : layer2 seule, layer3 seule, les deux
#   2. taille du coreset : 1 %, 10 %, 25 %, avec et sans B1 (B1 a la meme taille que vanilla)
#   3. familles d'augmentation de B1, une a la fois (banque de meme taille)
#   4. variante de B2 : a (k = toutes les images de calib_b2), b, c (CORAL, k = 20)
# (la 5e ablation du sujet, le nombre d'images cibles, est la courbe en n : voir courbe_n.py)
# Les scores sont gardes PAR IMAGE pour calculer les intervalles de confiance ensuite.
import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from commun import (CATEGORIES, NIVEAUX_TEST, distances, lire_manifeste, passe, relatif,
                    sauver_csv)
from alignement import cible_coral, stats_globales, stats_source, transformer, aligner
from banque_invariante import FAMILLES, coreset, patchs_banque, tirer_decalages
from decalages import SEVERITES
from patchcore import coreset_glouton

CONDITIONS = [("reference", 0)] + [(t, n) for t in SEVERITES for n in NIVEAUX_TEST]
COUCHES = {"layer2": slice(0, 512), "layer3": slice(512, 1536), "layer2+layer3": slice(0, 1536)}


def traiter(racine, cat, resultats, graine=0):
    sortie = Path(resultats) / "ablations" / f"{cat}.csv.gz"
    if sortie.exists():
        print(f"{cat} : deja fait")
        return
    t0 = time.time()
    roles, labels, types = lire_manifeste(resultats, cat, graine, racine)
    test, b2, b3, img_banque = roles["test"], roles["calib_b2"], roles["calib_b3"], roles["banque"]

    x = patchs_banque(img_banque)
    x_aug = patchs_banque(img_banque, tirer_decalages(img_banque, graine=graine))
    src = stats_source(img_banque)

    # (ablation, variante, banque, colonnes, B2)
    configs = []
    for nom, cols in COUCHES.items():
        b = coreset_glouton(x[:, cols].contiguous(), 0.1, graine)
        configs.append(("couches", nom, b, cols, None))
        configs.append(("couches", nom + " + B2b", b, cols, "b"))
    for ratio in (0.01, 0.10, 0.25):
        bv = coreset_glouton(x, ratio, graine)
        bb1 = coreset(torch.cat([x, x_aug]), len(bv), graine=graine)
        r = f"{round(ratio * 100)} %"
        configs += [("coreset", f"vanilla {r}", bv, None, None),
                    ("coreset", f"vanilla {r} + B2b", bv, None, "b"),
                    ("coreset", f"B1 {r}", bb1, None, None),
                    ("coreset", f"B1 {r} + B2b", bb1, None, "b")]
        if ratio == 0.10:
            taille, bv10 = len(bv), bv
    for fam in FAMILLES:
        xa = patchs_banque(img_banque, tirer_decalages(img_banque, familles=[fam], graine=graine))
        bf = coreset(torch.cat([x, xa]), taille, graine=graine)
        configs += [("familles_b1", f"B1 {fam}", bf, None, None),
                    ("familles_b1", f"B1 {fam} + B2b", bf, None, "b")]
        del xa
    configs += [("variante_b2", "B2a", bv10, None, "a"),
                ("variante_b2", "B2b", bv10, None, "b"),
                ("variante_b2", "B2c", bv10, None, "c")]
    del x, x_aug
    print(f"{cat} : {len(configs)} configurations, banques pretes ({time.time() - t0:.0f} s)")

    lignes = []
    for t, niv in CONDITIONS:
        p_test, p_b3, p_b2 = passe(test, t, niv), passe(b3, t, niv), passe(b2, t, niv)
        cible_a = stats_globales(p_b2)
        cible_c = cible_coral(p_b2[:20], src)
        for abl, var, banque, cols, b2m in configs:
            for ens, chemins, p in (("test", test, p_test), ("calib_b3", b3, p_b3)):
                if b2m == "b":
                    q = transformer(p, "b", src)
                elif b2m == "a":
                    q = aligner(p, cible_a[0], cible_a[1], src["mu"], src["sd"])
                elif b2m == "c":
                    q = transformer(p, "c", src, cible_c)
                else:
                    q = p
                if cols is not None:
                    q = q[:, :, cols]
                d = distances(q, banque)
                for i, c in enumerate(chemins):
                    lignes.append((abl, var, ens, relatif(c, racine), t, niv, float(d[i].max())))
        del p_test, p_b3, p_b2
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"  {cat} {t} {niv} ok ({time.time() - t0:.0f} s)")

    df = pd.DataFrame(lignes, columns=["ablation", "variante", "ensemble", "image",
                                       "decalage", "severite", "score"])
    lab = dict(zip([relatif(c, racine) for c in test], labels))
    df["label"] = df.image.map(lab).fillna(0).astype(int)
    df.insert(0, "categorie", cat)
    sauver_csv(df, sortie)
    print(f"{cat} : termine en {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--donnees", default="data/MVTecAD")
    ap.add_argument("--resultats", default="results")
    ap.add_argument("--categories", nargs="+", default=CATEGORIES)
    args = ap.parse_args()
    for cat in args.categories:
        traiter(args.donnees, cat, args.resultats)
