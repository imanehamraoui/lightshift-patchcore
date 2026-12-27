# I4 : ablations (P5 couches, P6 coreset, P7 familles de B1, P8 variante de B2), scores PAR IMAGE.
#
# Meme organisation que I1 (experiments/scores_par_image.py) et memes manifestes (protocole-v1) :
# les seuils (source et B3) et les metriques avec IC sont calcules ensuite par
# experiments/ablations_tableau.py, avec le meme bootstrap apparie que I2.
#
# Pour chaque categorie et chaque graine, on score le test et calib_b3 sous 16 conditions
# (reference + 5 eclairages aux severites de test 1, 3, 5) avec 15 methodes :
#   P5 : "L2 seule", "L3 seule" (memes patchs que vanilla, canaux 0-511 = layer2, 512-1535 = layer3)
#   P6 : "vanilla c1", "vanilla c25", "B1 c1", "B1 c25" (coreset 1 % et 25 %, B1 a budget egal)
#   P7 : "B1 gamma", "B1 luminosite", "B1 contraste", "B1 temperature", "B1 ombrage" (une seule famille)
#   P8 : "B2a" (stats cible sur toutes les images de calib_b2 sous le meme eclairage), "B2c" (CORAL)
#   et, pour verifier qu'on retrouve I1 au chiffre pres : "vanilla", "B1", "B2b".
#
# Reprise automatique : une (categorie, graine) deja faite est sautee.
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch

from commun import CATEGORIES, GRAINES, distances, lire_manifeste, passe, relatif, sauver_csv
from alignement import cible_coral, stats_globales, stats_source, transformer
from banque_invariante import FAMILLES, coreset, patchs_banque, tirer_decalages
from decalages import SEVERITES
from patchcore import coreset_glouton

CONDITIONS = [("reference", 0)] + [(t, n) for t in SEVERITES for n in (1, 3, 5)]
L2, L3 = slice(0, 512), slice(512, 1536)


def banques(banque_img, graine):
    """Toutes les banques de l'ablation, construites une seule fois par (categorie, graine)."""
    b = {}
    x = patchs_banque(banque_img)
    b["vanilla"] = coreset_glouton(x, 0.1, graine)                       # = I1
    n10 = len(b["vanilla"])
    b["L2 seule"] = coreset_glouton(x[:, L2].contiguous(), 0.1, graine)
    b["L3 seule"] = coreset_glouton(x[:, L3].contiguous(), 0.1, graine)
    b["vanilla c1"] = coreset_glouton(x, 0.01, graine)
    b["vanilla c25"] = coreset_glouton(x, 0.25, graine)
    x_aug = patchs_banque(banque_img, tirer_decalages(banque_img, graine=graine))
    xx = torch.cat([x, x_aug])
    b["B1"] = coreset(xx, n10, graine=graine)                             # = I1
    b["B1 c1"] = coreset(xx, len(b["vanilla c1"]), graine=graine)
    b["B1 c25"] = coreset(xx, len(b["vanilla c25"]), graine=graine)
    del x_aug, xx
    for fam in FAMILLES:
        x_f = patchs_banque(banque_img, tirer_decalages(banque_img, familles=[fam], graine=graine))
        b[f"B1 {fam}"] = coreset(torch.cat([x, x_f]), n10, graine=graine)
        del x_f
    del x
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return b


def traiter(racine, cat, graine, resultats):
    sortie = Path(resultats) / "ablations" / "par_image" / f"{cat}_graine{graine}.csv.gz"
    if sortie.exists():
        print(f"{cat} graine {graine} : deja fait")
        return
    t0 = time.time()
    roles, labels, types = lire_manifeste(resultats, cat, graine, racine)
    test, b2, b3, banque_img = roles["test"], roles["calib_b2"], roles["calib_b3"], roles["banque"]
    assert not (set(test) | set(b3) | set(b2)) & set(banque_img), "fuite : image de test ou de calibration dans la banque"
    assert not set(b2) & (set(test) | set(b3)), "fuite : calib_b2 recoupe le test ou calib_b3"

    B = banques(banque_img, graine)
    src = stats_source(banque_img)
    t_banques = time.time() - t0
    print(f"{cat} graine {graine} : {len(B)} banques pretes en {t_banques:.0f} s "
          f"(vanilla {len(B['vanilla'])}, c1 {len(B['vanilla c1'])}, c25 {len(B['vanilla c25'])} patchs)", flush=True)

    lignes = []
    for t, niv in CONDITIONS:
        p_test, p_b3, p_b2 = passe(test, t, niv), passe(b3, t, niv), passe(b2, t, niv)
        cible_a = stats_globales(p_b2)                     # B2a : stats sur les images de calib_b2 (meme eclairage)
        cible_c = cible_coral(p_b2, src)                   # B2c : CORAL sur les memes images
        del p_b2
        methodes = {
            "vanilla": ("vanilla", lambda p: p),
            "L2 seule": ("L2 seule", lambda p: p[..., L2].contiguous()),
            "L3 seule": ("L3 seule", lambda p: p[..., L3].contiguous()),
            "vanilla c1": ("vanilla c1", lambda p: p),
            "vanilla c25": ("vanilla c25", lambda p: p),
            "B1": ("B1", lambda p: p),
            "B1 c1": ("B1 c1", lambda p: p),
            "B1 c25": ("B1 c25", lambda p: p),
            **{f"B1 {fam}": (f"B1 {fam}", lambda p: p) for fam in FAMILLES},
            "B2a": ("vanilla", lambda p: transformer(p, "a", src, cible_a)),
            "B2b": ("vanilla", lambda p: transformer(p, "b", src)),
            "B2c": ("vanilla", lambda p: transformer(p, "c", src, cible_c)),
        }
        for nom, (banque, f) in methodes.items():
            for ens, chemins, p in (("test", test, p_test), ("calib_b3", b3, p_b3)):
                d = distances(f(p), B[banque])
                for i, c in enumerate(chemins):
                    lignes.append((ens, relatif(c, racine), t, niv, nom, float(d[i].max())))
        del p_test, p_b3
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"  {cat} graine {graine} : {t}|{niv} fait", flush=True)

    df = pd.DataFrame(lignes, columns=["ensemble", "image", "decalage", "severite", "methode", "score"])
    lab = dict(zip([relatif(c, racine) for c in test], labels))
    typ = dict(zip([relatif(c, racine) for c in test], types))
    df["label"] = df.image.map(lab).fillna(0).astype(int)
    df["type_defaut"] = df.image.map(typ).fillna("good")
    df.insert(0, "graine", graine)
    df.insert(0, "categorie", cat)
    sauver_csv(df, sortie)                          # ecrit en dernier : marque la fin du travail
    duree = time.time() - t0
    with open(Path(resultats) / "ablations" / "par_image" / "durees.jsonl", "a") as fichier:
        fichier.write(json.dumps({"categorie": cat, "graine": graine, "banques_s": round(t_banques, 1),
                                  "total_s": round(duree, 1),
                                  "patchs": {k: len(v) for k, v in B.items()}}) + "\n")
    print(f"{cat} graine {graine} : termine en {duree / 60:.1f} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--donnees", default="data/MVTecAD")
    ap.add_argument("--resultats", default="results")
    ap.add_argument("--categories", nargs="+", default=CATEGORIES)
    ap.add_argument("--graines", nargs="+", type=int, default=GRAINES)
    a = ap.parse_args()
    for g in a.graines:                       # graine 0 d'abord : resultats utiles plus tot
        for cat in a.categories:
            traiter(a.donnees, cat, g, a.resultats)
