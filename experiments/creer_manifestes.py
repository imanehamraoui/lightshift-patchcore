# I0 - Protocole v1 : manifestes de partition (quelle image sert a quoi, pour chaque graine)
#
# Pour chaque graine (0, 1, 2) et chaque categorie, chaque image recoit un role :
#   banque    : 80 % de train/good, sert a construire la banque memoire
#   calib_b2  : 1re moitie des 20 % de calibration, reservee a l'alignement B2 (B2a, B2c)
#   calib_b3  : 2e moitie, reservee au seuil conforme B3 (jamais melangee a calib_b2)
#   test      : dossier test, coupe en pli A (choix des methodes, severites 2 et 4)
#               et pli B (resultats finaux, severites 1, 3, 5), stratifie par type de defaut
# Graine 0 = exactement le decoupage des experiences S1-S8.
#
# Usage : python experiments/creer_manifestes.py data/MVTecAD results/manifestes
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from patchcore import decouper, lister_test           # noqa: E402

CATEGORIES = ["bottle", "carpet", "hazelnut", "grid"]
GRAINES = [0, 1, 2]
GRAINE_PLIS = 0                     # les plis A/B du test ne changent pas avec la graine
COLONNES = ["graine", "categorie", "chemin", "role", "label", "type", "pli"]

PROTOCOLE = {
    "version": "protocole-v1",
    "categories": CATEGORIES,
    "graines": GRAINES,
    "graine_plis": GRAINE_PLIS,
    "ratio_calibration": 0.2,
    "ratio_coreset": 0.1,
    "alpha": 0.05,
    "alpha_secondaire": 0.10,
    "severites_validation": [2, 4],
    "severites_test": [1, 3, 5],
    "pli_choix": "A",
    "pli_resultats_finaux": "B",
    "courbe_en_n": {
        "decision": "option a : n limite aux images de calib_b3 ; la banque ne change pas",
        "valeurs": [0, 1, 5, 10, 20, "max"],
        "max": "taille de calib_b3 de la categorie (21 bottle, 28 carpet, 39 hazelnut pour la graine 0)",
        "remarque": "a alpha = 5 %, B3 n'a pas de seuil fini sous 19 images ; on rapporte aussi alpha = 10 % (9 images)",
    },
    "regle_de_choix": ("meilleur F1 avec B3 sur le pli A (severites 2 et 4), si son FPR moyen <= 2 alpha ; "
                       "si les IC 95 % se recouvrent, on garde la configuration la plus simple (le moins de briques)"),
}


def couper_en_deux(chemins, graine=0):
    """Meme fonction que dans le notebook S1-S8 : 2 moities stratifiees par type de defaut."""
    types = np.array([Path(c).parent.name for c in chemins])
    rng = np.random.default_rng(graine)
    pli = np.zeros(len(chemins), dtype=int)
    for t in np.unique(types):
        idx = np.where(types == t)[0]
        rng.shuffle(idx)
        pli[idx[len(idx) // 2:]] = 1
    return pli


def lignes_categorie(racine, cat, graine):
    rel = lambda c: os.path.relpath(c, racine).replace(os.sep, "/")
    calib, banque = decouper(racine, cat, graine=graine)
    moitie = len(calib) // 2                           # meme coupe que le notebook S1-S8
    roles = [("banque", banque), ("calib_b2", calib[:moitie]), ("calib_b3", calib[moitie:])]
    lignes = []
    for role, chemins in roles:
        for c in chemins:
            lignes.append({"graine": graine, "categorie": cat, "chemin": rel(c), "role": role,
                           "label": 0, "type": "good", "pli": ""})
    test, labels = lister_test(racine, cat)
    pli = couper_en_deux(test, GRAINE_PLIS)
    for c, l, p in zip(test, labels, pli):
        lignes.append({"graine": graine, "categorie": cat, "chemin": rel(c), "role": "test",
                       "label": int(l), "type": Path(c).parent.name, "pli": "A" if p == 0 else "B"})
    return lignes


def main(racine, sortie):
    os.makedirs(sortie, exist_ok=True)
    resume = []
    for g in GRAINES:
        lignes = [l for cat in CATEGORIES for l in lignes_categorie(racine, cat, g)]
        with open(f"{sortie}/manifeste_graine{g}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLONNES)
            w.writeheader()
            w.writerows(lignes)
        compte = Counter((l["categorie"], l["role"], l["pli"]) for l in lignes)
        for (cat, role, pli), n in sorted(compte.items()):
            resume.append({"graine": g, "categorie": cat, "role": role, "pli": pli, "n": n})
    with open(f"{sortie}/resume.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["graine", "categorie", "role", "pli", "n"])
        w.writeheader()
        w.writerows(resume)
    with open(f"{sortie}/protocole.json", "w", encoding="utf-8") as f:
        json.dump(PROTOCOLE, f, ensure_ascii=False, indent=2)
    print(f"{len(GRAINES)} manifestes ecrits dans {sortie}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/MVTecAD",
         sys.argv[2] if len(sys.argv) > 2 else "results/manifestes")
