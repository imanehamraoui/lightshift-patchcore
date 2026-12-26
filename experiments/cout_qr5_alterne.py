# M6 : QR5, latence mesuree en alternant les methodes
# A chaque tour, les 4 methodes passent l'une apres l'autre sur la meme image, et l'ordre
# tourne : un ralentissement de la machine touche donc toutes les methodes de la meme facon.
# B3 fait le meme calcul que vanilla (seul le seuil change) : son ecart sert de temoin du bruit.
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inference import Detecteur                     # noqa: E402
from features import device                          # noqa: E402
from patchcore import lister_test                    # noqa: E402

CATEGORIES = ["bottle", "carpet", "hazelnut"]
METHODES = ["vanilla", "B3", "B2b", "proposee"]


def chronometrer(det, image, methode):
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    det.predire(image, methode)
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000


def ic_mediane(ecarts, tirages=1000):
    # intervalle a 95 % de la mediane des ecarts, tour par tour
    rng = np.random.default_rng(0)
    m = [np.median(rng.choice(ecarts, len(ecarts))) for _ in range(tirages)]
    return np.percentile(m, [2.5, 97.5])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--donnees", default="data/MVTecAD")
    ap.add_argument("--modeles", default="modeles")
    ap.add_argument("--resultats", default="results")
    ap.add_argument("--manifestes", default="results/manifestes")
    ap.add_argument("--repetitions", type=int, default=100)
    ap.add_argument("--echauffement", type=int, default=10)
    args = ap.parse_args()

    lignes = []
    for cat in CATEGORIES:
        det = Detecteur(cat, args.donnees, dossier_modeles=args.modeles,
                        dossier_manifestes=args.manifestes)
        image = lister_test(args.donnees, cat)[0][0]
        temps = {m: [] for m in METHODES}
        for tour in range(args.echauffement + args.repetitions):
            d = tour % len(METHODES)
            for m in METHODES[d:] + METHODES[:d]:
                t = chronometrer(det, image, m)
                if tour >= args.echauffement:
                    temps[m].append(t)
        ref = np.array(temps["vanilla"])
        for m in METHODES:
            t = np.array(temps[m])
            bas, haut = ic_mediane(t - ref)
            k = 100 / np.median(ref)
            lignes.append({"categorie": cat, "methode": m, "materiel": device,
                           "latence_mediane_ms": round(float(np.median(t)), 1),
                           "latence_p95_ms": round(float(np.percentile(t, 95)), 1),
                           "ecart_pct": round(float(np.median(t - ref) * k), 1),
                           "ic_bas_pct": round(float(bas * k), 1),
                           "ic_haut_pct": round(float(haut * k), 1)})
        print(cat, ": termine", flush=True)
        del det

    df = pd.DataFrame(lignes)
    sortie = Path(args.resultats) / "systeme" / f"qr5_alterne_{device}.csv"
    sortie.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(sortie, index=False)
    print(df.to_string(index=False))
