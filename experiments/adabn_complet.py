# AdaBN, version corrigee : la banque est construite elle aussi avec un reseau adapte
#
# Dans adabn.py, seules les images de test passent dans le reseau adapte ; la banque vient du
# reseau d'origine (statistiques d'ImageNet). Les deux espaces ne correspondent plus, meme sans
# changement d'eclairage : sur bottle, une image normale passe d'un score de 10 a 47.
# Ici, chaque domaine a ses propres statistiques de BatchNorm, comme dans Li et al. (2016) :
#   - source : BatchNorm recalcules avec les images de la banque, puis banque et coreset ;
#   - cible  : BatchNorm recalcules avec calib_b2 sous l'eclairage teste (inchange).
# Ajout decide APRES avoir vu adabn.py (pli B) : a signaler comme tel. Les deux versions sont gardees.
import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from adabn import CATEGORIES, CONDITIONS, patchs_reseau, reseau_adapte    # noqa: E402
from alignement import scores_patchs                                      # noqa: E402
from inference import lire_manifeste                                      # noqa: E402
from patchcore import coreset_glouton                                     # noqa: E402

METHODE = "AdaBN complet"


def banque_adaptee(images, graine):
    # meme taille que la banque de PatchCore : 10 % des patchs
    net = reseau_adapte(images, "reference", 0)
    p = patchs_reseau(net, images, "reference", 0)
    return coreset_glouton(p.reshape(-1, p.shape[-1]), 0.1, graine)


def traiter(racine, cat, g, manifestes, resultats, pli):
    sortie = Path(resultats) / "baselines" / f"adabn_complet_{cat}_graine{g}.csv.gz"
    if sortie.exists():
        print(f"{cat} graine {g} : deja fait", flush=True)
        return
    t0 = time.time()
    roles, test = lire_manifeste(cat, g, racine, manifestes)
    garde = [i for i, p in enumerate(test["plis"]) if pli in ("tous", p)]
    chemins, labels = [roles["test"][i] for i in garde], test["labels"][garde]
    b2, b3 = roles["calib_b2"], roles["calib_b3"]
    banque = banque_adaptee(roles["banque"], g)
    print(f"{cat} graine {g} : banque de {len(banque)} patchs prete", flush=True)
    lignes = []
    for t, niv in CONDITIONS:
        net = reseau_adapte(b2, t, niv)
        for ensemble, images, lab in (("test", chemins, labels), ("calib_b3", b3, [0] * len(b3))):
            s = scores_patchs(patchs_reseau(net, images, t, niv), banque)
            lignes += [(ensemble, Path(c).as_posix(), int(l), t, niv, METHODE, float(v))
                       for c, l, v in zip(images, lab, s)]
        if (t, niv) == ("reference", 0):
            # controle : sans decalage, normales et defauts doivent rester separes
            normales = [x[-1] for x in lignes if x[0] == "test" and x[2] == 0]
            defauts = [x[-1] for x in lignes if x[0] == "test" and x[2] == 1]
            auroc = sum((d > n) + 0.5 * (d == n) for d in defauts for n in normales) / (len(defauts) * len(normales))
            print(f"{cat} graine {g} : AUROC sans decalage {auroc:.3f}", flush=True)
        del net
        torch.cuda.empty_cache()
    df = pd.DataFrame(lignes, columns=["ensemble", "image", "label", "decalage", "severite", "methode", "score"])
    df.insert(0, "graine", g)
    df.insert(0, "categorie", cat)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(sortie, index=False, compression="gzip")
    print(f"{cat} graine {g} : termine en {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--donnees", default="data/MVTecAD")
    ap.add_argument("--manifestes", default="results/manifestes")
    ap.add_argument("--resultats", default="results")
    ap.add_argument("--categories", nargs="+", default=CATEGORIES)
    ap.add_argument("--graines", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--pli", default="B", choices=["A", "B", "tous"])
    args = ap.parse_args()
    for g in args.graines:
        for c in args.categories:
            traiter(args.donnees, c, g, args.manifestes, args.resultats, args.pli)
