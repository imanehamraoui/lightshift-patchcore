# Ajout d'equipe : AdaBN sur le reseau (Li et al., 2016), methode d'adaptation de la litterature
#
# Idee : les couches BatchNorm de WideResNet gardent la moyenne et la variance vues sur ImageNet.
# Sous un nouvel eclairage, on les recalcule avec les images normales de calib_b2 (sans rien
# entrainer), puis on extrait les features avec ce reseau adapte et on les compare a la banque
# d'origine. On compare ensuite AdaBN + B3 a B2b + B3, sur les memes images (comparaison appariee).
#
# Protocole-v1 (paragraphe « Ajouts d'equipe ») : COPIE du reseau (src/features.py n'est pas
# modifie), statistiques recalculees seulement avec calib_b2, test sur le pli B, 3 graines.
import argparse
import copy
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import features                                                              # noqa: E402
from alignement import patchs_images, scores_patchs, stats_source, transformer  # noqa: E402
from decalages import SEVERITES                                              # noqa: E402
from inference import Detecteur, lire_manifeste                              # noqa: E402
from patchcore import charger                                                # noqa: E402

CATEGORIES = ["bottle", "carpet", "hazelnut"]
CONDITIONS = [("reference", 0)] + [(t, n) for t in SEVERITES for n in (1, 3, 5)]


@torch.no_grad()
def reseau_adapte(images, type_decalage, niveau, lot=16):
    # copie du reseau dont les BatchNorm reprennent la moyenne exacte des images cibles
    net = copy.deepcopy(features.net)
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None                    # moyenne cumulee sur tous les lots
    net.train()
    for i in range(0, len(images), lot):
        x = charger(images[i:i + lot], type_decalage, niveau).to(features.device)
        net.layer3(net.layer2(net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(x)))))))
    return net.eval()


@torch.no_grad()
def patchs_reseau(net, chemins, type_decalage, niveau, lot=16):
    # meme construction que features.features_patchs, avec le reseau adapte
    morceaux = []
    for i in range(0, len(chemins), lot):
        x = charger(chemins[i:i + lot], type_decalage, niveau).to(features.device)
        f = net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(x)))))
        f2 = net.layer2(f)
        f3 = net.layer3(f2)
        f2 = F.avg_pool2d(f2, 3, stride=1, padding=1)
        f3 = F.avg_pool2d(f3, 3, stride=1, padding=1)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        p = torch.cat([f2, f3], dim=1)
        morceaux.append(p.permute(0, 2, 3, 1).reshape(p.shape[0], -1, p.shape[1]))
    return torch.cat(morceaux)


def traiter(racine, cat, g, modeles, manifestes, resultats, pli):
    sortie = Path(resultats) / "baselines" / f"adabn_{cat}_graine{g}.csv.gz"
    if sortie.exists():
        print(f"{cat} graine {g} : deja fait")
        return
    t0 = time.time()
    roles, test = lire_manifeste(cat, g, racine, manifestes)
    garde = [i for i, p in enumerate(test["plis"]) if pli in ("tous", p)]
    chemins = [roles["test"][i] for i in garde]
    labels = test["labels"][garde]
    det = Detecteur(cat, racine, graine=g, dossier_modeles=modeles, dossier_manifestes=manifestes)
    src = stats_source(roles["banque"])
    b2, b3 = roles["calib_b2"], roles["calib_b3"]
    lignes, temps_adaptation = [], []
    for t, niv in CONDITIONS:
        t1 = time.time()
        net = reseau_adapte(b2, t, niv)
        temps_adaptation.append(time.time() - t1)
        scores = {"AdaBN": (scores_patchs(patchs_reseau(net, chemins, t, niv), det.banque),
                            scores_patchs(patchs_reseau(net, b3, t, niv), det.banque))}
        del net
        p_test, p_b3 = patchs_images(chemins, t, niv), patchs_images(b3, t, niv)
        for nom, f in [("vanilla", lambda p: p), ("B2b", lambda p: transformer(p, "b", src))]:
            scores[nom] = (scores_patchs(f(p_test), det.banque), scores_patchs(f(p_b3), det.banque))
        for m, (s_test, s_b3) in scores.items():
            lignes += [("test", Path(c).as_posix(), int(l), t, niv, m, float(s)) for c, l, s in zip(chemins, labels, s_test)]
            lignes += [("calib_b3", Path(c).as_posix(), 0, t, niv, m, float(s)) for c, s in zip(b3, s_b3)]
        del p_test, p_b3
    df = pd.DataFrame(lignes, columns=["ensemble", "image", "label", "decalage", "severite", "methode", "score"])
    df.insert(0, "graine", g)
    df.insert(0, "categorie", cat)
    df["adaptation_s"] = round(sum(temps_adaptation) / len(temps_adaptation), 2)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(sortie, index=False, compression="gzip")
    print(f"{cat} graine {g} : termine en {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--donnees", default="data/MVTecAD")
    ap.add_argument("--modeles", default="modeles")
    ap.add_argument("--manifestes", default="results/manifestes")
    ap.add_argument("--resultats", default="results")
    ap.add_argument("--categories", nargs="+", default=CATEGORIES)
    ap.add_argument("--graines", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--pli", default="B", choices=["A", "B", "tous"])
    args = ap.parse_args()
    for g in args.graines:
        for c in args.categories:
            traiter(args.donnees, c, g, args.modeles, args.manifestes, args.resultats, args.pli)
