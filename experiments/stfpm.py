# M7 : modele de comparaison de nature differente, STFPM (Wang et al., 2021)
# Famille "etudiant-enseignant", comme EfficientAD : un ResNet-18 pre-entraine (enseignant,
# gele) et un ResNet-18 non entraine (etudiant) qui apprend a imiter l'enseignant sur les
# images normales. Sur un defaut, l'etudiant n'imite plus bien : l'ecart donne la carte.
# Memes images (manifestes de protocole-v1), memes eclairages, memes seuils (source et B3)
# que PatchCore : la comparaison est faite par tableau_principal.py.
import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
import torchvision

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from decalages import SEVERITES                          # noqa: E402
from features import device                              # noqa: E402
from inference import lire_manifeste                     # noqa: E402
from patchcore import charger as charger_images          # noqa: E402

CATEGORIES = ["bottle", "carpet", "hazelnut"]
CONDITIONS = [("reference", 0)] + [(t, n) for t in SEVERITES for n in [1, 3, 5]]


def relatif(chemin, racine):
    return os.path.relpath(chemin, racine).replace("\\", "/")


def resnet18_couches(pre_entraine):
    hors_ligne = os.environ.get("LIGHTSHIFT_SANS_POIDS") == "1"     # tests sans telechargement
    net = torchvision.models.resnet18(weights="DEFAULT" if pre_entraine and not hors_ligne else None)
    return net.to(device)


def couches(net, x):
    f = net.maxpool(net.relu(net.bn1(net.conv1(x))))
    f1 = net.layer1(f)
    f2 = net.layer2(f1)
    f3 = net.layer3(f2)
    return [f1, f2, f3]


def perte(fe, fs):
    # somme sur les couches de la distance entre features normalisees (comme l'article)
    total = 0
    for a, b in zip(fe, fs):
        a, b = F.normalize(a, dim=1), F.normalize(b, dim=1)
        total = total + 0.5 * ((a - b) ** 2).sum(1).mean()
    return total


@torch.no_grad()
def scores(enseignant, etudiant, x):
    fe, fs = couches(enseignant, x.to(device)), couches(etudiant, x.to(device))
    carte = 1
    for a, b in zip(fe, fs):
        d = 0.5 * ((F.normalize(a, dim=1) - F.normalize(b, dim=1)) ** 2).sum(1, keepdim=True)
        carte = carte * F.interpolate(d, size=(56, 56), mode="bilinear", align_corners=False)
    return carte.flatten(1).max(1).values.cpu().numpy()


def entrainer(images, graine, epoques=100, lot=16):
    torch.manual_seed(graine)
    enseignant = resnet18_couches(True).eval()
    for p in enseignant.parameters():
        p.requires_grad = False
    etudiant = resnet18_couches(False).train()
    opt = torch.optim.SGD(etudiant.parameters(), lr=0.4, momentum=0.9, weight_decay=1e-4)
    x_tout = charger_images(images)
    g = torch.Generator().manual_seed(graine)
    for ep in range(epoques):
        ordre = torch.randperm(len(x_tout), generator=g)
        for i in range(0, len(ordre), lot):
            x = x_tout[ordre[i:i + lot]].to(device)
            with torch.no_grad():
                fe = couches(enseignant, x)
            loss = perte(fe, couches(etudiant, x))
            opt.zero_grad()
            loss.backward()
            opt.step()
        if ep % 20 == 0 or ep == epoques - 1:
            print(f"    epoque {ep + 1}/{epoques} : perte {loss.item():.4f}")
    return enseignant, etudiant.eval()


def traiter(racine, cat, graine, resultats, epoques, manifestes):
    sortie = Path(resultats) / "baselines" / f"stfpm_{cat}_graine{graine}.csv.gz"
    if sortie.exists():
        print(f"{cat} graine {graine} : deja fait")
        return
    t0 = time.time()
    roles, test = lire_manifeste(cat, graine, racine, manifestes)
    labels = test["labels"]
    enseignant, etudiant = entrainer(roles["banque"], graine, epoques)
    t_train = time.time() - t0
    lignes = []
    for t, niv in CONDITIONS:
        for ens in ("test", "calib_b3"):
            chemins = roles[ens]
            for i in range(0, len(chemins), 16):
                s = scores(enseignant, etudiant, charger_images(chemins[i:i + 16], t, niv))
                for c, v in zip(chemins[i:i + 16], s):
                    lignes.append((ens, relatif(c, racine), t, niv, "STFPM", float(v)))
    df = pd.DataFrame(lignes, columns=["ensemble", "image", "decalage", "severite", "methode", "score"])
    lab = dict(zip([relatif(c, racine) for c in roles["test"]], labels))
    df["label"] = df.image.map(lab).fillna(0).astype(int)
    pli = dict(zip([relatif(c, racine) for c in roles["test"]], test["plis"]))
    df["pli"] = df.image.map(pli).fillna("")
    df.insert(0, "graine", graine)
    df.insert(0, "categorie", cat)
    df["entrainement_s"] = round(t_train, 1)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(sortie, index=False, compression="gzip")
    print(f"{cat} graine {graine} : termine en {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--donnees", default="data/MVTecAD")
    ap.add_argument("--resultats", default="results")
    ap.add_argument("--manifestes", default="results/manifestes")
    ap.add_argument("--categories", nargs="+", default=CATEGORIES)
    ap.add_argument("--graines", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epoques", type=int, default=100)
    args = ap.parse_args()
    for g in args.graines:
        for cat in args.categories:
            traiter(args.donnees, cat, g, args.resultats, args.epoques, args.manifestes)
