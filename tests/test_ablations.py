import sys
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))
sys.path.insert(0, str(RACINE / "experiments"))
import ablations_tableau as a  # noqa: E402


def _d():
    # 2 normales + 2 defauts au pli B, calib_b3 de 21 images, 1 graine, reference + gamma|1
    rows = []
    for dec, niv in (("reference", 0), ("gamma", 1)):
        for i in range(21):
            rows.append((0, "calib_b3", f"c/train/good/{i:03d}.png", dec, niv, "vanilla", 10 + i / 100, 0))
        for j, lab in enumerate([0, 0, 1, 1]):
            rows.append((0, "test", f"c/test/x/{j}.png", dec, niv, "vanilla", 9.0 + 3 * lab + (1 if dec == "gamma" else 0), lab))
    d = pd.DataFrame(rows, columns=["graine", "ensemble", "image", "decalage", "severite", "methode", "score", "label"])
    d["pli"] = "B"
    return d


def test_construire_seuil_source_et_b3():
    src = a.construire(_d(), "vanilla", "source")
    b3 = a.construire(_d(), "vanilla", "B3")
    assert src["pred"].shape == (1, 4)                     # 1 graine x 1 condition (gamma|1)
    assert list(src["pred"][0]) == [0, 0, 1, 1]            # seuil source 10,20 : normales a 10 sous gamma
    assert list(b3["pred"][0]) == [0, 0, 1, 1]


def test_verdicts():
    lignes = []
    def ajoute(m, auroc, fpr):
        for s in ("source", "B3"):
            lignes.append({"methode": m, "seuil": s, "auroc": auroc, "fpr": fpr})
    ajoute("vanilla", 0.99, 0.30); ajoute("L2 seule", 0.98, 0.20); ajoute("L3 seule", 0.985, 0.35)
    ajoute("vanilla c1", 0.988, 0.30); ajoute("vanilla c25", 0.991, 0.30); ajoute("B1", 0.993, 0.15)
    for f, x in zip(a.FAMILLES, (0.28, 0.27, 0.29, 0.26, 0.18)):
        ajoute(f"B1 {f}", 0.99, x)
    t = pd.DataFrame(lignes)
    comp = pd.DataFrame([
        {"comparaison": "P6 gain B1 a 1 %", "auroc_diff": 0.006},
        {"comparaison": "P6 gain B1 a 10 %", "auroc_diff": 0.003},
        {"comparaison": "P6 gain B1 a 25 %", "auroc_diff": 0.001},
        {"comparaison": "P8 B2b - B2a", "auroc_diff": 0.002, "auroc_diff_ic_bas": -0.001, "auroc_diff_ic_haut": 0.005},
        {"comparaison": "P8 B2a - B2c", "auroc_diff": 0.004, "auroc_diff_ic_bas": 0.001, "auroc_diff_ic_haut": 0.008}])
    v = a.verdicts(t, comp).set_index("prediction").confirmee
    assert v["P5"] and v["P6"] and v["P7"] and v["P8"]
    t.loc[t.methode == "B1 ombrage", "fpr"] = 0.05             # une famille sous 10 % : P7 refutee
    assert not a.verdicts(t, comp).set_index("prediction").confirmee["P7"]
