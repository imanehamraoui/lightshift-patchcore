import sys
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))
sys.path.insert(0, str(RACINE / "experiments"))
import qr3_qr6 as q  # noqa: E402


def _donnees(n_calib=21, graines=(0, 1)):
    # 4 images de test (2 normales, 2 defauts) au pli B, une condition "flou|1", calibration de n_calib images
    rng = np.random.default_rng(0)
    lignes = []
    for g in graines:
        for m in ("vanilla", "B2b"):
            for dec, niv in (("reference", 0), ("flou", 1)):
                for i in range(n_calib):
                    lignes.append((g, "calib_b3", f"c/train/good/{i:03d}.png", dec, niv, m, 10 + rng.random(), 0, "good"))
                for j, (lab, typ) in enumerate([(0, "good"), (0, "good"), (1, "trou"), (1, "trou")]):
                    lignes.append((g, "test", f"c/test/{typ}/{j:03d}.png", dec, niv, m, 9.0 + 3 * lab, lab, typ))
    d = pd.DataFrame(lignes, columns=["graine", "ensemble", "image", "decalage", "severite", "methode", "score",
                                      "label", "type_defaut"])
    d["pli"] = "B"
    return d


def test_construire_lignes_et_predictions():
    c = q.construire(_donnees(), "B2b + B3", ["flou"], severites=[1])
    assert c["pred"].shape == (2, 4)                      # 2 graines x 1 condition, 4 images
    assert list(c["labels"]) == [0, 0, 1, 1]
    assert (c["pred"][:, :2] == 0).all() and (c["pred"][:, 2:] == 1).all()
    assert c["lignes"] == [(0, "flou", 1), (1, "flou", 1)]


def test_seuil_b3_est_le_maximum_a_petit_n():
    s = q.seuils_b3(_donnees(n_calib=21), "c")
    assert s.seuil_est_le_maximum.all()                   # n = 21, alpha = 5 % : k = n
    s = q.seuils_b3(_donnees(n_calib=39), "c")
    assert not s.seuil_est_le_maximum.any()               # n = 39 : k = 38


def test_echecs_par_image_compte_les_erreurs():
    d = _donnees()
    d.loc[(d.image == "c/test/trou/003.png") & (d.graine == 1), "score"] = 0.0   # manque a la graine 1
    e = q.echecs_par_image(d, "c", types=["flou"]).set_index("image")
    assert e.loc["c/test/trou/003.png", "taux_erreur"] == 0.5
    assert e.loc["c/test/trou/003.png", "erreurs_graine"] == "0/1"
    assert e.loc["c/test/good/000.png", "taux_erreur"] == 0.0


def test_verdict_p10():
    def tab(ecart, fpr):
        rows = []
        for t in q.NON_PHOTO:
            for c, auc, f in (("vanilla", 0.95, 0.5), ("B2b", 0.95 + ecart, 0.3), ("B2b + B3", 0.95 + ecart, fpr)):
                rows.append({"decalage": t, "configuration": c, "auroc": auc, "fpr": f, "fpr_ic_haut": f + 0.02})
        return pd.DataFrame(rows)
    assert q.verdict_p10(tab(0.003, 0.05), None)[1] is True
    assert q.verdict_p10(tab(-0.03, 0.05), None)[1] is False   # B2b degrade l'AUROC de 3 points
    assert q.verdict_p10(tab(0.0, 0.15), None)[1] is False     # FPR > 10 %
