# Tests de src/statistiques.py : bootstrap apparie par image, Wilcoxon, Holm
import numpy as np
import pytest
from sklearn.metrics import f1_score, roc_auc_score

from statistiques import _poids, bootstrap_apparie, holm, taux_erreur_par_image, wilcoxon_images


def config_jouet(graine=0, n=60, k=6, qualite=1.0):
    # n images (1/3 de defauts), k lignes (graines x eclairages), scores plus ou moins separes
    rng = np.random.default_rng(graine)
    labels = (np.arange(n) % 3 == 0).astype(int)
    score = rng.normal(0, 1, (k, n)) + qualite * 2 * labels
    pred = (score > 1.0).astype(int)
    return {"c": {"labels": labels, "pred": pred, "score": score}}


def test_estimation_egale_au_calcul_direct():
    cfg = config_jouet()
    d = cfg["c"]
    r = bootstrap_apparie(cfg, n_bootstrap=50)
    f1 = np.mean([f1_score(d["labels"], p) for p in d["pred"]])
    fpr = np.mean([p[d["labels"] == 0].mean() for p in d["pred"]])
    rappel = np.mean([p[d["labels"] == 1].mean() for p in d["pred"]])
    auroc = np.mean([roc_auc_score(d["labels"], s) for s in d["score"]])
    manques = np.mean([((p == 0) & (d["labels"] == 1)).sum() for p in d["pred"]])
    assert r["f1_a"] == pytest.approx(f1, abs=1e-6)
    assert r["fpr_a"] == pytest.approx(fpr, abs=1e-6)
    assert r["rappel_a"] == pytest.approx(rappel, abs=1e-6)
    assert r["auroc_a"] == pytest.approx(auroc, abs=1e-6)
    assert r["manques_a"] == pytest.approx(manques, abs=1e-6)


def test_ic_contient_l_estimation():
    r = bootstrap_apparie(config_jouet(), n_bootstrap=500)
    for m in ["f1", "fpr", "rappel", "auroc"]:
        assert r[f"{m}_a_ic_bas"] <= r[f"{m}_a"] <= r[f"{m}_a_ic_haut"]
        assert r[f"{m}_a_ic_haut"] - r[f"{m}_a_ic_bas"] > 0


def test_tirage_stratifie_garde_les_effectifs():
    labels = np.array([0] * 40 + [1] * 20)
    w = _poids(labels, 200, np.random.default_rng(0))
    assert np.allclose(w[labels == 1].sum(0), 20)
    assert np.allclose(w[labels == 0].sum(0), 40)


def test_deux_configurations_identiques():
    cfg = config_jouet()
    r = bootstrap_apparie(cfg, cfg, n_bootstrap=300)
    assert r["f1_diff"] == 0 and r["f1_diff_ic_bas"] == 0 and r["f1_diff_ic_haut"] == 0
    assert wilcoxon_images(cfg, cfg) == 1.0


def test_meilleure_configuration_detectee():
    mauvaise, bonne = config_jouet(qualite=0.5), config_jouet(qualite=2.0)
    r = bootstrap_apparie(mauvaise, bonne, n_bootstrap=500)
    assert r["f1_diff"] > 0 and r["f1_diff_ic_bas"] > 0          # IC de la difference > 0
    assert r["f1_p_bootstrap"] < 0.05
    assert wilcoxon_images(mauvaise, bonne) < 0.05


def test_appariement_plus_precis_que_deux_tirages_independants():
    # meme bruit image par image : l'IC apparie de la difference est etroit
    a = config_jouet(graine=1, qualite=1.0)
    b = {"c": dict(a["c"])}
    b["c"]["pred"] = a["c"]["pred"].copy()
    b["c"]["pred"][:, 1] = 1 - b["c"]["pred"][:, 1]              # une seule image change
    r = bootstrap_apparie(a, b, n_bootstrap=500)
    largeur_diff = r["f1_diff_ic_haut"] - r["f1_diff_ic_bas"]
    largeur_a = r["f1_a_ic_haut"] - r["f1_a_ic_bas"]
    assert largeur_diff < largeur_a


def test_taux_erreur_par_image():
    cfg = {"c": {"labels": np.array([0, 1]), "pred": np.array([[1, 1], [0, 1]])}}
    assert np.allclose(taux_erreur_par_image(cfg), [0.5, 0.0])


def test_holm():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    p = np.array([0.001, 0.2, 0.04, 0.5])
    h = holm(p)
    assert (h >= p).all() and (h <= 1).all()
    assert np.allclose(holm([0.02]), [0.02])
