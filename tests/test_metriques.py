# Tests de src/metriques.py : seuil conforme (B3) et metriques sur des cas jouets
import numpy as np
import pytest

from metriques import evaluer, n_minimum, seuil_conforme


def test_n_minimum():
    assert n_minimum(0.05) == 19
    assert n_minimum(0.10) == 9


def test_seuil_conforme_cas_simple():
    # n = 19, alpha = 0.05 -> k = ceil(20 * 0.95) = 19 -> le plus grand score
    scores = np.arange(1, 20)
    assert seuil_conforme(scores, 0.05) == 19
    # n = 39, alpha = 0.05 -> k = ceil(40 * 0.95) = 38 -> 38e plus petit
    assert seuil_conforme(np.arange(1, 40), 0.05) == 38


def test_seuil_conforme_ne_depend_pas_de_l_ordre():
    rng = np.random.default_rng(0)
    s = rng.normal(size=50)
    assert seuil_conforme(s, 0.1) == seuil_conforme(rng.permutation(s), 0.1)


def test_seuil_infini_si_trop_peu_d_images():
    with pytest.warns(UserWarning):
        assert seuil_conforme(np.arange(10), 0.05) == float("inf")
    with pytest.warns(UserWarning):
        assert seuil_conforme([], 0.05) == float("inf")


def test_evaluer_separation_parfaite():
    labels = [0, 0, 0, 1, 1]
    scores = [0.1, 0.2, 0.3, 0.8, 0.9]
    r = evaluer(labels, scores, seuil=0.5, alpha=0.05)
    assert r["auroc"] == 1.0
    assert r["ap"] == 1.0
    assert r["fpr"] == 0.0
    assert r["rappel"] == 1.0
    assert r["f1_seuil_source"] == 1.0
    assert r["f1_oracle"] == pytest.approx(1.0)
    assert r["ecart_calibration"] == pytest.approx(-0.05)


def test_evaluer_seuil_trop_bas():
    # seuil sous tous les scores : tout est rejete -> FPR = 1, rappel = 1
    r = evaluer([0, 0, 1, 1], [1, 2, 3, 4], seuil=0)
    assert r["fpr"] == 1.0
    assert r["rappel"] == 1.0
    assert "ecart_calibration" not in r


@pytest.mark.parametrize("alpha,n", [(0.05, 19), (0.05, 20), (0.05, 50), (0.10, 9), (0.10, 30)])
def test_garantie_de_couverture_meme_distribution(alpha, n):
    # meme eclairage pour calibration et test : FPR moyen <= alpha (garantie conforme)
    rng = np.random.default_rng(0)
    fprs = []
    for _ in range(2000):
        cal = rng.normal(10, 1, n)
        test = rng.normal(10, 1, 500)
        fprs.append((test > seuil_conforme(cal, alpha)).mean())
    assert np.mean(fprs) <= alpha + 0.005


def test_garantie_perdue_si_l_eclairage_change_et_retrouvee_avec_b3():
    # le seuil ancien donne beaucoup de fausses alarmes ; recalcule (B3), la garantie revient
    rng = np.random.default_rng(1)
    alpha, n = 0.05, 20
    ancien, b3 = [], []
    for _ in range(1000):
        test = rng.normal(11.5, 1, 500)                                   # nouvel eclairage
        ancien.append((test > seuil_conforme(rng.normal(10, 1, n), alpha)).mean())
        b3.append((test > seuil_conforme(rng.normal(11.5, 1, n), alpha)).mean())
    assert np.mean(ancien) > 3 * alpha
    assert np.mean(b3) <= alpha + 0.005
