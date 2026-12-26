# Tests du calcul de l'alerte de derive (experiments/alerte_derive.py)
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
from alerte_derive import choisir_seuil, derive, stats_groupe     # noqa: E402


def test_derive_nulle_si_rien_ne_change():
    mu, sd = np.ones(50), np.full(50, 0.5)
    assert derive((mu, sd), (mu, sd)) == 0.0


def test_derive_croit_avec_le_decalage():
    mu, sd = np.ones(50), np.full(50, 0.5)
    assert 0 < derive((mu, sd), (mu + 0.1, sd)) < derive((mu, sd), (mu + 0.5, sd * 1.5))


def test_meme_formule_que_stats_derive():
    torch = pytest.importorskip("torch")                      # stats.py importe le reseau
    import stats
    rng = np.random.default_rng(0)
    src = (rng.normal(1, 0.3, 40), np.abs(rng.normal(0.5, 0.1, 40)))
    cible = (src[0] + rng.normal(0, 0.1, 40), src[1] * 1.2)
    assert derive(src, cible) == pytest.approx(stats.derive({"layer3": src}, {"layer3": cible})["layer3"])


def test_stats_groupe_egal_au_calcul_sur_toutes_les_positions():
    rng = np.random.default_rng(1)
    x = rng.normal(2, 1, (20, 196, 8))                         # 20 images, 196 positions, 8 canaux
    mu, sd = stats_groupe(x.mean(1), (x ** 2).mean(1))
    tout = x.reshape(-1, 8)
    assert np.allclose(mu, tout.mean(0)) and np.allclose(sd, tout.std(0))


def test_seuil_entre_les_deux_groupes_quand_ils_sont_separes():
    ref, dec = np.array([0.1, 0.2, 0.3]), np.array([0.6, 0.7, 0.9])
    s = choisir_seuil(ref, dec)
    assert 0.3 < s < 0.6 and s == pytest.approx(0.45)


def test_seuil_qui_equilibre_detection_et_fausses_alertes():
    rng = np.random.default_rng(2)
    ref, dec = rng.normal(0, 1, 500), rng.normal(3, 1, 500)
    s = choisir_seuil(ref, dec)
    assert (dec > s).mean() > 0.85 and (ref > s).mean() < 0.15
