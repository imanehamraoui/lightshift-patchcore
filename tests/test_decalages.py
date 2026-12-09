# Tests de src/decalages.py : generateur de changements d'eclairage
import numpy as np
import pytest
from PIL import Image

from decalages import SEVERITES, appliquer_decalage


@pytest.fixture
def image():
    rng = np.random.default_rng(0)
    x = rng.integers(60, 200, size=(32, 40, 3), dtype=np.uint8)
    return Image.fromarray(x)


def moyenne(img):
    return np.asarray(img, dtype=float).mean()


def test_cinq_severites_par_type():
    assert set(SEVERITES) == {"gamma", "luminosite", "contraste", "temperature", "ombrage"}
    assert all(len(v) == 5 for v in SEVERITES.values())


def test_niveau_zero_et_reference_ne_changent_rien(image):
    assert appliquer_decalage(image, "gamma", 0) is image
    assert appliquer_decalage(image, "reference", 3) is image


@pytest.mark.parametrize("t", list(SEVERITES))
@pytest.mark.parametrize("niveau", [1, 3, 5])
def test_taille_et_format_conserves(image, t, niveau):
    out = appliquer_decalage(image, t, niveau)
    assert out.size == image.size
    assert out.mode == "RGB"
    assert not np.array_equal(np.asarray(out), np.asarray(image))


@pytest.mark.parametrize("t", ["gamma", "luminosite", "ombrage"])
def test_assombrit_et_plus_fort_avec_la_severite(image, t):
    m = [moyenne(appliquer_decalage(image, t, n)) for n in [1, 3, 5]]
    assert moyenne(image) > m[0] > m[1] > m[2]


def test_contraste_garde_la_moyenne_et_reduit_l_ecart_type(image):
    out = np.asarray(appliquer_decalage(image, "contraste", 5), dtype=float)
    x = np.asarray(image, dtype=float)
    assert abs(out.mean() - x.mean()) < 2
    assert out.std() < x.std()


def test_temperature_plus_de_rouge_moins_de_bleu(image):
    out = np.asarray(appliquer_decalage(image, "temperature", 3), dtype=float)
    x = np.asarray(image, dtype=float)
    assert out[..., 0].mean() > x[..., 0].mean()
    assert out[..., 2].mean() < x[..., 2].mean()


def test_ombrage_reproductible_avec_la_graine(image):
    a = appliquer_decalage(image, "ombrage", 3, graine=7)
    b = appliquer_decalage(image, "ombrage", 3, graine=7)
    c = appliquer_decalage(image, "ombrage", 3, graine=8)
    assert np.array_equal(np.asarray(a), np.asarray(b))
    assert not np.array_equal(np.asarray(a), np.asarray(c))
