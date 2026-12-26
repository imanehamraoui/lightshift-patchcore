# Tests des decalages non photometriques de QR6 (flou, perspective) dans src/decalages.py
import numpy as np
import pytest
from PIL import Image

from decalages import AUTRES, SEVERITES, appliquer_decalage


@pytest.fixture
def image():
    # damier : beaucoup de details fins, pour voir l'effet du flou
    x = np.indices((64, 80)).sum(0) % 2 * 200 + 20
    return Image.fromarray(np.stack([x] * 3, -1).astype(np.uint8))


def details(img):
    # energie des differences entre pixels voisins : baisse quand l'image est floue
    x = np.asarray(img.convert("L"), dtype=float)
    return np.abs(np.diff(x, axis=1)).mean()


def test_qr6_a_part_des_eclairages():
    assert set(AUTRES) == {"flou", "perspective"}
    assert not set(AUTRES) & set(SEVERITES)              # B1 et les boucles d'eclairage ne changent pas
    assert all(len(v) == 5 for v in AUTRES.values())


@pytest.mark.parametrize("t", ["flou", "perspective"])
def test_niveau_zero_ne_change_rien(image, t):
    assert appliquer_decalage(image, t, 0) is image


@pytest.mark.parametrize("t", ["flou", "perspective"])
@pytest.mark.parametrize("niveau", [1, 3, 5])
def test_taille_et_format_conserves(image, t, niveau):
    out = appliquer_decalage(image, t, niveau, graine=3)
    assert out.size == image.size and out.mode == "RGB"
    assert not np.array_equal(np.asarray(out), np.asarray(image))


def test_flou_de_plus_en_plus_fort(image):
    d = [details(appliquer_decalage(image, "flou", n)) for n in [1, 3, 5]]
    assert details(image) > d[0] > d[1] > d[2]


def test_flou_garde_la_luminosite(image):
    out = appliquer_decalage(image, "flou", 5)
    assert abs(np.asarray(out, dtype=float).mean() - np.asarray(image, dtype=float).mean()) < 3


def test_perspective_reproductible_avec_la_graine(image):
    a = appliquer_decalage(image, "perspective", 3, graine=7)
    b = appliquer_decalage(image, "perspective", 3, graine=7)
    c = appliquer_decalage(image, "perspective", 3, graine=8)
    assert np.array_equal(np.asarray(a), np.asarray(b))
    assert not np.array_equal(np.asarray(a), np.asarray(c))


def test_perspective_plus_forte_avec_la_severite(image):
    x = np.asarray(image, dtype=float)
    e = [np.abs(np.asarray(appliquer_decalage(image, "perspective", n, graine=1), dtype=float) - x).mean()
         for n in [1, 5]]
    assert e[0] < e[1]
