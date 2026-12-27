import sys
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))
sys.path.insert(0, str(RACINE / "experiments"))
import mvtec_ad2 as m  # noqa: E402


def test_eclairage_depuis_le_nom():
    assert m.eclairage("fruit_jelly/test_public/bad/000_overexposed.png") == "overexposed"
    assert m.eclairage("x/test_public/good/012_regular.png") == "regular"
    assert m.eclairage("x/test_public/bad/003_shift_2.png") == "shift_2"
    assert m.eclairage("x/test_public/bad/003_underexposed.png") == "underexposed"
    assert m.eclairage("x/test_public/bad/003.png") == "inconnu"


def test_lister_banque_200_au_plus_et_reproductible(tmp_path):
    for dossier, n in (("train/good", 250), ("validation/good", 30), ("test_public/good", 4), ("test_public/bad", 6)):
        d = tmp_path / "cat" / dossier
        d.mkdir(parents=True)
        for i in range(n):
            (d / f"{i:03d}_regular.png").write_bytes(b"")
    a, b = m.lister(tmp_path, "cat"), m.lister(tmp_path, "cat")
    assert len(a["banque"]) == 200 and a["banque"] == b["banque"]
    assert len(a["validation"]) == 30 and len(a["test_good"]) == 4 and len(a["test_bad"]) == 6
    assert not set(a["banque"]) & set(a["validation"] + a["test_good"] + a["test_bad"])


def test_metriques_un_seul_type_d_image():
    r = m.metriques(np.array([0, 0, 0]), np.array([1.0, 2.0, 3.0]), 2.5)
    assert np.isnan(r["auroc"]) and abs(r["fpr"] - 1 / 3) < 1e-9
