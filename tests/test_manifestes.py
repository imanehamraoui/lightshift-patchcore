# Tests du protocole v1 : ils lisent les manifestes du depot (pas besoin des images)
import csv
import glob
import os
from collections import defaultdict

import pytest

from metriques import n_minimum

DOSSIER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "manifestes")
FICHIERS = sorted(glob.glob(f"{DOSSIER}/manifeste_graine*.csv"))
pytestmark = pytest.mark.skipif(not FICHIERS, reason="manifestes pas encore crees")


def lire(f):
    with open(f) as h:
        return list(csv.DictReader(h))


@pytest.fixture(scope="module")
def manifestes():
    return {int(os.path.basename(f)[len("manifeste_graine"):-4]): lire(f) for f in FICHIERS}


def par_role(lignes, cat):
    d = defaultdict(set)
    for l in lignes:
        if l["categorie"] == cat:
            d[l["role"]].add(l["chemin"])
    return d


def categories(m):
    return sorted({l["categorie"] for lignes in m.values() for l in lignes})


def test_trois_graines(manifestes):
    assert sorted(manifestes) == [0, 1, 2]


def test_aucune_image_dans_deux_roles(manifestes):
    for lignes in manifestes.values():
        for cat in categories(manifestes):
            r = par_role(lignes, cat)
            noms = ["banque", "calib_b2", "calib_b3", "test"]
            for i, a in enumerate(noms):
                for b in noms[i + 1:]:
                    assert not r[a] & r[b], f"{cat} : {a} et {b} partagent des images"
            assert all(c.startswith(f"{cat}/test/") for c in r["test"])
            assert not any("/test/" in c for c in r["banque"] | r["calib_b2"] | r["calib_b3"])


def test_proportions_20_pour_cent(manifestes):
    for lignes in manifestes.values():
        for cat in categories(manifestes):
            r = par_role(lignes, cat)
            n_train = len(r["banque"]) + len(r["calib_b2"]) + len(r["calib_b3"])
            assert len(r["calib_b2"]) + len(r["calib_b3"]) == int(0.2 * n_train)
            assert len(r["calib_b3"]) - len(r["calib_b2"]) in (0, 1)


def test_assez_d_images_pour_b3(manifestes):
    for lignes in manifestes.values():
        for cat in categories(manifestes):
            assert len(par_role(lignes, cat)["calib_b3"]) >= n_minimum(0.05)


def test_meme_test_et_memes_plis_pour_toutes_les_graines(manifestes):
    cle = lambda lignes: sorted((l["chemin"], l["label"], l["pli"]) for l in lignes if l["role"] == "test")
    ref = cle(manifestes[0])
    assert all(cle(m) == ref for m in manifestes.values())


def test_plis_stratifies_par_type_de_defaut(manifestes):
    compte = defaultdict(lambda: {"A": 0, "B": 0})
    for l in manifestes[0]:
        if l["role"] == "test":
            compte[(l["categorie"], l["type"])][l["pli"]] += 1
    for (cat, t), c in compte.items():
        assert abs(c["A"] - c["B"]) <= 1, f"{cat}/{t} : {c}"


def test_les_graines_changent_le_decoupage(manifestes):
    for cat in categories(manifestes):
        calib = [par_role(manifestes[g], cat)["calib_b3"] for g in (0, 1, 2)]
        assert calib[0] != calib[1] and calib[1] != calib[2]
