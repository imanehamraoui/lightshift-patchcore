# Tests de B2 (alignement), B1 (coreset), du decoupage sans fuite et du scoring
# Le reseau est remplace par une version factice (voir conftest.py).
import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")

import alignement                                  # noqa: E402
import banque_invariante                           # noqa: E402
import patchcore                                   # noqa: E402
import stats                                       # noqa: E402


def features_aleatoires(n=6, p=50, c=8, graine=0, decalage=0.0, echelle=1.0):
    g = torch.Generator().manual_seed(graine)
    base = torch.randn(n, p, c, generator=g) * torch.linspace(0.5, 2.0, c) + torch.arange(c)
    return base * echelle + decalage


# ---------- B2 : alignement des statistiques ----------

def test_b2a_ramene_les_stats_cible_sur_la_source():
    src = features_aleatoires(graine=0)
    cible = features_aleatoires(graine=1, decalage=3.0, echelle=2.5)   # "nouvel eclairage"
    mu_s, sd_s = alignement.stats_globales(src)
    mu_c, sd_c = alignement.stats_globales(cible)
    out = alignement.aligner(cible, mu_c, sd_c, mu_s, sd_s)
    mu_o, sd_o = alignement.stats_globales(out)
    assert torch.allclose(mu_o, mu_s, atol=1e-4)
    assert torch.allclose(sd_o, sd_s, atol=1e-4)


def test_b2b_par_image():
    cible = features_aleatoires(graine=2, decalage=-1.0, echelle=0.3)
    src = {"mu_img": torch.zeros(1, 8), "sd_img": torch.ones(1, 8)}
    out = alignement.transformer(cible, "b", src)
    assert torch.allclose(out.mean(1), torch.zeros(6, 8), atol=1e-4)
    assert torch.allclose(out.std(1), torch.ones(6, 8), atol=1e-4)


def test_transformer_aucune_et_methode_inconnue():
    p = features_aleatoires()
    assert alignement.transformer(p, "aucune", {}) is p
    with pytest.raises(ValueError):
        alignement.transformer(p, "z", {})


def test_canal_eteint_ne_produit_pas_d_infini():
    p = features_aleatoires()
    p[..., 0] = 0.0                                         # canal "eteint" par la ReLU
    mu_c, sd_c = alignement.stats_globales(p)
    out = alignement.aligner(p, mu_c, sd_c, torch.zeros(8), torch.ones(8))
    assert torch.isfinite(out).all()


def test_ledoit_wolf_identique_a_sklearn():
    from sklearn.covariance import LedoitWolf
    rng = np.random.default_rng(0)
    q = rng.normal(size=(40, 6)) @ rng.normal(size=(6, 6))
    cov, _ = alignement.ledoit_wolf(torch.tensor(q, dtype=torch.float64))
    assert np.allclose(cov.numpy(), LedoitWolf().fit(q).covariance_, atol=1e-8)


def test_b2c_coral_ramene_la_moyenne_et_la_covariance():
    src_p = features_aleatoires(n=20, p=100, graine=3)
    q = src_p.reshape(-1, 8).double()
    src = {"mu": q.mean(0).float(), "cov": torch.cov(q.T)}
    cible = features_aleatoires(n=20, p=100, graine=4, decalage=2.0, echelle=1.7)
    out = alignement.transformer(cible, "c", src, alignement.cible_coral(cible, src))
    o = out.reshape(-1, 8).double()
    assert torch.allclose(o.mean(0).float(), src["mu"], atol=1e-3)
    # covariance proche de la source (pas exacte : retrecissement de Ledoit-Wolf)
    ecart = (torch.cov(o.T) - src["cov"]).norm() / src["cov"].norm()
    assert ecart < 0.25


def test_scores_patchs_nul_si_les_patchs_sont_dans_la_banque():
    p = features_aleatoires(n=3, p=10)
    banque = p.reshape(-1, 8)
    # cdist passe par un produit matriciel (> 25 lignes) : petite erreur d'arrondi possible
    assert (alignement.scores_patchs(p, banque) < 0.05).all()
    assert (alignement.scores_patchs(p + 5.0, banque) > 1).all()


# ---------- coreset (PatchCore et B1) ----------

def test_coreset_patchcore_taille_et_lignes_existantes():
    x = torch.randn(500, 16)
    c = patchcore.coreset_glouton(x, ratio=0.1)
    assert c.shape == (50, 16)
    assert all(any(torch.equal(r, l) for l in x) for r in c[:5])


def test_coreset_b1_meme_budget_et_reproductible():
    x = torch.randn(400, 16)
    a = banque_invariante.coreset(x, 40, graine=0)
    b = banque_invariante.coreset(x, 40, graine=0)
    assert a.shape == (40, 16)
    assert torch.equal(a, b)
    assert len({tuple(r.tolist()) for r in a}) == 40          # pas de doublon


def test_augmentations_b1_seulement_niveaux_de_validation():
    d = banque_invariante.tirer_decalages(list(range(200)))
    assert {n for _, n in d} <= {2, 4}                       # jamais 1, 3, 5 (test)
    assert d == banque_invariante.tirer_decalages(list(range(200)))


# ---------- donnees : decoupage sans fuite ----------

@pytest.fixture
def faux_mvtec(tmp_path):
    img = Image.fromarray(np.full((16, 16, 3), 128, dtype=np.uint8))
    for dossier, n in [("train/good", 25), ("test/good", 4), ("test/crack", 3)]:
        d = tmp_path / "cat" / dossier
        d.mkdir(parents=True)
        for i in range(n):
            img.save(d / f"{i:03d}.png")
    return str(tmp_path)


def test_decouper_sans_fuite(faux_mvtec):
    calib, banque = patchcore.decouper(faux_mvtec, "cat")
    assert len(calib) == 5 and len(banque) == 20                     # 20 % / 80 %
    assert not set(calib) & set(banque)
    chemins_test, labels = patchcore.lister_test(faux_mvtec, "cat")
    assert not set(chemins_test) & set(calib + banque)
    assert patchcore.decouper(faux_mvtec, "cat") == (calib, banque)  # graine fixe


def test_lister_test_etiquettes(faux_mvtec):
    chemins, labels = patchcore.lister_test(faux_mvtec, "cat")
    assert len(chemins) == 7
    assert labels.sum() == 3                                       # 3 defauts (crack)


def test_scores_de_bout_en_bout(faux_mvtec):
    calib, banque_img = patchcore.decouper(faux_mvtec, "cat")
    banque, n = patchcore.construire_banque(banque_img, ratio=0.5)
    assert banque.shape[0] == n // 2
    s = patchcore.scores_de(calib, banque)
    assert s.shape == (len(calib),) and np.isfinite(s).all()


# ---------- QR1 : derive des statistiques ----------

def test_derive_nulle_si_rien_ne_change():
    rng = np.random.default_rng(0)
    src = {"layer2": (rng.normal(size=10), rng.uniform(0.5, 2, 10))}
    d = stats.derive(src, src)
    assert d["layer2"] == 0.0 and d["layer2_canaux_ignores"] == 0


def test_derive_augmente_avec_le_decalage():
    mu, sd = np.zeros(10), np.ones(10)
    src = {"layer2": (mu, sd)}
    petit = stats.derive(src, {"layer2": (mu + 0.5, sd)})["layer2"]
    grand = stats.derive(src, {"layer2": (mu + 2.0, sd * 2)})["layer2"]
    assert 0 < petit < grand
