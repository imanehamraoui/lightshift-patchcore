# Tests de l'API (M1) avec un Detecteur factice : on verifie les routes, les refus et le format
# des reponses sans charger WideResNet. L'integration avec les vrais modeles est testee a part.
import io

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient   # noqa: E402

import api.main as api                        # noqa: E402


class FauxDetecteur:
    def __init__(self):
        self.seuils_source = {"vanilla": 1.0, "B2b": 1.0}
        self.reinitialiser_calibration()
        self.images_calibration = ["x"] * 21

    def reinitialiser_calibration(self):
        self.seuils_b3, self.calibration = dict(self.seuils_source), None

    def predire_plusieurs(self, image, methodes, eclairage=None, niveau=0):
        res = {m: {"methode": m, "score": 2.0 if m == "vanilla" else 0.5, "seuil": 1.0,
                   "anomalie": m == "vanilla", "carte": np.ones((224, 224)), "duree_ms": 1.0} for m in methodes}
        res["_image"] = np.zeros((224, 224, 3), np.uint8)
        return res

    def calibrer(self, images, alpha=0.05, eclairage=None, niveau=0):
        if len(images) < 19:
            raise ValueError(f"{len(images)} images : il en faut au moins 19")
        self.calibration = {"n": len(images), "alpha": alpha, "eclairage": eclairage, "niveau": niveau, "duree_s": 0.1}
        return {**self.calibration, "seuil_B3": 1.5, "seuil_proposee": 1.2}

    def stats_images(self, images, eclairage=None, niveau=0):
        v = np.full((len(images), 4), 1.0 if eclairage else 0.0)
        return {"moyenne": v, "moyenne_carres": v ** 2 + 1}

    def derive_fenetres(self, stats, fenetre=20):
        m = stats["moyenne"][:, 0]
        return [float(m[i - fenetre:i].mean()) for i in range(fenetre, len(m) + 1)]


@pytest.fixture
def client(monkeypatch, tmp_path):
    faux = FauxDetecteur()
    monkeypatch.setattr(api, "detecteur", lambda c: faux)
    (tmp_path / "bottle" / "test" / "good").mkdir(parents=True)
    Image.new("RGB", (64, 64)).save(tmp_path / "bottle" / "test" / "good" / "000.png")
    monkeypatch.setattr(api, "DONNEES", tmp_path)
    monkeypatch.setattr(api, "MANIFESTES", tmp_path / "pas_de_manifeste")
    monkeypatch.setattr(api, "FICHIER_ALERTE", tmp_path / "seuil.json")
    return TestClient(api.app)


def png():
    b = io.BytesIO()
    Image.new("RGB", (64, 64), (120, 100, 80)).save(b, format="PNG")
    return b.getvalue()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["statut"] == "ok"


def test_predict_deux_methodes(client):
    r = client.post("/predict", data={"categorie": "bottle", "methodes": "vanilla,proposee",
                                      "eclairage": "ombrage", "niveau": 3},
                    files={"image": ("a.png", png(), "image/png")})
    assert r.status_code == 200
    res = {x["methode"]: x for x in r.json()["resultats"]}
    assert res["vanilla"]["anomalie"] and not res["proposee"]["anomalie"]
    assert res["proposee"]["carte_png"] and r.json()["image_png"]


def test_predict_depuis_le_jeu_de_donnees(client):
    r = client.post("/predict", data={"categorie": "bottle", "chemin": "bottle/test/good/000.png"})
    assert r.status_code == 200


def test_predict_refuse_un_chemin_hors_donnees(client):
    r = client.post("/predict", data={"categorie": "bottle", "chemin": "../../etc/passwd"})
    assert r.status_code == 404


def test_predict_refuse_un_eclairage_inconnu(client):
    r = client.post("/predict", data={"categorie": "bottle", "eclairage": "neon", "niveau": 2},
                    files={"image": ("a.png", png(), "image/png")})
    assert r.status_code == 422


def test_calibrate_refuse_trop_peu_d_images(client):
    files = [("images", (f"{i}.png", png(), "image/png")) for i in range(5)]
    r = client.post("/calibrate", data={"categorie": "bottle"}, files=files)
    assert r.status_code == 422 and "19" in r.json()["detail"]


def test_calibrate_avec_les_images_du_protocole(client):
    r = client.post("/calibrate", data={"categorie": "bottle", "source": "calibration", "eclairage": "gamma", "niveau": 3})
    assert r.status_code == 200 and r.json()["n"] == 21


def test_surveillance_sans_seuil_d_alerte(client):
    r = client.post("/surveillance", data={"categorie": "bottle", "changement": 30, "n_images": 50})
    d = r.json()
    assert r.status_code == 200 and d["seuil_alerte"] is None and d["image_alerte"] is None
    assert len(d["derive"]) == 50 - 20 + 1


def test_surveillance_avec_seuil_d_alerte(client, tmp_path):
    (tmp_path / "seuil.json").write_text('{"fenetre": 20, "seuil": 0.5}')
    d = client.post("/surveillance", data={"categorie": "bottle", "changement": 30, "n_images": 50}).json()
    assert d["image_alerte"] is not None and d["image_alerte"] >= 30 and not d["fausse_alerte"]


def test_metrics(client):
    client.post("/predict", data={"categorie": "bottle", "chemin": "bottle/test/good/000.png"})
    m = client.get("/metrics").json()
    assert m["compteurs"]["predict"] >= 1 and "predict" in m["latences"]


# ---------- interface web ----------

def test_accueil_et_fichiers_de_l_interface(client):
    r = client.get("/")
    assert r.status_code == 200 and "LightShift" in r.text
    # chaque fichier cite dans la page est servi, avec le bon type
    for nom, genre in [("style.css", "text/css"), ("outils.js", "text/javascript"), ("inspection.js", "text/javascript"),
                       ("surveillance.js", "text/javascript"), ("resultats.js", "text/javascript"),
                       ("polices/inter-Regular.woff", "font/woff")]:
        f = client.get(f"/web/{nom}")
        assert f.status_code == 200 and f.headers["content-type"].startswith(genre), nom


def test_l_interface_ne_sert_pas_les_autres_fichiers(client):
    assert client.get("/web/..%2Fapp.py").status_code == 404
    assert client.get("/web/polices/LICENCE.txt").status_code == 404


def test_predict_renvoie_la_vue_et_les_calques(client):
    import base64
    r = client.post("/predict", data={"categorie": "bottle", "chemin": "bottle/test/good/000.png",
                                      "eclairage": "luminosite", "niveau": 5}).json()
    vue = Image.open(io.BytesIO(base64.b64decode(r["vue_jpg"])))
    calque = Image.open(io.BytesIO(base64.b64decode(r["resultats"][0]["couche_png"])))
    assert vue.size == (api.COTE_VUE, api.COTE_VUE) and calque.mode == "RGBA"


def test_image_avec_eclairage_vraiment_applique(client, tmp_path):
    Image.new("RGB", (64, 64), (200, 200, 200)).save(tmp_path / "bottle" / "test" / "good" / "001.png")
    lire = lambda u: np.asarray(Image.open(io.BytesIO(client.get(u).content)).convert("RGB")).mean()  # noqa: E731
    base = "/image?chemin=bottle/test/good/001.png"
    assert lire(base) == 200 and abs(lire(base + "&eclairage=luminosite&niveau=5") - 60) < 2


def test_contour_du_defaut(client, tmp_path):
    for d in ("test", "ground_truth"):
        (tmp_path / "bottle" / d / "casse").mkdir(parents=True)
    Image.new("RGB", (64, 64)).save(tmp_path / "bottle" / "test" / "casse" / "000.png")
    m = np.zeros((64, 64), np.uint8)
    m[24:40, 24:40] = 255
    Image.fromarray(m).save(tmp_path / "bottle" / "ground_truth" / "casse" / "000_mask.png")
    a = np.asarray(Image.open(io.BytesIO(client.get("/contour?chemin=bottle/test/casse/000.png").content)))[..., 3]
    assert a.max() == 255 and a[0, 0] == 0 and a[336, 336] == 0      # un trait, pas une tache
    assert client.get("/contour?chemin=bottle/test/good/000.png").status_code == 404


def test_surveillance_avec_avertissement(client, tmp_path):
    # une alerte non fiable (grid) n'est pas declenchee, et le message est renvoye
    (tmp_path / "seuil.json").write_text('{"fenetre": 20, "seuils": {"bottle": 0.5}, "avertissements": {"bottle": "non fiable"}}')
    d = client.post("/surveillance", data={"categorie": "bottle", "changement": 30, "n_images": 50}).json()
    assert d["avertissement"] == "non fiable" and d["image_alerte"] is None
