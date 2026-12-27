import sys
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "experiments"))
import journaliser_mlflow as j  # noqa: E402


def test_cles_params_metriques():
    df = pd.DataFrame({"configuration": ["vanilla", "B2b + B3"], "f1": [0.951, 0.964], "fpr": [0.318, np.nan],
                       "note": ["a", "b"]})
    runs = j.runs_du_tableau(df, ["configuration"])
    nom, params, met = runs[1]
    assert nom == "B2b + B3"
    assert params == {"configuration": "B2b + B3", "note": "b"}
    assert met == {"f1": 0.964}                      # NaN ignore


def test_verdicts_en_metrique():
    df = pd.DataFrame({"prediction": ["P1", "P2"], "mesure": ["x", "y"], "confirmee": ["refutee", "confirmee"]})
    runs = j.runs_du_tableau(df, ["prediction"])
    assert runs[0][2] == {"confirmee": 0.0} and runs[1][2] == {"confirmee": 1.0}
    assert runs[0][1]["mesure"] == "x"


def test_cle_absente():
    try:
        j.runs_du_tableau(pd.DataFrame({"a": [1]}), ["b"])
    except KeyError:
        return
    raise AssertionError("une cle absente doit lever KeyError")


def test_tous_les_tableaux_du_depot_se_lisent():
    # chaque tableau present dans results/ a bien ses colonnes de cle
    for _, fichier, cles, _ in j.TABLEAUX:
        p = RACINE / "results" / fichier
        if p.exists():
            assert len(j.runs_du_tableau(pd.read_csv(p), cles)) > 0, fichier


def test_vider_garde_le_dossier(tmp_path):
    # dans Docker, mlruns/ est un volume : on vide son contenu sans supprimer le dossier
    (tmp_path / "artefacts" / "x").mkdir(parents=True)
    (tmp_path / "mlflow.db").write_text("base")
    j.vider(tmp_path)
    assert tmp_path.exists() and list(tmp_path.iterdir()) == []
    j.vider(tmp_path / "absent")                     # dossier absent : pas d'erreur
