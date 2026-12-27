# I9 : suivi MLflow des resultats des deux lots (tableaux CSV de results/).
#
# Les calculs restent faits par les scripts d'experiences (un chiffre du rapport = un CSV) ;
# ce script les range dans MLflow pour les parcourir et les comparer dans l'interface :
#   - une experience MLflow par tableau (ex. "I2 tableau principal") ;
#   - un run par ligne du tableau : colonnes de cle -> parametres, colonnes numeriques -> metriques,
#     autres colonnes (texte) -> parametres ; "confirmee"/"refutee" -> metrique 0/1 ;
#   - un run "tableau complet" par experience, avec le CSV, parametres.json et les figures du dossier ;
#   - tags : lot (imane / maroua), fichier source, commit Git.
#
#   python experiments/journaliser_mlflow.py --reinitialiser
#   mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db     (ou : docker compose up, service mlflow)
import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path

import pandas as pd

RACINE_DEPOT = Path(__file__).resolve().parents[1]

# (experience, fichier dans results/, colonnes de cle, lot)
TABLEAUX = [
    ("I2 tableau principal", "s9/tableau_principal.csv", ["configuration"], "imane"),
    ("I2 par categorie", "s9/par_categorie.csv", ["categorie", "configuration"], "imane"),
    ("I2 comparaisons", "s9/comparaisons.csv", ["test", "A", "B"], "imane"),
    ("I2 grid", "s9/grid/tableau_principal.csv", ["configuration"], "imane"),
    ("Verdicts I2", "s9/verdicts.csv", ["prediction"], "imane"),
    ("I6 QR3 par eclairage", "qr3_qr6/qr3_par_eclairage.csv", ["decalage", "configuration"], "imane"),
    ("I6 QR6", "qr3_qr6/qr6_par_categorie.csv", ["categorie", "decalage", "configuration"], "imane"),
    ("Verdict P10", "qr3_qr6/verdict_P10.csv", ["decalage"], "imane"),
    ("I6 seuils B3", "qr3_qr6/seuils_b3_par_graine.csv", ["categorie", "graine", "methode"], "imane"),
    ("I5 MVTec AD 2", "mvtec_ad2/resultats.csv", ["categorie", "methode", "eclairage"], "imane"),
    ("M3 alerte (seuils)", "alerte/choix_seuil.csv", ["categorie"], "imane"),
    ("M3 alerte (evaluation)", "alerte/evaluation.csv", ["categorie", "decalage", "severite"], "imane"),
    ("I4 ablations", "ablations/i4/tableau_ablations.csv", ["methode", "seuil"], "imane"),
    ("Verdicts I4", "ablations/i4/verdicts.csv", ["prediction"], "imane"),
    ("M7 STFPM", "baselines/stfpm_tableau.csv", ["categorie", "configuration"], "maroua"),
    ("M AdaBN", "baselines/comparaison_adabn.csv", ["categorie", "methode", "reference"], "maroua"),
    ("M6 latence GPU", "systeme/qr5_alterne_cuda.csv", ["categorie", "methode", "materiel"], "maroua"),
    ("M6 latence CPU", "systeme/qr5_alterne_cpu.csv", ["categorie", "methode", "materiel"], "maroua"),
    ("M11 courbe en n", "ablations/courbe_n/courbe_n_resume.csv", ["courbe", "methode", "alpha", "n"], "maroua"),
    ("M10 localisation", "localisation/localisation.csv", ["categorie", "decalage", "severite", "methode", "pli"], "maroua"),
]
VERDICTS = {"confirmee": 1.0, "refutee": 0.0, "true": 1.0, "false": 0.0}


def _texte(v, n=500):
    s = str(v)
    return s if len(s) <= n else s[: n - 3] + "..."


def runs_du_tableau(df, cles):
    """Chaque ligne -> (nom du run, parametres, metriques). Fonction pure (testee sans MLflow)."""
    manquantes = [c for c in cles if c not in df.columns]
    if manquantes:
        raise KeyError(f"colonnes de cle absentes : {manquantes}")
    out = []
    for _, ligne in df.iterrows():
        nom = " | ".join(str(ligne[c]) for c in cles)
        params = {c: _texte(ligne[c]) for c in cles}
        metriques = {}
        for c in df.columns:
            if c in cles:
                continue
            v = ligne[c]
            if isinstance(v, (bool,)) or str(v).strip().lower() in VERDICTS:
                metriques[c] = VERDICTS[str(v).strip().lower()]
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                if not (isinstance(v, float) and math.isnan(v)):
                    metriques[c] = float(v)
            elif pd.notna(v):
                params[c] = _texte(v)
        out.append((nom, params, metriques))
    return out


def vider(dossier):
    """Efface le CONTENU du dossier, pas le dossier : dans Docker, c'est un volume monte."""
    dossier = Path(dossier)
    if not dossier.exists():
        return
    for p in dossier.iterdir():
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p)
        else:
            p.unlink()


def commit_git():
    try:                                   # git absent (conteneur MLflow) : pas d'erreur
        r = subprocess.run(["git", "-C", str(RACINE_DEPOT), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True)
        return r.stdout.strip() or "inconnu"
    except OSError:
        return "inconnu"


def journaliser(resultats, dossier_mlruns, reinitialiser=False):
    import mlflow
    resultats, dossier_mlruns = Path(resultats), Path(dossier_mlruns).resolve()
    if reinitialiser:
        vider(dossier_mlruns)
    dossier_mlruns.mkdir(parents=True, exist_ok=True)
    # base SQLite (le stockage en simples fichiers est en maintenance dans MLflow 3)
    mlflow.set_tracking_uri(f"sqlite:///{dossier_mlruns / 'mlflow.db'}")
    commit, bilan = commit_git(), []
    for experience, fichier, cles, lot in TABLEAUX:
        chemin = resultats / fichier
        if not chemin.exists():
            print(f"  absent (saute) : results/{fichier}")
            continue
        df = pd.read_csv(chemin)
        runs = runs_du_tableau(df, cles)
        if mlflow.get_experiment_by_name(experience) is None:
            mlflow.create_experiment(experience, artifact_location=(dossier_mlruns / "artefacts" / experience).as_uri())
        mlflow.set_experiment(experience)
        tags = {"lot": lot, "fichier": f"results/{fichier}", "commit": commit}
        params_dossier = {}
        if (chemin.parent / "parametres.json").exists():
            params_dossier = {f"protocole.{k}": _texte(v) for k, v in
                              json.load(open(chemin.parent / "parametres.json")).items()}
        with mlflow.start_run(run_name="tableau complet", tags={**tags, "type": "tableau"}):
            mlflow.log_params(params_dossier)
            mlflow.log_metric("lignes", len(df))
            mlflow.log_artifact(str(chemin))
            for extra in sorted(chemin.parent.glob("*.png")) + [chemin.parent / "parametres.json"]:
                if extra.exists():
                    mlflow.log_artifact(str(extra))
        for nom, params, metriques in runs:
            with mlflow.start_run(run_name=nom, tags={**tags, "type": "ligne"}):
                mlflow.log_params({**params_dossier, **params})
                if metriques:
                    mlflow.log_metrics(metriques)
        bilan.append({"experience": experience, "fichier": f"results/{fichier}", "lot": lot, "runs": len(runs) + 1})
        print(f"  {experience} : {len(runs)} lignes")
    return pd.DataFrame(bilan)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--resultats", default=str(RACINE_DEPOT / "results"))
    ap.add_argument("--mlruns", default=str(RACINE_DEPOT / "mlruns"))
    ap.add_argument("--reinitialiser", action="store_true", help="efface mlruns/ avant (evite les doublons)")
    a = ap.parse_args()
    b = journaliser(a.resultats, a.mlruns, a.reinitialiser)
    print(b.to_string(index=False))
    print("Total :", int(b.runs.sum()), "runs dans", len(b), "experiences")
