# M1 : API FastAPI du detecteur LightShift-PatchCore
#
#   GET  /health                 etat du service
#   GET  /categories             categories disponibles et etat de leur calibration
#   GET  /exemples/{categorie}   images de test du manifeste (pour la demonstration)
#   GET  /image                  une image du jeu de donnees (miniature)
#   POST /predict                score, decision et carte d'une image, pour une ou plusieurs methodes
#   POST /calibrate              B3 : nouveau seuil a partir de n images normales du nouvel eclairage
#   POST /reinitialiser          revient au seuil de l'eclairage de reference
#   POST /surveillance           derive de layer3 sur un flux d'images (base de l'alerte M3)
#   GET  /resultats              liste des tableaux de results/ ; /resultats/fichier : un tableau
#   GET  /metrics                compteurs et latences du service
#
# L'API ne fait aucun calcul elle-meme : tout passe par src/inference.py (Detecteur).
import base64
import io
import json
import os
import sys
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import Response
from PIL import Image

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

DONNEES = Path(os.environ.get("LIGHTSHIFT_DONNEES", RACINE / "data" / "MVTecAD"))
MODELES = Path(os.environ.get("LIGHTSHIFT_MODELES", RACINE / "modeles"))
RESULTATS = Path(os.environ.get("LIGHTSHIFT_RESULTATS", RACINE / "results"))
MANIFESTES = Path(os.environ.get("LIGHTSHIFT_MANIFESTES", RESULTATS / "manifestes"))
# seuil de l'alerte de derive, calcule par experiments/alerte_derive.py (M3, partie d'Imane)
FICHIER_ALERTE = Path(os.environ.get("LIGHTSHIFT_SEUIL_ALERTE", RESULTATS / "alerte" / "seuil_alerte.json"))
CATEGORIES = os.environ.get("LIGHTSHIFT_CATEGORIES", "bottle,carpet,hazelnut").split(",")
ECLAIRAGES = ["reference", "gamma", "luminosite", "contraste", "temperature", "ombrage", "flou", "perspective"]

app = FastAPI(title="LightShift-PatchCore", version="1.0",
              description="Detection d'anomalies industrielles robuste aux changements d'eclairage")

_detecteurs, _verrou = {}, threading.Lock()
_compteurs = defaultdict(int)
_latences = defaultdict(lambda: deque(maxlen=500))


def detecteur(categorie):
    # un Detecteur par categorie, cree au premier appel puis garde en memoire
    if categorie not in CATEGORIES:
        raise HTTPException(404, f"categorie inconnue : {categorie} (choix : {', '.join(CATEGORIES)})")
    with _verrou:
        if categorie not in _detecteurs:
            from inference import Detecteur
            _detecteurs[categorie] = Detecteur(categorie, str(DONNEES), dossier_modeles=str(MODELES),
                                               dossier_manifestes=str(MANIFESTES))
        return _detecteurs[categorie]


def _mesurer(nom, debut):
    _compteurs[nom] += 1
    _latences[nom].append((time.perf_counter() - debut) * 1000)


def _chemin_donnees(relatif):
    # une image du jeu de donnees, sans jamais sortir du dossier des donnees
    p = (DONNEES / relatif).resolve()
    if not str(p).startswith(str(DONNEES.resolve())) or not p.is_file():
        raise HTTPException(404, f"image introuvable : {relatif}")
    return p


async def _ouvrir(fichier: UploadFile):
    try:
        return Image.open(io.BytesIO(await fichier.read())).convert("RGB")
    except Exception:
        raise HTTPException(422, f"fichier illisible : {fichier.filename}")


def _png(tableau):
    tampon = io.BytesIO()
    Image.fromarray(tableau).save(tampon, format="PNG")
    return base64.b64encode(tampon.getvalue()).decode()


def _superposer(image, carte, seuil):
    # carte coloree par-dessus l'image ; meme echelle pour toutes les methodes :
    # 0 = rien, 0,5 = exactement le seuil de decision, 1 = deux fois le seuil
    from matplotlib import colormaps
    ref = seuil if np.isfinite(seuil) and seuil > 0 else float(carte.max() or 1.0)
    v = np.clip(carte / (2 * ref), 0, 1)
    couleur = colormaps["inferno"](v)[..., :3]
    poids = np.clip((v - 0.15) / 0.35, 0, 1)[..., None] * 0.65      # le fond reste lisible
    mel = image / 255.0 * (1 - poids) + couleur * poids
    return (mel * 255).astype(np.uint8)


def seuil_alerte():
    if not FICHIER_ALERTE.exists():
        return None, None
    d = json.loads(FICHIER_ALERTE.read_text(encoding="utf-8"))
    return d, d.get("fenetre", 20)


def _seuil_alerte_categorie(categorie):
    d, fenetre = seuil_alerte()
    if d is None:
        return None, 20
    if "seuils" in d:
        return d["seuils"].get(categorie, d.get("seuil")), fenetre
    return d.get("seuil"), fenetre


@app.get("/health")
def health():
    from features import device
    return {"statut": "ok", "appareil": device, "categories": CATEGORIES,
            "categories_chargees": sorted(_detecteurs), "alerte_disponible": FICHIER_ALERTE.exists()}


@app.get("/categories")
def categories():
    out = []
    for c in CATEGORIES:
        d = _detecteurs.get(c)
        out.append({"categorie": c, "chargee": d is not None,
                    "modele_disponible": (MODELES / f"{c}_graine0.pt").exists(),
                    "seuils_reference": d.seuils_source if d else None,
                    "calibration": d.calibration if d else None,
                    "seuils_actuels": d.seuils_b3 if d else None})
    return out


@app.get("/exemples/{categorie}")
def exemples(categorie: str):
    from inference import lire_manifeste
    if categorie not in CATEGORIES:
        raise HTTPException(404, f"categorie inconnue : {categorie}")
    try:
        roles, test = lire_manifeste(categorie, 0, str(DONNEES), str(MANIFESTES))
        chemins = roles["test"]
        labels, types = test["labels"], test["types"]
    except (FileNotFoundError, ValueError):
        dossier = DONNEES / categorie / "test"
        chemins = sorted(str(p) for p in dossier.glob("*/*.png"))
        types = [Path(c).parent.name for c in chemins]
        labels = [0 if t == "good" else 1 for t in types]
    return [{"chemin": os.path.relpath(c, DONNEES).replace("\\", "/"), "label": int(l), "type": t}
            for c, l, t in zip(chemins, labels, types)]


@app.get("/image")
def image(chemin: str, taille: int = Query(256, ge=32, le=1024), masque: bool = False):
    p = _chemin_donnees(chemin)
    if masque:
        p = Path(str(p).replace("/test/", "/ground_truth/").replace(".png", "_mask.png"))
        if not p.exists():
            raise HTTPException(404, "pas de masque pour cette image")
    img = Image.open(p)
    img.thumbnail((taille, taille))
    tampon = io.BytesIO()
    img.save(tampon, format="PNG")
    return Response(tampon.getvalue(), media_type="image/png")


@app.post("/predict")
async def predict(categorie: str = Form(...), methodes: str = Form("vanilla,proposee"),
                  eclairage: str = Form("reference"), niveau: int = Form(0),
                  chemin: Optional[str] = Form(None), image: Optional[UploadFile] = File(None)):
    debut = time.perf_counter()
    if eclairage not in ECLAIRAGES or not 0 <= niveau <= 5:
        raise HTTPException(422, f"eclairage ou niveau invalide (eclairages : {', '.join(ECLAIRAGES)} ; niveau 0 a 5)")
    if image is not None:
        entree = await _ouvrir(image)
    elif chemin:
        entree = str(_chemin_donnees(chemin))
    else:
        raise HTTPException(422, "envoyer une image ou un chemin du jeu de donnees")
    det = detecteur(categorie)
    liste = [m.strip() for m in methodes.split(",") if m.strip()]
    try:
        res = det.predire_plusieurs(entree, liste, eclairage, niveau)
    except ValueError as e:
        raise HTTPException(422, str(e))
    vue = res.pop("_image")
    sortie = []
    for m in liste:
        r = res[m]
        _compteurs[f"decisions_{m}"] += 1
        sortie.append({"methode": m, "score": r["score"], "seuil": r["seuil"] if np.isfinite(r["seuil"]) else None,
                       "anomalie": r["anomalie"], "duree_ms": round(r["duree_ms"], 1),
                       "carte_png": _png(_superposer(vue, r["carte"], r["seuil"]))})
    _mesurer("predict", debut)
    return {"categorie": categorie, "eclairage": eclairage, "niveau": niveau, "image_png": _png(vue),
            "calibration": det.calibration, "resultats": sortie,
            "duree_totale_ms": round((time.perf_counter() - debut) * 1000, 1)}


@app.post("/calibrate")
async def calibrate(categorie: str = Form(...), alpha: float = Form(0.05),
                    eclairage: str = Form("reference"), niveau: int = Form(0),
                    source: str = Form("televersement"), images: List[UploadFile] = File(default=[])):
    # source = "calibration" : les images calib_b3 du manifeste (jamais celles du test)
    debut = time.perf_counter()
    det = detecteur(categorie)
    if source == "calibration":
        entrees = det.images_calibration
    else:
        entrees = [await _ouvrir(f) for f in images]
    try:
        res = det.calibrer(entrees, alpha=alpha, eclairage=eclairage, niveau=niveau)
    except ValueError as e:
        raise HTTPException(422, str(e))
    _mesurer("calibrate", debut)
    return res


@app.post("/reinitialiser")
def reinitialiser(categorie: str = Form(...)):
    det = detecteur(categorie)
    det.reinitialiser_calibration()
    return {"categorie": categorie, "seuils": det.seuils_b3}


@app.post("/surveillance")
def surveillance(categorie: str = Form(...), eclairage: str = Form("ombrage"), niveau: int = Form(3),
                 changement: int = Form(30), n_images: int = Form(70)):
    # flux simule : images normales sous l'eclairage de reference, puis a partir de l'image
    # "changement", sous le nouvel eclairage. On suit la derive de layer3 sur une fenetre glissante.
    debut = time.perf_counter()
    det = detecteur(categorie)
    from inference import lire_manifeste
    try:
        roles, test = lire_manifeste(categorie, 0, str(DONNEES), str(MANIFESTES))
        normales = roles["calib_b2"] + [c for c, l in zip(roles["test"], test["labels"]) if l == 0]
    except (FileNotFoundError, ValueError):
        normales = sorted(str(p) for p in (DONNEES / categorie / "test" / "good").glob("*.png"))
    if not normales:
        raise HTTPException(404, "aucune image normale disponible pour simuler le flux")
    rng = np.random.default_rng(0)
    flux = [normales[i] for i in rng.integers(len(normales), size=n_images)]
    seuil, fenetre = _seuil_alerte_categorie(categorie)
    avant = det.stats_images(flux[:changement])
    apres = det.stats_images(flux[changement:], eclairage, niveau)
    stats = {k: np.concatenate([avant[k], apres[k]]) for k in avant}
    derives = det.derive_fenetres(stats, fenetre)
    alerte = None
    if seuil is not None:
        dessus = [i + fenetre for i, d in enumerate(derives) if d > seuil]
        alerte = dessus[0] if dessus else None
    _mesurer("surveillance", debut)
    if alerte is not None:
        _compteurs["alertes"] += 1
    return {"categorie": categorie, "eclairage": eclairage, "niveau": niveau, "changement": changement,
            "fenetre": fenetre, "image_fin_fenetre": list(range(fenetre, n_images + 1)),
            "derive": [float(d) for d in derives], "seuil_alerte": seuil, "image_alerte": alerte,
            "delai": (alerte - changement) if alerte is not None and alerte >= changement else None,
            "fausse_alerte": alerte is not None and alerte < changement}


@app.get("/resultats")
def resultats():
    return sorted(str(p.relative_to(RESULTATS)).replace("\\", "/")
                  for p in RESULTATS.rglob("*") if p.suffix in (".csv", ".png") and "cache" not in p.parts)


@app.get("/resultats/{fichier:path}")
def resultat(fichier: str):
    p = (RESULTATS / fichier).resolve()
    if not str(p).startswith(str(RESULTATS.resolve())) or not p.is_file():
        raise HTTPException(404, f"introuvable : {fichier}")
    if p.suffix == ".png":
        return Response(p.read_bytes(), media_type="image/png")
    import pandas as pd
    return json.loads(pd.read_csv(p).to_json(orient="records"))


@app.get("/metrics")
def metrics():
    lat = {k: {"n": len(v), "mediane_ms": round(float(np.median(v)), 1),
               "p95_ms": round(float(np.percentile(v, 95)), 1)} for k, v in _latences.items() if v}
    return {"compteurs": dict(_compteurs), "latences": lat,
            "calibrations": {c: d.calibration for c, d in _detecteurs.items()},
            "seuil_alerte": seuil_alerte()[0]}
