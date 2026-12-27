# M1 : API FastAPI du detecteur LightShift-PatchCore
#
#   GET  /                       interface de demonstration (fichiers de app/web/)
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
import zlib
from collections import defaultdict, deque
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
from PIL import Image, ImageChops, ImageFilter

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

DONNEES = Path(os.environ.get("LIGHTSHIFT_DONNEES", RACINE / "data" / "MVTecAD"))
MODELES = Path(os.environ.get("LIGHTSHIFT_MODELES", RACINE / "modeles"))
RESULTATS = Path(os.environ.get("LIGHTSHIFT_RESULTATS", RACINE / "results"))
INTERFACE = RACINE / "app" / "web"
MANIFESTES = Path(os.environ.get("LIGHTSHIFT_MANIFESTES", RESULTATS / "manifestes"))
# seuil de l'alerte de derive, calcule par experiments/alerte_derive.py (M3, partie d'Imane)
FICHIER_ALERTE = Path(os.environ.get("LIGHTSHIFT_SEUIL_ALERTE", RESULTATS / "alerte" / "seuil_alerte.json"))
CATEGORIES = os.environ.get("LIGHTSHIFT_CATEGORIES", "bottle,carpet,hazelnut").split(",")
ECLAIRAGES = ["reference", "gamma", "luminosite", "contraste", "temperature", "ombrage", "flou", "perspective"]

app = FastAPI(title="LightShift-PatchCore", version="1.0",
              description="Detection d'anomalies industrielles robuste aux changements d'eclairage")

# types ecrits ici : sous Windows, le type des .js depend du registre et peut etre faux
TYPES_WEB = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
             ".js": "text/javascript; charset=utf-8", ".woff": "font/woff", ".svg": "image/svg+xml"}
COTE_VUE = 768          # cote de l'image affichee : la piece entiere, plus nette que l'entree du reseau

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


def _couche(carte, seuil):
    # meme echelle que _superposer (0,5 = seuil), mais en calque transparent pose sur l'image par l'interface
    from matplotlib import colormaps
    ref = seuil if np.isfinite(seuil) and seuil > 0 else float(carte.max() or 1.0)
    v = np.clip(carte / (2 * ref), 0, 1)
    # bleu puis vert a l'approche du seuil, jaune juste apres, rouge bien au-dela
    rgba = (colormaps["turbo"](0.08 + 0.84 * v) * 255).astype(np.uint8)
    rgba[..., 3] = (np.clip((v - 0.2) / 0.3, 0, 1) * 0.72 * 255).astype(np.uint8)
    return rgba


def _cadrer(img, filtre=Image.Resampling.BICUBIC):
    # carre central entier. Le reseau n'en voit que les 224/256 du milieu : l'interface
    # pose donc les calques sur cette zone (6,25 % de marge de chaque cote)
    l, h = img.size
    c = min(l, h)
    boite = ((l - c) / 2, (h - c) / 2, (l + c) / 2, (h + c) / 2)
    return img.resize((COTE_VUE, COTE_VUE), filtre, box=boite)


def _eclairer(img, eclairage, niveau, graine=0):
    from decalages import appliquer_decalage
    if eclairage == "reference" or not niveau:
        return img
    try:
        return appliquer_decalage(img, eclairage, niveau, graine)
    except KeyError:
        raise HTTPException(422, f"eclairage non disponible : {eclairage}")


def _vue(entree, eclairage, niveau):
    # image affichee : meme decalage (meme graine) que celui applique par le Detecteur
    if isinstance(entree, str):
        img, graine = Image.open(entree).convert("RGB"), zlib.crc32(entree.encode())
    else:
        img, graine = entree, 0
    tampon = io.BytesIO()
    _cadrer(_eclairer(img, eclairage, niveau, graine)).save(tampon, format="JPEG", quality=90)
    return base64.b64encode(tampon.getvalue()).decode()


def _chemin_masque(p):
    # .../test/type/000.png -> .../ground_truth/type/000_mask.png (valable aussi sous Windows)
    m = p.parents[2] / "ground_truth" / p.parent.name / f"{p.stem}_mask.png"
    if not m.exists():
        raise HTTPException(404, "pas de masque pour cette image")
    return m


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


def _fichier_web(nom):
    p = (INTERFACE / nom).resolve()
    if INTERFACE.resolve() not in p.parents or p.suffix not in TYPES_WEB or not p.is_file():
        raise HTTPException(404, f"introuvable : {nom}")
    # no-cache : le navigateur verifie toujours s'il a la derniere version
    return Response(p.read_bytes(), media_type=TYPES_WEB[p.suffix], headers={"Cache-Control": "no-cache"})


@app.get("/", include_in_schema=False)
def accueil():
    return _fichier_web("index.html")


@app.get("/web/{fichier:path}", include_in_schema=False)
def web(fichier: str):
    return _fichier_web(fichier)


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
def image(chemin: str, taille: int = Query(256, ge=32, le=1024), masque: bool = False,
          eclairage: str = "reference", niveau: int = Query(0, ge=0, le=5)):
    p = _chemin_donnees(chemin)
    if masque:
        img = Image.open(_chemin_masque(p))
    else:
        img = _eclairer(Image.open(p).convert("RGB"), eclairage, niveau, zlib.crc32(str(p).encode()))
    img.thumbnail((taille, taille))
    tampon = io.BytesIO()
    img.save(tampon, format="PNG")
    return Response(tampon.getvalue(), media_type="image/png", headers={"Cache-Control": "max-age=3600"})


@app.get("/contour")
def contour(chemin: str):
    # trait autour du vrai defaut, dans le meme cadre que l'image affichee
    m = _cadrer(Image.open(_chemin_masque(_chemin_donnees(chemin))).convert("L"), Image.Resampling.NEAREST)
    trait = ImageChops.subtract(m.filter(ImageFilter.MaxFilter(9)), m.filter(ImageFilter.MinFilter(3)))
    calque = Image.new("RGBA", m.size, (255, 255, 255, 0))
    calque.putalpha(trait)
    tampon = io.BytesIO()
    calque.save(tampon, format="PNG")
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
    liste = [m.strip() for m in methodes.split(",") if m.strip()]
    # calcul dans un fil a part : le serveur continue a repondre pendant ce temps
    vue_nette = await run_in_threadpool(_vue, entree, eclairage, niveau)
    det = await run_in_threadpool(detecteur, categorie)
    try:
        res = await run_in_threadpool(det.predire_plusieurs, entree, liste, eclairage, niveau)
    except ValueError as e:
        raise HTTPException(422, str(e))
    vue = res.pop("_image")
    sortie = []
    for m in liste:
        r = res[m]
        _compteurs[f"decisions_{m}"] += 1
        sortie.append({"methode": m, "score": r["score"], "seuil": r["seuil"] if np.isfinite(r["seuil"]) else None,
                       "anomalie": r["anomalie"], "duree_ms": round(r["duree_ms"], 1),
                       "carte_png": _png(_superposer(vue, r["carte"], r["seuil"])),
                       "couche_png": _png(_couche(r["carte"], r["seuil"]))})
    _mesurer("predict", debut)
    return {"categorie": categorie, "eclairage": eclairage, "niveau": niveau, "image_png": _png(vue),
            "vue_jpg": vue_nette,
            "calibration": det.calibration, "resultats": sortie,
            "duree_totale_ms": round((time.perf_counter() - debut) * 1000, 1)}


@app.post("/calibrate")
async def calibrate(categorie: str = Form(...), alpha: float = Form(0.05),
                    eclairage: str = Form("reference"), niveau: int = Form(0),
                    source: str = Form("televersement"), images: List[UploadFile] = File(default=[])):
    # source = "calibration" : les images calib_b3 du manifeste (jamais celles du test)
    debut = time.perf_counter()
    det = await run_in_threadpool(detecteur, categorie)
    if source == "calibration":
        entrees = det.images_calibration
    else:
        entrees = [await _ouvrir(f) for f in images]
    try:
        res = await run_in_threadpool(det.calibrer, entrees, alpha=alpha, eclairage=eclairage, niveau=niveau)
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
    if seuil is not None and not ((seuil_alerte()[0] or {}).get("avertissements") or {}).get(categorie):
        dessus = [i + fenetre for i, d in enumerate(derives) if d > seuil]
        alerte = dessus[0] if dessus else None
    _mesurer("surveillance", debut)
    if alerte is not None:
        _compteurs["alertes"] += 1
    # une categorie dont l'alerte n'est pas fiable porte un avertissement : pas d'alerte affichee
    avertissement = ((seuil_alerte()[0] or {}).get("avertissements") or {}).get(categorie)
    return {"categorie": categorie, "eclairage": eclairage, "niveau": niveau, "changement": changement,
            "avertissement": avertissement, "fenetre": fenetre, "image_fin_fenetre": list(range(fenetre, n_images + 1)),
            "images": [os.path.relpath(c, DONNEES).replace("\\", "/") for c in flux],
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
