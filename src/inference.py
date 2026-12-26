# M0 : moteur d'inference, seul point de contact entre les experiences et le produit
# (API, interface, Docker, mesures de cout). Il appelle les fonctions de src/ sans les modifier.
#
#   methode "vanilla"  : PatchCore d'origine, seuil fixe sur l'eclairage de reference
#   methode "B3"       : PatchCore, seuil conforme recalcule sur n images du nouvel eclairage
#   methode "B2b"      : alignement des statistiques image par image, seuil de reference
#   methode "proposee" : B2b + B3 (la methode retenue en semaine 7)
import csv
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from alignement import stats_source, transformer
from decalages import appliquer_decalage
from features import device, extraire, features_patchs, tf
from metriques import n_minimum, seuil_conforme
from metriques_pixel import carte_agrandie
from patchcore import construire_banque, decouper
from stats import derive as derive_stats

METHODES = ("vanilla", "B3", "B2b", "proposee")
MANIFESTES = "results/manifestes"


def lire_manifeste(categorie, graine=0, racine_donnees="data/MVTecAD", dossier=MANIFESTES):
    # roles figes dans protocole-v1 (fichiers d'Imane : manifeste_graine{g}.csv)
    # renvoie {role: [chemins]} et, pour le test, les etiquettes, types de defaut et plis
    fichier = Path(dossier) / f"manifeste_graine{graine}.csv"
    roles, test = {}, {"labels": [], "types": [], "plis": []}
    with open(fichier, newline="", encoding="utf-8") as f:
        for ligne in csv.DictReader(f):
            if ligne["categorie"] != categorie:
                continue
            chemin = str(Path(racine_donnees) / ligne["chemin"])
            roles.setdefault(ligne["role"], []).append(chemin)
            if ligne["role"] == "test":
                test["labels"].append(int(ligne["label"]))
                test["types"].append(ligne["type"])
                test["plis"].append(ligne["pli"])
    if not roles:
        raise ValueError(f"categorie {categorie} absente de {fichier}")
    test["labels"] = np.array(test["labels"])
    return roles, test


def _image(img):
    # accepte un chemin, une image PIL ou un tableau numpy
    if isinstance(img, (str, Path)):
        return Image.open(img).convert("RGB"), zlib.crc32(str(img).encode())
    if isinstance(img, np.ndarray):
        return Image.fromarray(img).convert("RGB"), 0
    return img.convert("RGB"), 0


def _recadrage(img):
    # image telle que le reseau la voit (Resize 256 + CenterCrop 224), pour l'affichage
    x = tf(img).permute(1, 2, 0).numpy()
    x = x * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


class Detecteur:
    def __init__(self, categorie, racine_donnees="data/MVTecAD", graine=0,
                 dossier_modeles="modeles", alpha=0.05, dossier_manifestes=MANIFESTES):
        self.categorie, self.graine, self.alpha = categorie, graine, alpha
        fichier = Path(dossier_modeles) / f"{categorie}_graine{graine}.pt"
        if fichier.exists():
            m = torch.load(fichier, map_location="cpu", weights_only=False)
        else:
            m = self._construire(racine_donnees, dossier_manifestes)
            fichier.parent.mkdir(parents=True, exist_ok=True)
            torch.save(m, fichier)
        self.banque = m["banque"].to(device)
        self.src = {k: v.to(device) for k, v in m["src"].items()}
        self.stats_layer3 = m["stats_layer3"]
        self.seuils_source = m["seuils_source"]               # {"vanilla": s, "B2b": s}
        self.images_calibration = m.get("images_calibration", [])
        self.reinitialiser_calibration()

    # ---------- construction (une fois, puis rechargee depuis modeles/) ----------

    def _construire(self, racine, dossier_manifestes):
        # memes images que les experiences : manifeste de protocole-v1 s'il existe
        if (Path(dossier_manifestes) / f"manifeste_graine{self.graine}.csv").exists():
            roles, _ = lire_manifeste(self.categorie, self.graine, racine, dossier_manifestes)
            pour_banque, calib_b3 = roles["banque"], roles["calib_b3"]
        else:
            calib, pour_banque = decouper(racine, self.categorie, graine=self.graine)
            calib_b3 = calib[len(calib) // 2:]      # meme moitie que dans les experiences
        banque, _ = construire_banque(pour_banque, 0.1, self.graine)
        src = stats_source(pour_banque)
        self.banque = banque
        self.src = {"mu_img": src["mu_img"], "sd_img": src["sd_img"]}
        f3 = self._stats_layer3([Image.open(c).convert("RGB") for c in pour_banque])
        seuils = {}
        for nom, b2 in (("vanilla", False), ("B2b", True)):
            s = self._scores([Image.open(c).convert("RGB") for c in calib_b3], b2)
            seuils[nom] = seuil_conforme(s, self.alpha)
        return {"banque": banque.cpu(), "src": {k: v.cpu() for k, v in self.src.items()},
                "stats_layer3": f3, "seuils_source": seuils, "alpha": self.alpha,
                "images_calibration": [str(Path(c).as_posix()) for c in calib_b3]}

    # ---------- calcul ----------

    @torch.no_grad()
    def _distances(self, x, b2):
        f = features_patchs(x.to(device))
        B, C, H, W = f.shape
        p = f.permute(0, 2, 3, 1).reshape(B, H * W, C)
        if b2:
            p = transformer(p, "b", self.src)
        q = p.reshape(-1, C)
        d = torch.cat([torch.cdist(q[i:i + 4096], self.banque).min(dim=1).values
                       for i in range(0, len(q), 4096)])
        return d.reshape(B, H, W).cpu().numpy()

    def _scores(self, images, b2, lot=16):
        s = []
        for i in range(0, len(images), lot):
            x = torch.stack([tf(im) for im in images[i:i + lot]])
            s.append(self._distances(x, b2).reshape(len(x), -1).max(1))
        return np.concatenate(s)

    def _decaler(self, image, eclairage, niveau):
        img, graine = _image(image)
        if eclairage and eclairage != "reference" and niveau:
            img = appliquer_decalage(img, eclairage, int(niveau), graine)
        return img

    def _seuil(self, methode):
        return {"vanilla": self.seuils_source["vanilla"], "B2b": self.seuils_source["B2b"],
                "B3": self.seuils_b3["vanilla"], "proposee": self.seuils_b3["B2b"]}[methode]

    # ---------- interface publique ----------

    def predire(self, image, methode="proposee", eclairage=None, niveau=0):
        return self.predire_plusieurs(image, [methode], eclairage, niveau)[methode]

    def predire_plusieurs(self, image, methodes=METHODES, eclairage=None, niveau=0):
        # le reseau ne tourne qu'une fois par image ; B2b n'est calcule que s'il est demande
        for m in methodes:
            if m not in METHODES:
                raise ValueError(f"methode inconnue : {m} (choix : {', '.join(METHODES)})")
        img = self._decaler(image, eclairage, niveau)
        x = tf(img)[None]
        d_par_b2 = {}
        res = {}
        for m in methodes:
            b2 = m in ("B2b", "proposee")
            t0 = time.perf_counter()
            if b2 not in d_par_b2:
                d_par_b2[b2] = self._distances(x, b2)[0]
            d = d_par_b2[b2]
            score, seuil = float(d.max()), float(self._seuil(m))
            res[m] = {"methode": m, "score": score, "seuil": seuil, "anomalie": bool(score > seuil),
                      "carte": carte_agrandie(d), "duree_ms": (time.perf_counter() - t0) * 1000}
        res["_image"] = _recadrage(img)
        return res

    def calibrer(self, images, alpha=None, eclairage=None, niveau=0):
        # B3 : seuil conforme sur n images NORMALES du nouvel eclairage
        alpha = alpha or self.alpha
        n_min = n_minimum(alpha)
        if len(images) < n_min:
            raise ValueError(f"{len(images)} images : il en faut au moins {n_min} "
                             f"pour un seuil conforme fini avec alpha = {alpha}")
        t0 = time.perf_counter()
        imgs = [self._decaler(im, eclairage, niveau) for im in images]
        self.seuils_b3 = {"vanilla": seuil_conforme(self._scores(imgs, False), alpha),
                          "B2b": seuil_conforme(self._scores(imgs, True), alpha)}
        self.calibration = {"n": len(images), "alpha": alpha, "eclairage": eclairage or "reference",
                            "niveau": int(niveau or 0), "duree_s": time.perf_counter() - t0}
        return {**self.calibration, "seuil_B3": self.seuils_b3["vanilla"],
                "seuil_proposee": self.seuils_b3["B2b"]}

    def reinitialiser_calibration(self):
        # tant qu'aucune calibration n'est faite, B3 garde le seuil de reference
        self.seuils_b3 = dict(self.seuils_source)
        self.calibration = None

    @torch.no_grad()
    def _stats_layer3(self, images, lot=16):
        m, m2 = [], []
        for i in range(0, len(images), lot):
            _, f3 = extraire(torch.stack([tf(im) for im in images[i:i + lot]]))
            m.append(f3.mean(dim=(2, 3)).cpu().numpy())
            m2.append((f3 ** 2).mean(dim=(2, 3)).cpu().numpy())
        return {"moyenne": np.concatenate(m), "moyenne_carres": np.concatenate(m2)}

    def stats_images(self, images, eclairage=None, niveau=0):
        # statistiques de layer3 image par image (pour suivre un flux d'images, alerte M3)
        return self._stats_layer3([self._decaler(im, eclairage, niveau) for im in images])

    def derive_fenetres(self, stats, fenetre=20):
        # derive de chaque fenetre glissante des "fenetre" dernieres images d'un flux
        m, m2 = stats["moyenne"], stats["moyenne_carres"]
        return [derive_depuis_stats(self.stats_layer3, {"moyenne": m[i - fenetre:i],
                                                        "moyenne_carres": m2[i - fenetre:i]})
                for i in range(fenetre, len(m) + 1)]

    def derive(self, images, eclairage=None, niveau=0):
        # ecart des statistiques de layer3 entre ces images et la banque (base de l'alerte M3)
        imgs = [self._decaler(im, eclairage, niveau) for im in images]
        return derive_depuis_stats(self.stats_layer3, self._stats_layer3(imgs))


def derive_depuis_stats(source, cible):
    # meme mesure que stats.derive (QR1), a partir des moyennes par image
    def mu_sd(s):
        mu = s["moyenne"].mean(0)
        return mu, np.sqrt(np.maximum(s["moyenne_carres"].mean(0) - mu ** 2, 0))
    return derive_stats({"layer3": mu_sd(source)}, {"layer3": mu_sd(cible)})["layer3"]
