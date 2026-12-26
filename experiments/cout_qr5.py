# M6 : QR5, cout de chaque methode
#  - latence d'UNE image (lot de 1), apres 10 passages d'echauffement, sur 100 repetitions :
#    mediane et p95, sur CPU et sur GPU s'il existe
#  - memoire : taille de la banque, memoire totale du processus (pic), memoire GPU (pic)
#  - temps de calibration B3 (20 images)
# Le Detecteur est celui de l'API : on mesure exactement ce que le produit execute.
import argparse
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inference import Detecteur                     # noqa: E402
from features import device                          # noqa: E402
from patchcore import lister_test                    # noqa: E402

CATEGORIES = ["bottle", "carpet", "hazelnut"]


def mesurer(det, image, methode, repetitions=100, echauffement=10):
    for _ in range(echauffement):
        det.predire(image, methode)
    temps = []
    for _ in range(repetitions):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        det.predire(image, methode)
        if device == "cuda":
            torch.cuda.synchronize()
        temps.append((time.perf_counter() - t0) * 1000)
    return np.median(temps), np.percentile(temps, 95)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--donnees", default="data/MVTecAD")
    ap.add_argument("--modeles", default="modeles")
    ap.add_argument("--resultats", default="results")
    ap.add_argument("--manifestes", default="results/manifestes")
    ap.add_argument("--repetitions", type=int, default=100)
    args = ap.parse_args()

    materiel = torch.cuda.get_device_name(0) if device == "cuda" else platform.processor() or "CPU"
    lignes = []
    for cat in CATEGORIES:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        det = Detecteur(cat, args.donnees, dossier_modeles=args.modeles,
                        dossier_manifestes=args.manifestes)
        chemins, _ = lister_test(args.donnees, cat)
        image = chemins[0]
        # 20 images de calib_b3 (21 a 39 selon la categorie) ; repli sur le test pour un petit jeu d'essai
        calib = det.images_calibration[:20] if len(det.images_calibration) >= 19 else chemins[:20]
        t0 = time.perf_counter()
        det.calibrer(calib)
        t_calib = time.perf_counter() - t0
        banque_mo = det.banque.numel() * det.banque.element_size() / 1e6
        for methode in ("vanilla", "B3", "B2b", "proposee"):
            med, p95 = mesurer(det, image, methode, args.repetitions)
            lignes.append({"categorie": cat, "methode": methode, "materiel": device,
                           "modele_materiel": materiel, "latence_mediane_ms": round(med, 1),
                           "latence_p95_ms": round(p95, 1), "memoire_banque_mo": round(banque_mo, 1),
                           "patchs_banque": len(det.banque),
                           "calibration_20_images_s": round(t_calib, 2) if methode in ("B3", "proposee") else 0.0})
            print(lignes[-1])
        if device == "cuda":
            pic_gpu = torch.cuda.max_memory_allocated() / 1e6
            for l in lignes[-4:]:
                l["pic_memoire_gpu_mo"] = round(pic_gpu, 1)
        del det
    pic_ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024     # Linux : en ko
    df = pd.DataFrame(lignes)
    df["pic_memoire_processus_mo"] = round(pic_ram, 1)
    # B1 a la meme taille de banque que vanilla (budget egal) : meme latence et meme memoire
    sortie = Path(args.resultats) / "systeme" / f"qr5_{device}.csv"
    sortie.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(sortie, index=False)
    print(df.to_string(index=False))
