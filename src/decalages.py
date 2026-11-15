# Etape 4 : changements d'eclairage controles (type + severite de 1 a 5)
import numpy as np
from PIL import Image

# Valeur du parametre pour les severites 1 a 5
SEVERITES = {
    "gamma":       [1.3, 1.6, 2.0, 2.5, 3.0],
    "luminosite":  [0.85, 0.70, 0.55, 0.40, 0.30],
    "contraste":   [0.80, 0.65, 0.50, 0.35, 0.25],
    "temperature": [0.05, 0.10, 0.15, 0.20, 0.30],
    "ombrage":     [0.20, 0.35, 0.50, 0.65, 0.80],
}


def appliquer_decalage(img, type_decalage, niveau, graine=0):
    # niveau 0 : on garde l'image d'origine
    if niveau == 0 or type_decalage == "reference":
        return img

    p = SEVERITES[type_decalage][niveau - 1]
    x = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0  # valeurs entre 0 et 1

    if type_decalage == "gamma":
        x = x ** p
    elif type_decalage == "luminosite":
        x = x * p
    elif type_decalage == "contraste":
        moyenne = x.mean(axis=(0, 1), keepdims=True)
        x = (x - moyenne) * p + moyenne
    elif type_decalage == "temperature":
        x = x.copy()
        x[..., 0] = x[..., 0] * (1 + p)  # plus de rouge
        x[..., 2] = x[..., 2] * (1 - p)  # moins de bleu
    elif type_decalage == "ombrage":
        # degrade d'ombre dans une direction choisie avec la graine
        rng = np.random.default_rng(graine)
        angle = rng.uniform(0, 2 * np.pi)
        h, w = x.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        proj = np.cos(angle) * xx / w + np.sin(angle) * yy / h
        rampe = (proj - proj.min()) / (proj.max() - proj.min())
        x = x * (1 - p * rampe)[..., None]

    x = np.clip(x, 0, 1)
    return Image.fromarray((x * 255).astype(np.uint8))