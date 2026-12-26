# Etape 4 : changements d'eclairage controles (type + severite de 1 a 5)
import numpy as np
from PIL import Image, ImageFilter

# Valeur du parametre pour les severites 1 a 5
SEVERITES = {
    "gamma":       [1.3, 1.6, 2.0, 2.5, 3.0],
    "luminosite":  [0.85, 0.70, 0.55, 0.40, 0.30],
    "contraste":   [0.80, 0.65, 0.50, 0.35, 0.25],
    "temperature": [0.05, 0.10, 0.15, 0.20, 0.30],
    "ombrage":     [0.20, 0.35, 0.50, 0.65, 0.80],
}


# QR6 : decalages NON photometriques (limites de la methode).
# Ils sont dans un dictionnaire a part pour ne pas changer les boucles "for t in SEVERITES"
# ni les familles d'augmentation de B1.
#  - flou : ecart-type du flou gaussien, en pixels d'une image de 224 pixels
#  - perspective : deplacement maximal des coins, en fraction de la taille de l'image
AUTRES = {
    "flou":        [0.5, 1.0, 1.5, 2.0, 3.0],
    "perspective": [0.02, 0.04, 0.06, 0.08, 0.10],
}


def _flou(img, p):
    rayon = p * min(img.size) / 224.0          # meme flou relatif quelle que soit la taille
    return img.filter(ImageFilter.GaussianBlur(radius=rayon))


def _perspective(img, p, graine):
    # chaque coin bouge au hasard d'au plus p * taille (reproductible avec la graine)
    rng = np.random.default_rng(graine)
    w, h = img.size
    dep = rng.uniform(-p, p, size=(4, 2)) * np.array([w, h])
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=float)
    dst = src + dep
    # coefficients de la transformation (sortie -> entree), comme le demande PIL
    a = []
    b = []
    for (x, y), (u, v) in zip(dst, src):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    coef = np.linalg.solve(np.array(a), np.array(b))
    return img.transform((w, h), Image.PERSPECTIVE, tuple(coef), Image.BILINEAR)


def appliquer_decalage(img, type_decalage, niveau, graine=0):
    # niveau 0 : on garde l'image d'origine
    if niveau == 0 or type_decalage == "reference":
        return img

    if type_decalage in AUTRES:
        p = AUTRES[type_decalage][niveau - 1]
        img = img.convert("RGB")
        return _flou(img, p) if type_decalage == "flou" else _perspective(img, p, graine)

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