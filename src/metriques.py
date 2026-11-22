# Etape 9 et B3 : seuil conforme et metriques
import math
import warnings

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score


def n_minimum(alpha):
    # plus petit nombre d'images normales pour que le seuil conforme existe (k <= n)
    # exemples : alpha = 0.05 -> 19 images, alpha = 0.10 -> 9 images
    return math.ceil(1 / alpha - 1e-9) - 1


def seuil_conforme(scores_normaux, alpha=0.05):
    # seuil = k-ieme plus petit score, avec k = ceil((n + 1) * (1 - alpha))
    # garantie : si les nouvelles images normales viennent de la meme distribution
    # (meme eclairage), la proportion de normales rejetees est <= alpha en moyenne.
    s = np.sort(np.asarray(scores_normaux, dtype=float))
    n = len(s)
    k = math.ceil((n + 1) * (1 - alpha) - 1e-9)   # petite marge contre les erreurs d'arrondi
    if n == 0 or k > n:
        warnings.warn(f"Seuil conforme impossible : n = {n} images, il en faut au moins "
                      f"{n_minimum(alpha)} pour alpha = {alpha}. Seuil infini (aucun rejet).")
        return float("inf")
    return float(s[k - 1])


def evaluer(labels, scores, seuil, alpha=None):
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    pred = (scores > seuil).astype(int)
    precision, rappel, _ = precision_recall_curve(labels, scores)
    f1_possibles = 2 * precision * rappel / (precision + rappel + 1e-12)
    res = {
        "auroc": roc_auc_score(labels, scores),
        "ap": average_precision_score(labels, scores),
        "f1_seuil_source": f1_score(labels, pred, zero_division=0),
        "fpr": float(pred[labels == 0].mean()),           # normales rejetees a tort
        "rappel": float(pred[labels == 1].mean()),        # defauts trouves
        "f1_oracle": float(f1_possibles.max()),           # meilleur seuil possible, pour comparer
    }
    if alpha is not None:
        res["ecart_calibration"] = res["fpr"] - alpha     # > 0 : plus de fausses alarmes que promis
    return res