# Etape 9 : seuil conforme et metriques
import math

import numpy as np
from sklearn.metrics import f1_score, precision_recall_curve, roc_auc_score


def seuil_conforme(scores_normaux, alpha=0.05):
    # k-ieme plus petit score avec k = ceil((n + 1) * (1 - alpha))
    s = np.sort(scores_normaux)
    n = len(s)
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return float(s[-1])
    return float(s[k - 1])


def evaluer(labels, scores, seuil):
    pred = (scores > seuil).astype(int)
    precision, rappel, _ = precision_recall_curve(labels, scores)
    f1_possibles = 2 * precision * rappel / (precision + rappel + 1e-12)
    return {
        "auroc": roc_auc_score(labels, scores),
        "f1_seuil_source": f1_score(labels, pred, zero_division=0),
        "fpr": float(pred[labels == 0].mean()),
        "f1_oracle": float(f1_possibles.max()),  # meilleur seuil possible, pour comparer
    }