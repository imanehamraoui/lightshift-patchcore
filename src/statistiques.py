# I2 : intervalles de confiance et tests apparies
#
# Unite statistique = l'IMAGE ORIGINALE. Une meme image apparait sous plusieurs
# eclairages et plusieurs graines : ces lignes ne sont pas independantes. On tire donc
# les images (avec remise), et on garde ensemble toutes leurs lignes (eclairages,
# graines, configurations). C'est le "bootstrap par image".
#
# Format attendu pour une configuration (ex. "B2b + B3") :
#   {categorie: {"labels": [N], "pred": [K, N] (0/1), "score": [K, N]}}
# avec N images de test et K = graines x eclairages (memes K pour toutes les configurations).
import numpy as np
from scipy.stats import wilcoxon

METRIQUES = ["f1", "fpr", "rappel", "manques", "auroc"]


def _poids(labels, n_bootstrap, rng):
    # tirage stratifie : autant de normales et de defauts que dans le test d'origine
    n = len(labels)
    w = np.zeros((n, n_bootstrap), dtype=np.float32)
    for classe in (0, 1):
        idx = np.flatnonzero(labels == classe)
        tir = rng.choice(idx, size=(len(idx), n_bootstrap), replace=True)
        for b in range(n_bootstrap):
            w[:, b] += np.bincount(tir[:, b], minlength=n)
    return w


def _metriques_categorie(d, w):
    # metriques moyennees sur les K lignes, pour chaque tirage (colonnes de w) : {nom: [B]}
    lab = d["labels"].astype(np.float32)
    pred = d["pred"].astype(np.float32)                         # [K, N]
    wp, wn = w * lab[:, None], w * (1 - lab)[:, None]           # [N, B]
    vp = pred @ wp                                               # vrais positifs [K, B]
    fp = pred @ wn                                               # fausses alarmes [K, B]
    n_pos, n_neg = wp.sum(0), wn.sum(0)                          # [B]
    fn = n_pos - vp
    res = {
        "fpr": (fp / n_neg).mean(0),
        "rappel": (vp / n_pos).mean(0),
        "f1": (2 * vp / np.maximum(2 * vp + fp + fn, 1e-12)).mean(0),
        "manques": fn.mean(0),                                   # defauts manques par eclairage
    }
    # AUROC ponderee : paires (defaut, normale), un defaut au-dessus d'une normale compte 1
    if "score" in d:
        pos, neg = np.flatnonzero(lab == 1), np.flatnonzero(lab == 0)
        aucs = []
        for s in d["score"]:
            m = (s[pos][:, None] > s[neg][None, :]) + 0.5 * (s[pos][:, None] == s[neg][None, :])
            aucs.append((w[pos] * (m @ w[neg])).sum(0) / (w[pos].sum(0) * w[neg].sum(0)))
        res["auroc"] = np.mean(aucs, axis=0)
    return res


def _metriques(config, poids):
    # moyenne des categories (chaque categorie compte pareil, comme dans le GO/NO-GO 2)
    par_cat = [_metriques_categorie(config[c], poids[c]) for c in sorted(config)]
    return {m: np.mean([p[m] for p in par_cat], axis=0) for m in par_cat[0]}


def bootstrap_apparie(config_a, config_b=None, n_bootstrap=1000, graine=0, niveau=0.95):
    # estimation + IC de chaque metrique pour A (et B), et IC de la difference B - A.
    # Les MEMES tirages d'images servent a A et a B : c'est ce qui rend la comparaison appariee.
    rng = np.random.default_rng(graine)
    cats = sorted(config_a)
    poids = {c: _poids(config_a[c]["labels"], n_bootstrap, rng) for c in cats}
    un = {c: np.ones((len(config_a[c]["labels"]), 1), dtype=np.float32) for c in cats}
    q = [(1 - niveau) / 2 * 100, (1 + niveau) / 2 * 100]

    est_a, boot_a = _metriques(config_a, un), _metriques(config_a, poids)
    res = {}
    for m in est_a:
        res[f"{m}_a"] = float(est_a[m][0])
        res[f"{m}_a_ic_bas"], res[f"{m}_a_ic_haut"] = map(float, np.percentile(boot_a[m], q))
    if config_b is None:
        return res
    est_b, boot_b = _metriques(config_b, un), _metriques(config_b, poids)
    for m in est_b:
        diff = boot_b[m] - boot_a[m]
        res[f"{m}_b"] = float(est_b[m][0])
        res[f"{m}_b_ic_bas"], res[f"{m}_b_ic_haut"] = map(float, np.percentile(boot_b[m], q))
        res[f"{m}_diff"] = float(est_b[m][0] - est_a[m][0])
        res[f"{m}_diff_ic_bas"], res[f"{m}_diff_ic_haut"] = map(float, np.percentile(diff, q))
        # p bilateral du bootstrap : part des tirages ou la difference change de signe
        p = 2 * min((diff <= 0).mean(), (diff >= 0).mean())
        res[f"{m}_p_bootstrap"] = float(min(1.0, p))
    return res


def taux_erreur_par_image(config):
    # pour chaque image : part des eclairages/graines ou la decision est fausse
    return np.concatenate([(config[c]["pred"] != config[c]["labels"][None, :]).mean(0)
                           for c in sorted(config)])


def wilcoxon_images(config_a, config_b):
    # test de Wilcoxon apparie sur les images (independantes entre elles)
    ea, eb = taux_erreur_par_image(config_a), taux_erreur_par_image(config_b)
    if np.allclose(ea, eb):
        return 1.0
    return float(wilcoxon(ea, eb, zero_method="pratt").pvalue)


def holm(p_valeurs):
    # correction de Holm-Bonferroni pour plusieurs comparaisons (p ajustees)
    p = np.asarray(p_valeurs, dtype=float)
    ordre = np.argsort(p)
    m = len(p)
    ajuste = np.empty(m)
    courant = 0.0
    for rang, i in enumerate(ordre):
        courant = max(courant, (m - rang) * p[i])
        ajuste[i] = min(1.0, courant)
    return ajuste
