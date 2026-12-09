# LightShift-PatchCore

Détection d'anomalies industrielles robuste aux changements d'éclairage,
par alignement de statistiques de caractéristiques et recalibration
conforme du seuil (PatchCore, MVTec AD).

[![tests](https://github.com/imanehamraoui/lightshift-patchcore/actions/workflows/tests.yml/badge.svg)](https://github.com/imanehamraoui/lightshift-patchcore/actions/workflows/tests.yml)
[![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/imanehamraoui/lightshift-patchcore/blob/main/notebooks/01_experiences_S1-S8.ipynb)

## Équipe
- Imane Hamraoui
- Maroua Lhassouani

## Avancement (calendrier du sujet, 14 semaines)

| Semaines | Contenu | Point de contrôle | État |
|---|---|---|---|
| 1–2 | Lecture, hypothèses pré-enregistrées | Hypothèses validées | ✅ [`HYPOTHESES.md`](HYPOTHESES.md) |
| 3–4 | Données, générateur de décalages, PatchCore vanilla | GO/NO-GO 1 | ✅ GO (3/3 catégories à ± 1 point) |
| 5 | Étude pilote (QR1, QR2) | Dégradation établie | ✅ |
| 6–7 | B2 (variantes a, b, c) et B3, test de couverture | B2/B3 fonctionnels et testés | ✅ |
| 8 | B1 à budget égal | GO/NO-GO 2 | ✅ GO |
| 9–10 | Expériences complètes, ablations, IC bootstrap, graines | Tableaux avec IC | ⏳ à faire |
| 11 | MVTec AD 2, analyse d'échecs, B4 (optionnel) | Résultats externes | ⏳ à faire |
| 12 | API FastAPI, application, Docker, CI, MLflow | GO/NO-GO 3 | 🟡 CI et tests faits, le reste à faire |
| 13–14 | Rapport, soutenance | Rapport + défense | ⏳ à faire |

Le détail semaine par semaine est dans [`JOURNAL.md`](JOURNAL.md).

## Résultats principaux (MVTec AD : bottle, carpet, hazelnut)

**GO/NO-GO 1 : reproduction de PatchCore (AUROC image, sans décalage)**

| catégorie | publié | nous | écart |
|---|---|---|---|
| bottle | 1,000 | 1,000 | 0,00 pt |
| carpet | 0,984 | 0,987 | +0,28 pt |
| hazelnut | 1,000 | 1,000 | 0,00 pt |

**QR2 : sous changement d'éclairage, c'est le seuil qui casse, pas le classement.**
Selon le type d'éclairage, l'AUROC moyenne reste entre 0,979 et 0,997, mais le
taux de fausses alarmes au seuil d'origine monte à 20–50 % (objectif : α = 5 %).

**GO/NO-GO 2 : test (sévérités 1, 3, 5), moyenne des 3 catégories**

| configuration | AUROC | fausses alarmes | F1 |
|---|---|---|---|
| PatchCore vanilla | 0,991 | 0,408 | 0,940 |
| + B3 (seuil conforme) | 0,991 | 0,098 | 0,962 |
| + B2b (alignement par image) | 0,996 | 0,156 | 0,974 |
| **+ B2b + B3 (méthode proposée)** | **0,996** | **0,014** | **0,984** |
| + B1 (banque augmentée, même taille) | 0,996 | 0,177 | 0,971 |
| + B1 + B3 | 0,996 | 0,103 | 0,977 |
| + B1 + B2b + B3 | 0,997 | 0,013 | 0,985 |

La méthode a été choisie sur la validation (sévérités 2 et 4), sans jamais regarder
le test. Une validation croisée à 2 plis par images confirme le choix (B2b dans les
deux plis). Toutes les catégories sont rapportées dans `results/`.

## Reproduire les expériences

### Sur Google Colab (recommandé, GPU gratuit)
1. Télécharger MVTec AD (licence CC BY-NC-SA 4.0, usage non commercial) :
   https://www.mvtec.com/company/research/datasets/mvtec-ad
2. Dans Google Drive, créer `MyDrive/LightShift/archives/` et y déposer
   `bottle.tar.xz`, `carpet.tar.xz`, `hazelnut.tar.xz`.
3. Ouvrir le notebook avec le bouton « Ouvrir dans Colab » ci-dessus,
   choisir un GPU (Exécution → Modifier le type d'exécution → T4).
4. Lancer la cellule « Démarrage » : elle clone ce dépôt, décompresse les
   images et place `results/` sur Drive (rien n'est perdu si Colab se déconnecte).
5. Lancer les cellules dans l'ordre. Les étapes longues (B2 complet, B1) reprennent
   là où elles se sont arrêtées.

### En local
```bash
git clone https://github.com/imanehamraoui/lightshift-patchcore.git
cd lightshift-patchcore
pip install -r requirements.txt
```
Décompresser les 3 catégories dans `data/MVTecAD/`, puis dans la cellule
« Démarrage » remplacer le chemin `PROJET` par celui du dossier cloné.

### Graines et découpage
Découpage 80 % banque / 20 % calibration de `train/good` avec la graine 0 ;
le dossier `test` ne sert qu'à l'évaluation. Ombrage : graine dérivée du nom
de chaque image (même ombre pour la même image à chaque exécution).

## Tests
```bash
pip install pytest
python -m pytest -v tests
```
Les tests vérifient : le seuil conforme et sa garantie de couverture sur données
simulées, les métriques sur cas jouets, le générateur de décalages, l'alignement
B2 (a, b, c), le coreset, le découpage sans fuite. Ils tournent automatiquement
sur GitHub à chaque push (GitHub Actions). Le réseau WideResNet-50 y est remplacé
par une version factice pour aller vite.

## Structure
- `src/` : code
  - `decalages.py` : changements d'éclairage (5 types × 5 sévérités)
  - `features.py` : caractéristiques layer2 + layer3 de WideResNet-50
  - `patchcore.py` : banque mémoire, coreset, scores, découpage
  - `metriques.py` : seuil conforme (B3), AUROC, AP, F1, FPR
  - `stats.py` : dérive des statistiques des canaux (QR1)
  - `alignement.py` : B2a (AdaBN), B2b (par image), B2c (CORAL)
  - `banque_invariante.py` : B1, banque augmentée à budget égal
- `notebooks/01_experiences_S1-S8.ipynb` : toutes les expériences, avec leurs sorties
- `results/` : tableaux (CSV) et figures (PNG) produits par le notebook
- `tests/` : tests automatiques
- `HYPOTHESES.md` : hypothèses écrites avant les expériences, puis bilans datés
- `JOURNAL.md` : journal d'expériences
- `docs/` : sujet
