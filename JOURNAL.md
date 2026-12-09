# Journal d'expériences

Toutes les expériences sont dans `notebooks/01_experiences_S1-S8.ipynb` (avec leurs
sorties) ; les tableaux et figures sont dans `results/`. Les hypothèses et les
prédictions écrites avant chaque expérience sont dans `HYPOTHESES.md` (la date des
commits sert de preuve).

Cadre commun : WideResNet-50 (layer2 + layer3), coreset 10 %, catégories bottle,
carpet, hazelnut ; 80 % de `train/good` pour la banque, 20 % pour la calibration
(graine 0) ; α = 0,05. Sévérités 1, 3, 5 = **test** ; 2, 4 = **validation**.

---

## Semaines 1–2 : cadrage
- Lecture du sujet, structure du dépôt, hypothèses H1–H6 écrites et commitées
  avant toute expérience (`HYPOTHESES.md`).

## Semaines 3–4 : données, décalages, PatchCore vanilla
- `src/decalages.py` : 5 types d'éclairage (gamma, luminosité, contraste,
  température, ombrage) × 5 sévérités. Figures : `results/grille_decalages_*.png`.
- Découpage sans fuite vérifié automatiquement (aucune image commune entre banque,
  calibration et test) : `results/donnees_resume.csv`.
- Banques mémoire (`results/banques.csv`) :

| catégorie | images banque | images calibration | patchs gardés | mémoire |
|---|---|---|---|---|
| bottle | 168 | 41 | 13 171 | 81 Mo |
| carpet | 224 | 56 | 17 561 | 108 Mo |
| hazelnut | 313 | 78 | 24 539 | 151 Mo |

- **GO/NO-GO 1 : GO.** AUROC image 1,000 / 0,987 / 1,000 contre 1,000 / 0,984 / 1,000
  publiés (`results/go_nogo_1.csv`).

## Semaine 5 : étude pilote (QR1, QR2)
- **QR2** (`results/etude_pilote.csv`) : sous éclairage décalé, l'AUROC reste entre
  0,979 (ombrage) et 0,997 (luminosité), mais le taux de fausses alarmes au seuil
  source monte à 20–50 %. Le F1 « oracle » (meilleur seuil possible) reste ≥ 0,978 :
  la perte vient surtout du seuil. → H2 confirmée.
- **QR1** (`results/qr1_correlations.csv`) : la dérive des statistiques des canaux est
  liée à la hausse des fausses alarmes (Spearman ρ = 0,64 layer2, 0,76 layer3,
  p < 0,0001) mais peu à la chute d'AUROC (ρ ≤ 0,33). → H1 partiellement réfutée.

## Semaine 6 : B3 (seuil conforme)
- Test de couverture sur données simulées (`results/test_couverture.csv`) : même
  distribution → FPR moyen ≤ α pour tout n ≥ n minimum (19 pour α = 5 %, 9 pour 10 %).
  Éclairage changé : seuil ancien 37,7 % de fausses alarmes, seuil recalculé 4,8 %.
- Sur MVTec (`results/b3_resultats.csv`, 15 éclairages décalés) : fausses alarmes
  36,2 % → 9,2 %, F1 0,946 → 0,966. bottle 0,3 %, hazelnut 0,0 %, mais carpet 27,4 %.
- Échangeabilité (`results/echangeabilite.png`, test KS calibration vs normales du test) :
  bottle p = 0,80 (même distribution) ; carpet p < 0,001 et hazelnut p = 0,033
  (distributions différentes). Pour carpet, les normales du test ont des scores plus
  élevés que celles de calibration → la garantie de B3 ne s'applique pas, d'où les
  fausses alarmes résiduelles. Pour hazelnut l'écart va dans l'autre sens (sans effet
  néfaste).
- **QR4 pour B3** (`results/qr4_nombre_images.csv`) : avec moins de 19 images
  (α = 5 %), le seuil conforme n'existe pas (seuil infini, aucun défaut détecté).
  À partir de 20 images, résultats stables (écart-type du FPR ≤ 0,03 sur 50 tirages).

## Semaines 6–7 : B2 (alignement des statistiques)
Choix sur la **validation** (sévérités 2, 4) (`results/b2_validation_avec_c.csv`) :

| méthode | AUROC | FPR seuil source | FPR avec B3 | F1 avec B3 |
|---|---|---|---|---|
| vanilla | 0,993 | 0,403 | 0,101 | 0,973 |
| B2a k=1 | 0,707 | 0,329 | 0,034 | 0,399 |
| B2a k=5 | 0,993 | 0,106 | 0,062 | 0,936 |
| B2a k=20 | 0,995 | 0,286 | 0,104 | 0,976 |
| **B2b** | **0,997** | 0,143 | **0,011** | **0,987** |
| B2c k=5 | 0,825 | 0,057 | 0,040 | 0,367 |
| B2c k=20 | 0,970 | 0,216 | 0,098 | 0,707 |

- Variante retenue : **B2b + B3**. Son apport principal : les fausses alarmes de
  carpet avec B3 passent de 26,8 % à 1,1 %.
- B2a avec 1 image cible et B2c (CORAL) sont instables ; B2c dégrade même les
  images sans décalage (AUROC hazelnut 0,581 avec k = 5).
- Validation croisée à 2 plis par images (`results/b2_validation_croisee.csv`) :
  B2b choisi dans les deux plis ; note sur le test (moyenne des plis) :
  AUROC 0,997, fausses alarmes 1,4 %, F1 0,985.

## Semaine 8 : B1 (banque invariante) et GO/NO-GO 2
- B1 : banque construite sur les images d'origine + une copie augmentée
  (niveaux de validation 2, 4 uniquement), réduite par coreset à **la même taille**
  que la banque vanilla (budget mémoire égal) (`results/b1_resultats.csv`).
- AUROC par type d'éclairage, vanilla → B1 : ombrage 0,979 → 0,996 ;
  gamma 0,988 → 0,994 ; les autres sont presque inchangés. Sans décalage, B1 ne casse
  rien (carpet 0,987 → 0,990).
- **GO/NO-GO 2 : GO** (`results/go_nogo_2.csv`, test, sévérités 1, 3, 5) :
  F1 0,940 (vanilla) → 0,984 (B2b + B3), fausses alarmes 40,8 % → 1,4 %.
  Ajouter B1 n'apporte presque rien de plus (F1 0,985, 1,3 %).

## Prochaines étapes (semaines 9–14)
- Intervalles de confiance par bootstrap et 3 graines (coreset, découpage).
- Ablations : couches (layer2 seule, layer3 seule), taille du coreset (1, 10, 25 %),
  familles d'augmentation de B1 une par une.
- QR5 : latence médiane et p95, mémoire ; QR6 : décalages non photométriques (flou,
  perspective), analyse d'échecs.
- Validation externe MVTec AD 2 ; comparaison à un autre modèle (EfficientAD ou
  Reverse Distillation) et à une méthode d'adaptation de la littérature.
- API FastAPI, application web, Docker, MLflow, guide de reproductibilité ; rapport.
