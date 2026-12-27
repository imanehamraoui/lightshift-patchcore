# Revue de littérature

- **Partie 1 (Imane, I7)** : adaptation au moment du test, prédiction conforme, détection de dérive, MLOps.
- **Partie 2 (Maroua, M9)** : détection d'anomalies industrielle (PatchCore et méthodes voisines).

Pour chaque thème : ce que dit la littérature, puis **ce que nous en avons fait** et **ce que nos
résultats en disent**.

---

## Partie 1

### 1.1 Changement de distribution au moment du test

Un modèle appris sur une distribution source est utilisé sur une distribution cible un peu
différente (ici : un autre éclairage). Hendrycks et Dietterich (2019) ont montré, avec des
corruptions synthétiques (luminosité, contraste, flou, …) appliquées à ImageNet, que des réseaux
très précis perdent beaucoup sous ces décalages ; notre générateur `src/decalages.py` suit la même
idée (familles × sévérités), restreinte à l'éclairage, avec le flou et la perspective comme contrôles.

**Notre constat (QR2, S5)** : sous éclairage modifié, PatchCore garde une bonne AUROC
(0,979 à 0,997), mais son seuil casse : 20 à 50 % de fausses alarmes au lieu de 5 %.
Le problème est donc d'abord un problème de **seuil**, ensuite de **features**.

### 1.2 Adaptation des statistiques de normalisation (→ B2)

- **AdaBN** (Li et al., 2017/2018) : remplacer les statistiques de normalisation par lots
  (BatchNorm) apprises sur la source par celles calculées sur des données cibles, sans réentraîner.
- **Test-time BN** (Schneider et al., 2020) : même idée appliquée aux corruptions d'ImageNet-C,
  avec un mélange des statistiques source et cible quand on a peu d'images cibles.
- **TENT** (Wang et al., 2021) : va plus loin en ajustant aussi les paramètres affines des
  couches de normalisation, en minimisant l'entropie des prédictions. Inapplicable directement
  chez nous : PatchCore n'a pas de sortie de classification dont on pourrait minimiser l'entropie.
- **AdaIN** (Huang et Belongie, 2017) : aligner la moyenne et l'écart-type de chaque canal d'une
  image sur ceux d'une autre. C'est la forme « par image » de l'alignement.
- **CORAL** (Sun, Feng et Saenko, 2016) : aligner aussi la **covariance** entre canaux
  (blanchiment puis recoloration), l'adaptation de domaine « frustrante de simplicité ».

**Ce que nous en avons fait** : trois variantes de B2 agissant sur les features de WideResNet-50
avant la comparaison à la banque, sans rien réentraîner :
B2a (statistiques cibles sur k images normales du nouvel éclairage, type AdaBN),
B2b (statistiques de l'image elle-même, type AdaIN, aucune image cible nécessaire),
B2c (CORAL, avec covariance de Ledoit-Wolf car k est petit). Maroua a ajouté une version
AdaBN « dans le réseau » (M-AdaBN).

**Ce que nos résultats en disent** :
- B2b, qui n'a besoin d'aucune image du nouvel éclairage, est la variante retenue sur le pli A ;
- B2b réduit fortement les fausses alarmes (FPR de vanilla 31,8 % → 3,5 % avec B3, I2) ;
- mais B2b **dégrade** l'AUROC sous flou (carpet 0,935 → 0,827, P10 réfutée, I6) : normaliser
  chaque image retire aussi une partie du signal quand le décalage n'est pas photométrique ;
- sur de vrais éclairages (MVTec AD 2, I5), l'effet de B2b sur l'AUROC est mitigé
  (+1,9 point sur Fruit Jelly, −1,6 point sur Sheet Metal), mais il supprime les fausses alarmes
  créées par les lumières ajoutées sur Sheet Metal.
- Le classement B2b ≥ B2a > B2c (P8) est testé avec IC dans I4.

### 1.3 Prédiction conforme (→ B3)

- **Cadre général** : Vovk, Gammerman et Shafer (2005) ; introduction accessible : Angelopoulos
  et Bates (2023). La version « split » (Lei et al., 2018) utilise un ensemble de calibration
  séparé : si les scores de calibration et de test sont **échangeables**, le quantile
  ⌈(n + 1)(1 − α)⌉ / n des scores de calibration donne une garantie de couverture ≥ 1 − α
  sur un nouvel exemple, sans hypothèse sur la loi des scores.
- **Détection d'anomalies** : Bates et al. (2023) formalisent les « p-valeurs conformes » pour
  tester si un exemple est aberrant, avec un ensemble de calibration d'exemples normaux. C'est
  exactement le rôle du seuil de B3 : garantir au plus α de fausses alarmes sur les images normales.
- **Hors échangeabilité** : Tibshirani et al. (2019) corrigent la calibration par des poids quand
  la distribution des entrées change (covariate shift) ; Barber et al. (2023) bornent la perte de
  couverture quand l'échangeabilité n'est pas vérifiée.

**Ce que nous en avons fait** : B3 = seuil conforme à α = 5 %, recalculé sous le nouvel éclairage
sur calib_b3 (images normales vues sous cet éclairage), et testé (S6 : test de couverture,
test KS d'échangeabilité).

**Ce que nos résultats en disent** :
- B3 ramène le FPR près de α quand l'échangeabilité tient (B2b + B3 : 3,5 %) ;
- **la condition sur n** est décisive : il faut n ≥ 1/α − 1 = 19 images pour un seuil fini à
  α = 5 %, et pour n < 39 le seuil est **le maximum** de la calibration. Une seule image normale
  atypique (bottle 141, graine 2) fixe alors un seuil trop haut et le rappel de bottle tombe à
  0,746 (I2, I6). La garantie de couverture reste vraie en moyenne sur les tirages de calibration,
  mais elle ne protège pas le **rappel** d'un tirage donné ;
- carpet viole l'échangeabilité (KS, p < 0,001, S6) : c'est le cas que Barber et al. (2023)
  décrivent, et c'est là que vanilla + B3 dépasse α.

### 1.4 Détection de dérive (→ alerte M3)

Rabanser, Günnemann et Lipton (2019) comparent des tests de changement de distribution sur des
représentations réduites (« Failing Loudly ») et recommandent des tests à deux échantillons sur
des features de réseau. Notre alerte suit cette idée de façon simple : écart entre les moments
(moyenne, moyenne des carrés) des canaux de layer3 sur une fenêtre de 20 images et ceux de la
banque, seuil choisi sur le pli A.

**Résultat** : P11 confirmée de justesse sur bottle, carpet, hazelnut (détection 91,6 % aux
sévérités 3 et 5, 9,5 % de fausses alertes), mais l'alerte **n'est pas fiable sur grid**
(89 % de fausses alertes sur le pli B), car les images normales de grid dérivent déjà par
rapport à la banque et il n'y a que 10 à 11 images normales par pli.

### 1.5 MLOps et reproductibilité (→ I8, I9, I10)

- Sculley et al. (2015) : la « dette technique cachée » des systèmes de ML vient surtout de ce qui
  entoure le modèle (données, configuration, dépendances, suivi), pas du modèle lui-même.
- Breck et al. (2017) : grille de tests pour un système de ML en production (tests des données,
  du modèle, de l'infrastructure, du suivi).
- Zaharia et al. (2018) : MLflow, pour suivre les paramètres, métriques et artefacts des
  expériences et les comparer.
- Merkel (2014) : Docker, pour figer l'environnement d'exécution.
- Mitchell et al. (2019, « Model Cards ») et Gebru et al. (2021, « Datasheets for Datasets ») :
  documenter le modèle et les données ; Pineau et al. (2021) : liste de contrôle de
  reproductibilité en apprentissage automatique.

**Ce que nous en avons fait** : protocole figé et prédictions écrites avant les résultats
(tag `protocole-v1`, `HYPOTHESES.md`), décisions datées dans `JOURNAL.md`, tests automatiques
(`pytest` obligatoire avant toute fusion dans `main`, pull request relue par l'autre), scores par
image versionnés (un chiffre du rapport = un CSV), fiche des données (`docs/donnees.md`),
puis conteneur Docker de l'API et de l'interface (I8), suivi MLflow des résultats (I9) et
construction automatique de l'image (I10).

---

## Références (partie 1)

- Angelopoulos, A. N., Bates, S. (2023). Conformal Prediction: A Gentle Introduction. *Foundations and Trends in Machine Learning*, 16(4). (arXiv:2107.07511)
- Barber, R. F., Candès, E. J., Ramdas, A., Tibshirani, R. J. (2023). Conformal prediction beyond exchangeability. *Annals of Statistics*, 51(2).
- Bates, S., Candès, E., Lei, L., Romano, Y., Sesia, M. (2023). Testing for outliers with conformal p-values. *Annals of Statistics*, 51(1).
- Breck, E., Cai, S., Nielsen, E., Salib, M., Sculley, D. (2017). The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction. *IEEE Big Data*.
- Gebru, T. et al. (2021). Datasheets for Datasets. *Communications of the ACM*, 64(12).
- Hendrycks, D., Dietterich, T. (2019). Benchmarking Neural Network Robustness to Common Corruptions and Perturbations. *ICLR*.
- Huang, X., Belongie, S. (2017). Arbitrary Style Transfer in Real-time with Adaptive Instance Normalization. *ICCV*.
- Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., Wasserman, L. (2018). Distribution-Free Predictive Inference for Regression. *Journal of the American Statistical Association*, 113(523).
- Li, Y., Wang, N., Shi, J., Liu, J., Hou, X. (2017). Revisiting Batch Normalization for Practical Domain Adaptation. *ICLR Workshop* ; version revue : *Pattern Recognition*, 80 (2018).
- Merkel, D. (2014). Docker: Lightweight Linux Containers for Consistent Development and Deployment. *Linux Journal*, 239.
- Mitchell, M. et al. (2019). Model Cards for Model Reporting. *FAT\**.
- Pineau, J. et al. (2021). Improving Reproducibility in Machine Learning Research. *Journal of Machine Learning Research*, 22.
- Rabanser, S., Günnemann, S., Lipton, Z. C. (2019). Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift. *NeurIPS*.
- Schneider, S., Rusak, E., Eck, L., Bringmann, O., Brendel, W., Bethge, M. (2020). Improving robustness against common corruptions by covariate shift adaptation. *NeurIPS*.
- Sculley, D. et al. (2015). Hidden Technical Debt in Machine Learning Systems. *NeurIPS*.
- Sun, B., Feng, J., Saenko, K. (2016). Return of Frustratingly Easy Domain Adaptation. *AAAI*.
- Tibshirani, R. J., Barber, R. F., Candès, E. J., Ramdas, A. (2019). Conformal Prediction Under Covariate Shift. *NeurIPS*.
- Vovk, V., Gammerman, A., Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.
- Wang, D., Shelhamer, E., Liu, S., Olshausen, B., Darrell, T. (2021). Tent: Fully Test-Time Adaptation by Entropy Minimization. *ICLR*.
- Zaharia, M. et al. (2018). Accelerating the Machine Learning Lifecycle with MLflow. *IEEE Data Engineering Bulletin*, 41(4).
