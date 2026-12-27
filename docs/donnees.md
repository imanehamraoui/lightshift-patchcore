# Fiche des données (I7)

Fiche inspirée des « Datasheets for Datasets » (Gebru et al., 2021) : d'où viennent les images,
comment elles sont découpées, ce qui est simulé, ce qui est réel, et sous quelle licence.

## 1. MVTec AD (expériences principales)

| | |
|---|---|
| Source | MVTec Software GmbH, <https://www.mvtec.com/company/research/datasets/mvtec-ad> |
| Article | Bergmann et al., « MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection », CVPR 2019 ; version longue dans IJCV 2021 |
| Licence | Creative Commons BY-NC-SA 4.0 : usage non commercial, citation obligatoire, partage dans les mêmes conditions |
| Ce que nous faisons | Images téléchargées par chaque membre de l'équipe ; **aucune image n'est publiée dans le dépôt** (dépôt public). Sur Kaggle, les archives sont dans un Dataset **privé**. |

### Catégories utilisées

| catégorie | taille | train (normales) | test normales | test défauts | types de défauts | rôle dans le projet |
|---|---|---|---|---|---|---|
| bottle | 900 × 900 | 209 | 20 | 63 | 3 | objet |
| carpet | 1024 × 1024 | 280 | 28 | 89 | 5 | texture, cas difficile (échangeabilité rejetée en S6) |
| hazelnut | 1024 × 1024 | 391 | 40 | 70 | 4 | objet |
| grid | 1024 × 1024 | 264 | 21 | 57 | 5 | texture, ajoutée en S9 (P15), traitée à part |

### Découpage figé (protocole-v1)

Le découpage est fait une fois pour toutes par `experiments/creer_manifestes.py` et enregistré
dans `results/manifestes/manifeste_graine{0,1,2}.csv` (tag Git `protocole-v1`). Pour chaque graine :

- **banque** : 80 % des images normales de train (banque mémoire de PatchCore) ;
- **calib_b2** et **calib_b3** : les 20 % restants, coupés en deux moitiés disjointes
  (statistiques cibles de B2a et B2c ; seuil conforme de B3) ;
- **test** : le test officiel, coupé en deux plis stratifiés par type de défaut (graine 0) :
  **pli A** pour choisir les méthodes (sévérités 2 et 4), **pli B** pour les résultats finaux
  (sévérités 1, 3, 5), regardé une seule fois.

Effectifs (graine 0) : bottle 168 / 20 / 21, test 41 (A) + 42 (B) ; carpet 224 / 28 / 28, 56 + 61 ;
hazelnut 313 / 39 / 39, 54 + 56 ; grid 212 / 26 / 26, 37 + 41. Les graines 1 et 2 changent le
découpage banque / calibration et le coreset, pas les plis du test.

Conséquence importante, visible dans les résultats : avec α = 5 %, le seuil conforme est le
k-ième plus petit score de calibration, k = ⌈(n + 1)(1 − α)⌉. Pour n = 21 (bottle) et n = 28
(carpet), k = n : **le seuil est le maximum de la calibration**, et une seule image atypique
(`bottle/train/good/141.png`, graine 2) suffit à le fixer trop haut (I2, I6).

### Changements d'éclairage simulés (`src/decalages.py`)

Cinq familles photométriques, chacune à cinq sévérités (paramètre de la sévérité 1 à 5) :

| famille | paramètre | sévérités 1 → 5 |
|---|---|---|
| gamma | exposant | 1,3 · 1,6 · 2,0 · 2,5 · 3,0 |
| luminosité | facteur multiplicatif | 0,85 · 0,70 · 0,55 · 0,40 · 0,30 |
| contraste | facteur autour de la moyenne | 0,80 · 0,65 · 0,50 · 0,35 · 0,25 |
| température | rouge × (1 + p), bleu × (1 − p) | 0,05 · 0,10 · 0,15 · 0,20 · 0,30 |
| ombrage | dégradé d'ombre (direction tirée au hasard), image × (1 − p × rampe) | 0,20 · 0,35 · 0,50 · 0,65 · 0,80 |

Deux décalages **non photométriques** servent de contrôle (QR6) : flou gaussien (écart-type
0,5 à 3 pixels sur 224) et perspective (coins déplacés de 2 à 10 % de la taille).

- Sévérités **2 et 4** : réservées à la validation (pli A) et aux augmentations de B1.
- Sévérités **1, 3, 5** : réservées au test final (pli B).
- La direction de l'ombre et la perspective dépendent du chemin complet de l'image (crc32).
  Les calculs ont été faits dans trois dossiers (`/content/data/MVTecAD` sur Colab,
  `/kaggle/working/data/MVTecAD` sur Kaggle, `data/MVTecAD` chez Maroua) : les comparaisons entre
  méthodes restent appariées, seule la variabilité entre graines inclut aussi la direction de
  l'ombre (voir `JOURNAL.md` et `REPRODUCTION.md`).

## 2. MVTec AD 2 (validation externe, éclairages réels)

| | |
|---|---|
| Source | <https://www.mvtec.com/company/research/datasets/mvtec-ad-2> (inscription requise) |
| Article | Heckler-Kram et al., « The MVTec AD 2 Dataset: Advanced Scenarios for Unsupervised Anomaly Detection », IJCV 2026 (arXiv:2503.21622, 2025) |
| Licence | Creative Commons BY-NC-SA 4.0 |
| Contenu | 8 catégories, plus de 8 000 images haute résolution (environ 30 Go) ; scénarios de test avec **changements d'éclairage réels** |
| Évaluation | Les vérités terrain des parties `test_private` et `test_private_mixed` restent sur le serveur de MVTec (<https://benchmark.mvtec.com>) ; nous n'utilisons que `test_public`, qui a ses étiquettes et contient chaque éclairage. **Écart au protocole :** les 2 envois au serveur prévus (cartes de segmentation des parties privées) n'ont pas été faits à ce jour, faute de temps ; P14 n'est donc évaluée que sur `test_public` |

### Catégories utilisées

| catégorie | train | validation | test_public normales | test_public défauts | éclairages dans test_public |
|---|---|---|---|---|---|
| Fruit Jelly | 263 | 37 | 20 | 60 | regular, overexposed, underexposed, shift_1 |
| Sheet Metal | 137 | 19 | 24 | 90 | regular, overexposed, underexposed, shift_1, shift_2, shift_3 |

- **Vial** était prévue mais a été retirée **avant tout calcul** : le lien de téléchargement du site
  renvoyait le fichier de Sheet Metal (raison pratique, pas un résultat ; noté dans `JOURNAL.md`).
- L'éclairage d'une image est lu dans le nom de son fichier (`000_overexposed.png`, …).
- Prétraitement propre à AD 2 (décidé avant le calcul) : les images ne sont pas carrées
  (Sheet Metal environ 4 : 1) ; l'image entière est redimensionnée en 224 × 224 au lieu d'être
  recadrée au centre.
- Limite : 4 à 5 images normales par éclairage dans `test_public` ; les taux de fausses alarmes par
  éclairage sont donc très imprécis.

## 3. Ce que le dépôt contient, et ce qu'il ne contient pas

- **Contient** : les manifestes (chemins relatifs, rôles, plis), les scores par image, les tableaux,
  les figures (quelques images de MVTec dans les planches, à des fins de recherche non commerciale,
  avec citation).
- **Ne contient pas** : les images elles-mêmes, ni les poids des modèles (WideResNet-50 est
  téléchargé depuis torchvision ; les banques sont recalculées).
- Pour reproduire : télécharger MVTec AD et MVTec AD 2 depuis les pages officielles, puis suivre
  `REPRODUCTION.md` (écrit par Maroua, M8).

## Références

- Bergmann, P., Fauser, M., Sattlegger, D., Steger, C. (2019). MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection. *CVPR*.
- Gebru, T. et al. (2021). Datasheets for Datasets. *Communications of the ACM*, 64(12).
- Heckler-Kram, L., Neudeck, J.-H., Scheler, U., König, R., Steger, C. (2026). The MVTec AD 2 Dataset: Advanced Scenarios for Unsupervised Anomaly Detection. *International Journal of Computer Vision* (doi:10.1007/s11263-026-02743-0) ; arXiv:2503.21622 (2025).
