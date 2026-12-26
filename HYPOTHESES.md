Hypothèses du projet LightShift-PatchCore

Binôme : Imane Hamraoui, Maroua Lhassouani Date de rédaction : 15/11/2026, avant toute expérience.

Ce fichier est versionné dans Git : la date du commit sert de preuve que les hypothèses ont été écrites avant les résultats. Nous ne modifions pas une hypothèse après coup. Si nous changeons d'avis, nous ajoutons une section "Révision" datée à la fin.

Cadre des expériences
Modèle : PatchCore, WideResNet-50, couches layer2 et layer3, coreset de 10 %.
Données : MVTec AD, catégories bottle, carpet et hazelnut pour l'étude pilote.
Décalages d'éclairage : gamma, luminosité, contraste, température de couleur, ombrage, avec les sévérités 1, 3 et 5 (graine fixée).
Découpage : 80 % de train/good pour la banque, 20 % pour la calibration, le dossier test uniquement pour l'évaluation.
Seuil source : quantile conforme calculé sur les images de calibration, alpha = 0,05.
H1 (QR1) : origine de la dégradation

Nous pensons que la baisse d'AUROC suit la dérive des statistiques des canaux (moyenne et écart-type) : corrélation de Spearman d'au moins 0,6 sur l'ensemble des conditions, plus forte pour layer2 que pour layer3. L'hypothèse est rejetée si la corrélation est inférieure à 0,3 ou non significative (p > 0,05).

H2 (QR2) : classement ou seuil

Nous pensons que, sous décalage, le classement résiste mieux que le seuil. À la sévérité 3, l'AUROC image devrait baisser de moins de 5 points en moyenne, alors que le F1 au seuil source devrait baisser de plus de 20 points et que le taux de fausses alarmes devrait dépasser 3 fois alpha. L'hypothèse est rejetée si la baisse d'AUROC est du même ordre que la baisse de F1.

H3 (QR3) : rôle de chaque brique (semaines 6 à 8)

B2 (alignement des statistiques) devrait surtout améliorer l'AUROC. B3 (seuil conforme) devrait surtout ramener le taux de fausses alarmes près de alpha. B1 (banque avec augmentations) devrait apporter moins d'un point à taille de banque égale.

H4 (QR4) : nombre d'images cibles (semaines 9 et 10)

Entre 5 et 20 images normales sous le nouvel éclairage devraient suffire pour B2 et B3. Avec une seule image, les résultats devraient être très variables.

H5 (QR5) : coût

B2 et B3 devraient ajouter moins de 10 % au temps de calcul. B1 augmente la taille de la banque si on ne fixe pas son budget.

H6 (QR6) : limites

Les méthodes ne devraient pas aider pour des décalages non liés à la lumière (flou, perspective) ni pour les anomalies logiques.

Règles contre la fuite de données
Les images de calibration viennent de train/good, jamais du dossier test.
Le seuil n'est jamais choisi sur le test. Le F1 "oracle" sert seulement à comparer.
Le découpage est fixé par une graine avant les expériences.
Les réglages sont choisis sur des décalages de validation, pas sur le test.

---

## Révision du protocole (22/11/2026)

- Sévérités : 1, 3 et 5 servent au **test** ; 2 et 4 servent à la **validation** (choix des méthodes et des réglages). Le choix d'une méthode n'utilise jamais les niveaux 1, 3, 5.
- Calibration : pour B2 et B3, les images de calibration sont coupées en deux moitiés distinctes : une moitié pour estimer les statistiques cibles de B2, l'autre pour le seuil B3. Une même image ne sert jamais aux deux.
- Le seuil source est calculé sur cette seconde moitié. Avec moins d'images, le quantile conforme change légèrement : carpet passe de 35,7 % à 42,9 % de fausses alarmes sous l'éclairage de référence (2 images sur 28). C'est un effet de taille d'échantillon, pas une erreur.
- Contrôle supplémentaire : validation croisée à 2 plis **par images** (moitiés A/B du test, stratifiées par type de défaut). On choisit sur A (niveaux 2, 4) et on note sur B (niveaux 1, 3, 5), puis on échange.

## Bilan des hypothèses testées (22/11/2026)

- **H1 : partiellement réfutée.** La dérive des statistiques prédit surtout le **taux de fausses alarmes** (Spearman ρ = 0,64 pour layer2 et 0,76 pour layer3, p < 0,0001), mais peu l'AUROC (ρ ≤ 0,33). Elle n'est pas plus forte pour layer2 que pour layer3. Conclusion : la dérive abîme le **seuil** plus que le **classement**.
- **H2 : confirmée.** L'AUROC reste ≥ 0,97 alors que le taux de fausses alarmes au seuil source monte à 20–50 % (> 3 × alpha). 69 à 100 % de la perte de F1 vient du seuil.
- **H3, partie B3 : confirmée en partie.** B3 ramène les fausses alarmes de 20–50 % à 7–13 % en moyenne, sous 5 % pour bottle et hazelnut. Pas pour carpet, où l'hypothèse d'échangeabilité n'est pas respectée (test KS).
- **H3, partie B2 : nuancée.** B2 améliore un peu l'AUROC (validation : 0,993 → 0,997 avec B2b), surtout sur le pire cas (bottle, ombrage niveau 4 : 0,922 → 0,982). Son effet le plus fort est inattendu : **combiné à B3**, il fait tomber les fausses alarmes de carpet de 26,8 % à 1,1 %. B2 et B3 sont complémentaires.
- **Choix de la méthode (sur la validation, niveaux 2 et 4) : B2b + B3.** AUROC 0,997, fausses alarmes 1,1 %, F1 0,987 (vanilla + B3 : 0,993 / 10,1 % / 0,973). Même classement ensuite sur le test (niveaux 1, 3, 5).
- **H4 pour B3 : confirmée.** Il faut au moins 19 images (alpha = 5 %) ou 9 (alpha = 10 %). Avec 20 images la garantie tient, et plus d'images améliore surtout la stabilité.
- **H4 pour B2 : confirmée.** B2a avec 1 seule image cible s'effondre (F1 0,399 ; AUROC hazelnut 0,511). Avec 5 à 20 images, les résultats sont stables. B2b n'a besoin d'aucune image cible.

## Prédictions B2c et B1 (22/11/2026, écrites AVANT les expériences)

- **B2c (CORAL, k images cibles) :** classement (AUROC) proche de B2a avec le même k ; k = 5 moins stable que k = 20 ; ne battra pas B2b + B3 en F1, car carpet a besoin d'une correction image par image.
- **B1 (banque augmentée, même taille de banque que vanilla) :** AUROC légèrement meilleure sous éclairage décalé (surtout bottle / ombrage) ; légère perte possible sans décalage (carpet) ; ne corrige pas les fausses alarmes au seuil source (B3 reste nécessaire) ; B1 + B3 restera en dessous de B2b + B3.
- **Validation croisée par images :** B2b + B3 restera la méthode choisie dans les deux plis.

## Bilan des prédictions B2c, B1 et validation croisée (09/12/2026, APRÈS les expériences)

Les prédictions ci-dessus n'ont pas été modifiées ; voici ce que les résultats en disent.

- **B2c « AUROC proche de B2a avec le même k » : réfutée.** B2c est nettement moins bon (validation : AUROC 0,825 pour k = 5 et 0,970 pour k = 20, contre 0,993 et 0,995 pour B2a), et il dégrade même les images sans décalage (hazelnut : 0,581 avec k = 5). Avec 1 536 canaux et seulement 5 à 20 images, la covariance cible reste mal estimée malgré Ledoit-Wolf.
- **B2c « k = 5 moins stable que k = 20 » : confirmée** (écart-type du F1 avec B3 : 0,437 contre 0,301).
- **B2c « ne battra pas B2b + B3 » : confirmée** (F1 avec B3 : 0,707 au mieux, contre 0,987).
- **B1 « AUROC meilleure sous décalage, surtout ombrage » : confirmée** (test, moyenne des 3 catégories : ombrage 0,979 → 0,996, gamma 0,988 → 0,994).
- **B1 « légère perte sans décalage (carpet) » : réfutée**, pas de perte (carpet 0,987 → 0,990).
- **B1 « ne corrige pas les fausses alarmes au seuil source » : partiellement confirmée.** Elles baissent (40,8 % → 17,7 %) mais restent plus de 3 fois au-dessus de alpha : B3 reste nécessaire.
- **B1 « B1 + B3 restera en dessous de B2b + B3 » : confirmée** (F1 0,977 contre 0,984 ; fausses alarmes 10,3 % contre 1,4 %).
- **H3, partie B1 (« moins d'un point à budget égal ») : confirmée pour l'AUROC** (+0,5 point : 0,991 → 0,996).
- **Validation croisée « B2b + B3 choisi dans les deux plis » : confirmée.**
- **GO/NO-GO 2 : GO.** B2b + B3 fait passer le F1 de 0,940 à 0,984 et les fausses alarmes de 40,8 % à 1,4 % sur le test (sévérités 1, 3, 5).
- **Point à discuter dans le rapport :** le test KS rejette l'échangeabilité calibration/test sans décalage pour carpet (p < 0,001) et aussi pour hazelnut (p = 0,033, écart dans le sens favorable). La garantie de B3 n'est donc pas formellement applicable à ces deux catégories.


## Protocole v1 et prédictions S9-S11 (26/12/2026, AVANT les expériences)

### Protocole (tag `protocole-v1`)
- Manifestes : `results/manifestes/manifeste_graine{0,1,2}.csv` ; la graine 0 reprend exactement le découpage S1-S8.
- Rôles séparés : banque (80 % de train/good), `calib_b2` (alignement B2), `calib_b3` (seuil B3), test.
- Test coupé en deux plis stratifiés par type de défaut : pli A pour choisir (sévérités 2 et 4), pli B pour les résultats finaux (sévérités 1, 3, 5). MVTec AD 2 n'est utilisé qu'une fois, à la fin.
- Statistiques : 3 graines (0, 1, 2) pour le découpage et le coreset ; IC 95 % par bootstrap sur les images (1 000 tirages) ; test de Wilcoxon apparié, correction de Holm ; significatif si p < 0,05.
- Courbe en n : n ∈ {0, 1, 5, 10, 20, max} avec max = taille de `calib_b3` (option a : la banque ne change pas) ; α = 5 % et α = 10 %.

### Règle de choix de la configuration finale (fixée avant les résultats)
Meilleur F1 avec B3 sur le pli A (sévérités 2 et 4), à condition que son FPR moyen soit ≤ 2α = 10 %. Si les IC 95 % de F1 se recouvrent, on garde la configuration la plus simple (le moins de briques). Rappel, FPR, F1 et nombre de défauts manqués sont toujours rapportés ensemble.

### Prédictions
- **P1, graines (I2).** Sur le pli B, B2b + B3 garde un F1 moyen ≥ 0,97 pour chacune des 3 graines, avec un écart-type entre graines < 0,01.
- **P2, rappel (I1, I2).** B2b + B3 a un rappel moyen ≥ 0,95 ; il manque moins de défauts que B3 seul, car l'alignement améliore aussi le classement.
- **P3, B1 (I2).** L'IC 95 % de la différence de F1 entre B1 + B2b + B3 et B2b + B3 contient 0 : pas de gain établi pour B1, donc B2b + B3 reste la configuration retenue (règle de simplicité).
- **P4, couches (I4).** layer3 seule a plus de fausses alarmes au seuil source que layer2 seule (sa dérive est plus forte, QR1) ; layer2 + layer3 a la meilleure AUROC sans décalage.
- **P5, coreset (I4).** L'AUROC varie de moins de 1 point entre 1 %, 10 % et 25 % ; à budget égal, l'écart entre B1 et vanilla ne dépasse pas 1 point d'AUROC.
- **P6, familles de B1 (I4).** La famille ombrage apporte le plus grand gain d'AUROC sous ombrage ; aucune famille seule ne ramène le FPR au seuil source sous 10 %.
- **P7, MVTec AD 2 (I5).** Sous éclairage réel, le gain de F1 de B2b + B3 sur vanilla est positif mais plus faible que sur nos décalages synthétiques (moins de +4 points), car un éclairage réel change aussi les ombres et les reflets.
- **P8, QR6 (I6).** Sous flou et perspective, B2b n'améliore pas l'AUROC (écart < 0,5 point), mais B3 garde le FPR ≤ 10 %.
