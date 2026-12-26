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

## Protocole-v1 et prédictions S9-S11 (26/12/2026, version commune Imane et Maroua, figée AVANT toute expérience)

Ce protocole répond aux remarques de l'encadrante. Il est poussé et étiqueté `protocole-v1` avant le premier calcul : la date du commit sert de preuve.

**Partitions.** `experiments/creer_manifestes.py` écrit le rôle de chaque image dans `results/manifestes/manifeste_graine{0,1,2}.csv` : banque (80 % de train/good), `calib_b2` et `calib_b3` (deux moitiés distinctes des 20 % restants), test. La graine 0 reprend exactement le découpage S1-S8. `tests/test_manifestes.py` vérifie qu'aucune image n'a deux rôles. Toutes les expériences lisent ces fichiers.

**Plis du test.** Le test est coupé en deux plis stratifiés par type de défaut (les mêmes que la validation croisée S1-S8) : pli A pour choisir (sévérités 2 et 4), pli B pour les résultats finaux (sévérités 1, 3 et 5), regardé une seule fois.

**Graines.** La graine change le découpage, le coreset et le tirage des augmentations de B1. Les résultats sont donnés en moyenne sur les 3 graines.

**Intervalles et tests.** IC à 95 % par bootstrap apparié par image originale (1 000 tirages, stratifiés normales/défauts) : une image garde ensemble toutes ses lignes (éclairages, graines, méthodes). Comparaisons : test de Wilcoxon apparié sur le taux d'erreur de chaque image, correction de Holm, seuil p < 0,05 après correction. Si l'IC d'une différence contient 0, on écrit « pas de gain établi ».

**Métriques toujours données ensemble.** Rappel, FPR, F1 et nombre de défauts manqués, avec leur IC. AUROC et AP en plus.

**Règle de choix.** Meilleur F1 avec B3 sur le pli A (sévérités 2 et 4), à condition que son FPR moyen soit ≤ 2α = 10 %. Si les IC 95 % de F1 se recouvrent, on garde la configuration la plus simple (le moins de briques). B2b + B3, choisie en semaine 7 et confirmée par la validation croisée, est re-vérifiée avec cette règle sur les 3 graines.

**Localisation.** AU-PRO jusqu'à 30 % de FPR et AUROC pixel. Cartes : distances des patchs agrandies à 224 × 224, flou gaussien σ = 4, masques recadrés comme les images. Conditions : référence et sévérité 3 des 5 éclairages. Méthodes : vanilla et B2b (le Detecteur n'a pas de banque B1).

**Courbe en n.** B3 avec n ∈ {1, 5, 9, 19, maximum disponible} images de `calib_b3` (21 bottle, 28 carpet, 39 hazelnut), 50 tirages, α = 5 % et α = 10 %. On s'arrête au maximum disponible : aucune image n'est retirée de la banque, pour ne pas changer les résultats S1-S8. B2a avec k ∈ {1, 5, 10, toutes les images de calib_b2}.

**Ablations (graine 0).** Couches (layer2, layer3, les deux) ; coreset 1 %, 10 %, 25 % avec et sans B1 à budget égal ; familles de B1 une à une ; variante de B2 (a, b, c).

**QR6.** Deux décalages non photométriques, à part dans `src/decalages.py` : flou et perspective, sévérités 1, 3 et 5.

**Modèle de comparaison.** STFPM (étudiant-enseignant, ResNet-18), mêmes images, mêmes éclairages, mêmes seuils (source et B3), comparé aussi à rappel comparable (FPR quand le rappel atteint 95 %). EfficientAD demande un jeu ImageNet en plus et un entraînement long ; STFPM est de la même famille et tient dans le temps du projet.

**Validation externe : MVTec AD 2.** Partie `test_public` (étiquetée), regardée une seule fois : banque de 200 images de train/good au plus, seuil conforme sur validation/good, aucun réglage. Puis 2 soumissions au plus au serveur officiel pour les parties à éclairage changeant : vanilla et B2b, en respectant les règles du serveur. Le serveur note la segmentation (AU-PRO et F1 de segmentation, tels qu'il les calcule) ; le seuil des pixels est le quantile 99 % des scores de pixels des images validation/good de MVTec AD 2, le même pour les deux méthodes, fixé avant toute soumission.

**Alerte de dérive.** Fenêtre de 20 images, dérive de layer3 (même mesure que QR1). Seuil choisi sur les sévérités 2 et 4, testé sur 1, 3 et 5. Calcul et évaluation : Imane ; intégration dans l'API et l'interface : Maroua.

**Ajouts d'équipe (décidés avant le tag).**
- *grid* : quatrième catégorie, texture difficile. Ses manifestes sont créés par `experiments/creer_manifestes.py` avec les mêmes règles et les mêmes graines, avant tout calcul sur grid. Mêmes méthodes, mêmes conditions ; rappel et défauts manqués rapportés en premier (comparaison à rappel comparable).
- *AdaBN sur le réseau* (méthode d'adaptation de la littérature) : statistiques de BatchNorm recalculées sur les images de `calib_b2` uniquement, sur une copie du réseau ; comparé à B2b, avec B3.
- *B4, adaptateur 1×1* : optionnel, seulement après I2, I4 et I5 ; s'il n'est pas fait, le rapport l'indique.
- *Démonstration en ligne* (Hugging Face Spaces), avec la licence MVTec citée (usage non commercial).

### Prédictions (écrites AVANT les calculs)
- **P1 (3 graines).** Sur le pli B, B2b + B3 bat vanilla en F1 et en FPR, avec un IC de la différence qui exclut 0 (F1 : + 3 points au moins) ; F1 ≥ 0,97 pour chaque graine, écart-type entre graines < 1 point.
- **P2 (B1).** L'IC de la différence de F1 entre B1 + B2b + B3 et B2b + B3 contient 0, donc pas de gain établi : B2b + B3 reste retenue (règle de simplicité).
- **P3 (rappel).** Le rappel de B2b + B3 est ≥ 0,95, à 3 points au plus sous celui de vanilla au seuil source, et B2b + B3 manque moins de défauts que B3 seul.
- **P4 (AU-PRO).** Vanilla sans décalage a un AU-PRO ≥ 0,90 sur les 3 catégories ; sous décalage, B2b ne baisse pas l'AU-PRO de plus de 1 point et l'améliore sous ombrage.
- **P5 (couches).** layer2 + layer3 est le meilleur choix ; layer3 seule a plus de fausses alarmes au seuil source que layer2 seule.
- **P6 (coreset).** L'AUROC varie de moins de 1 point entre 1 %, 10 % et 25 % ; l'apport de B1 à budget égal est le plus grand à 1 % mais reste ≤ 1 point d'AUROC.
- **P7 (familles de B1).** L'ombrage porte l'essentiel du gain de B1 ; aucune famille seule ne ramène le FPR au seuil source sous 10 %.
- **P8 (variante de B2).** Classement inchangé avec IC : B2b ≥ B2a > B2c.
- **P9 (courbe en n).** Pour B2b + B3, à α = 10 %, 9 images donnent un FPR ≤ 15 % ; à α = 5 %, il faut au moins 19 images, et au-delà le FPR moyen reste proche de α et sa variance baisse. Pour vanilla + B3, carpet reste au-dessus de α quel que soit n.
- **P10 (QR6).** Sous flou et perspective, B2b n'améliore pas l'AUROC (écart ≤ 0,5 point) ; pour B2b + B3, en moyenne sur les 3 catégories, le FPR reste ≤ 10 %.
- **P11 (alerte).** En moyenne sur les 5 éclairages et les 3 catégories, détection ≥ 90 % des fenêtres aux sévérités 3 et 5, ≤ 10 % de fausses alertes sans décalage, détection plus faible à la sévérité 1.
- **P12 (STFPM).** AUROC sans décalage plus basse que PatchCore et chute plus forte sous décalage ; son FPR au seuil source explose aussi, et B3 l'aide.
- **P13 (QR5).** B2b ajoute moins de 10 % de latence ; B3 ne change rien à la latence ; B1 a la même latence et la même mémoire (banque de même taille).
- **P14 (MVTec AD 2).** AUROC image de vanilla sur test_public < 0,90. Sur les parties à éclairage changeant, notées par le serveur en segmentation (AU-PRO et F1 de segmentation, seuil des pixels = quantile 99 % sur validation/good), B2b fait mieux que vanilla sur les deux métriques, mais avec un gain plus faible que sur nos décalages synthétiques.
- **P15 (grid).** Sur grid, B2b + B3 garde un F1 ≥ 0,90 et ne fait pas moins bien que vanilla + B3 de plus de 2 points.
- **P16 (AdaBN sur le réseau).** Avec les mêmes images que calib_b2, AdaBN + B3 ne bat pas B2b + B3 (IC de la différence de F1 qui contient 0, ou qui favorise B2b), pour un coût plus élevé.
- **P17 (B4, si réalisé).** L'adaptateur gagne au plus 0,5 point d'AUROC sous décalage par rapport à B2b, et B4 + B3 ne bat pas B2b + B3 (IC qui contient 0).
