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