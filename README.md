# LightShift-PatchCore

Détection d'anomalies industrielles robuste aux changements d'éclairage,
par alignement de statistiques de caractéristiques et recalibration
conforme du seuil (PatchCore, MVTec AD).

## Équipe
- Imane Hamraoui
- Maroua Lhassouani

## Installation
pip install -r requirements.txt

## Données
MVTec AD à télécharger séparément dans `data/` (non versionné).

## Structure
- `src/` : code (PatchCore, B1 à B4, métriques)
- `experiments/` : scripts des questions de recherche
- `configs/` : hyperparamètres
- `results/` : tableaux et figures
- `docs/` : sujet et rapport