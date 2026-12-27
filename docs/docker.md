# Lancer LightShift-PatchCore avec Docker (I8, I9)

`docker compose up` lance deux services :

- **api** : l'API (FastAPI) et l'interface web, que l'API sert elle-même (port 8000) ;
- **mlflow** : le suivi MLflow des tableaux de résultats des deux lots (port 5000).

## Sur une machine neuve

Il faut Docker (Docker Desktop sous Windows et macOS) et environ 3 Go de disque.

```bash
git clone https://github.com/imanehamraoui/lightshift-patchcore.git
cd lightshift-patchcore
# images MVTec AD : a telecharger soi-meme (licence CC BY-NC-SA 4.0, voir docs/donnees.md),
# puis a decompresser dans data/MVTecAD/  (data/MVTecAD/bottle, carpet, hazelnut)
docker compose up --build
```

Ouvrir ensuite :

- <http://localhost:8000> : l'interface (Inspection, Surveillance, Résultats) ;
- <http://localhost:8000/docs> : la documentation interactive de l'API ;
- <http://localhost:8000/health> : l'état du service ;
- <http://localhost:5000> : MLflow (une expérience par tableau de `results/`, un run par ligne).

Arrêter avec `Ctrl + C`, ou `docker compose down` depuis un autre terminal.

## Ce qui se passe au premier lancement

- **Construction de l'image** (quelques minutes, une seule fois) : Python 3.11, torch en version
  CPU, dépendances de `requirements.txt`, et les poids de WideResNet-50 (téléchargés pendant la
  construction : le conteneur démarre ensuite sans Internet).
- **Premier appel d'une catégorie** (par exemple une prédiction sur une bouteille) : la banque
  mémoire de PatchCore est construite à partir des images de `data/MVTecAD` et du manifeste de
  la graine 0 (quelques minutes sur CPU), puis enregistrée dans le volume Docker `modeles`.
  Les lancements suivants la relisent en quelques secondes.

## MLflow (service `mlflow`, I9)

- Image officielle `ghcr.io/mlflow/mlflow:v3.19.0` (la version testée avec le script).
- Au démarrage, le service lance `experiments/journaliser_mlflow.py`, qui range les tableaux CSV
  de `results/` (montés en lecture seule) dans une base SQLite, puis ouvre l'interface sur le port 5000.
- Les tableaux sont rangés de nouveau à chaque lancement : MLflow montre toujours l'état actuel de
  `results/`. Un tableau absent (par exemple avant la fin d'un calcul) est simplement sauté.
- Sans Docker : `pip install mlflow`, puis
  `python experiments/journaliser_mlflow.py --reinitialiser` et
  `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`.

## Ce qui est dans l'image, et ce qui n'y est pas

| | dans l'image | monté depuis la machine |
|---|---|---|
| code (`src/`, `api/`) et interface (`app/web/`) | oui | |
| tableaux et figures de `results/` (page Résultats), manifestes, seuil d'alerte | oui | |
| images MVTec AD | **non** (licence, taille) | `./data/MVTecAD` (lecture seule) |
| banques mémoire | non | volume `modeles` |
| base MLflow | non | volume `mlruns` (service `mlflow`) |

Sans images, l'interface s'ouvre et la page Résultats fonctionne, mais l'inspection et la
surveillance ne peuvent pas calculer de score.

## Réglages (variables d'environnement)

| variable | valeur par défaut | rôle |
|---|---|---|
| `LIGHTSHIFT_CATEGORIES` | `bottle,carpet,hazelnut` | catégories proposées |
| `LIGHTSHIFT_DONNEES` | `/app/data/MVTecAD` | dossier des images |
| `LIGHTSHIFT_MODELES` | `/app/modeles` | banques mémoire |
| `LIGHTSHIFT_RESULTATS` | `/app/results` | tableaux de la page Résultats |

## Vérification automatique

À chaque pull request, `.github/workflows/docker.yml` :

- construit l'image, lance le conteneur (sans images MVTec AD) et vérifie `/health`, la page
  d'accueil, `/categories`, `/resultats` et que le conteneur ne tourne pas en administrateur ;
- lance le service `mlflow` et vérifie qu'il répond et contient les expériences attendues.

Essai sur un poste réel, avec les images MVTec AD montées (Maroua, 27/12/2026) : l'image se
construit et l'application s'ouvre avec les images ; la banque se construit dans le conteneur au
premier appel. *Résultat de la première prédiction : à confirmer.*

## Choix

- **Un seul conteneur** : l'interface est un ensemble de fichiers statiques servis par l'API ;
  un second conteneur n'apporterait rien.
- **torch CPU** : l'image est bien plus légère et la latence de la méthode sur CPU a été
  mesurée par Maroua (+1,5 % au plus par rapport à vanilla, P13).
- **Utilisateur sans droits d'administration** dans le conteneur, et images montées en lecture seule.
