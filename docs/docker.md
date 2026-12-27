# Lancer LightShift-PatchCore avec Docker (I8)

Un seul conteneur contient l'API (FastAPI) et l'interface web, que l'API sert elle-même.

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
- <http://localhost:8000/health> : l'état du service.

Arrêter avec `Ctrl + C`, ou `docker compose down` depuis un autre terminal.

## Ce qui se passe au premier lancement

- **Construction de l'image** (quelques minutes, une seule fois) : Python 3.11, torch en version
  CPU, dépendances de `requirements.txt`, et les poids de WideResNet-50 (téléchargés pendant la
  construction : le conteneur démarre ensuite sans Internet).
- **Premier appel d'une catégorie** (par exemple une prédiction sur une bouteille) : la banque
  mémoire de PatchCore est construite à partir des images de `data/MVTecAD` et du manifeste de
  la graine 0 (quelques minutes sur CPU), puis enregistrée dans le volume Docker `modeles`.
  Les lancements suivants la relisent en quelques secondes.

## Ce qui est dans l'image, et ce qui n'y est pas

| | dans l'image | monté depuis la machine |
|---|---|---|
| code (`src/`, `api/`) et interface (`app/web/`) | oui | |
| tableaux et figures de `results/` (page Résultats), manifestes, seuil d'alerte | oui | |
| images MVTec AD | **non** (licence, taille) | `./data/MVTecAD` (lecture seule) |
| banques mémoire | non | volume `modeles` |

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

À chaque pull request, `.github/workflows/docker.yml` construit l'image, lance le conteneur
(sans images MVTec AD) et vérifie `/health`, la page d'accueil, `/categories`, `/resultats`
et que le conteneur ne tourne pas en administrateur.

## Choix

- **Un seul conteneur** : l'interface est un ensemble de fichiers statiques servis par l'API ;
  un second conteneur n'apporterait rien.
- **torch CPU** : l'image est bien plus légère et la latence de la méthode sur CPU a été
  mesurée par Maroua (+1,5 % au plus par rapport à vanilla, P13).
- **Utilisateur sans droits d'administration** dans le conteneur, et images montées en lecture seule.
