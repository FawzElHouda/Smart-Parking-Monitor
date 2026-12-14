# Guide de présentation et de lecture du code

## Résumé du projet

**Smart Parking Monitor** est un prototype de surveillance de parking. Il reçoit une vidéo ou des images de caméra, détecte les véhicules avec YOLO, les suit d’une image à l’autre avec ByteTrack, puis affiche les résultats dans un tableau de bord web.

Le système reconnaît les classes de véhicules **voiture, moto, bus et camion**. Il dessine une boîte autour de chaque détection et lui associe un identifiant de suivi. Une ligne virtuelle sert à compter les passages. L’utilisateur peut aussi dessiner un rectangle sur chaque place afin d’estimer si elle est libre ou occupée.

Le serveur Python utilise **FastAPI** pour fournir la page et les données, **OpenCV** pour lire et annoter les images, et **Ultralytics YOLO11n** pour la détection et le suivi. Le tableau de bord est écrit en HTML, CSS et JavaScript intégrés dans `app.py`.

> Le modèle YOLO11n est un modèle préentraîné : le projet ne l’entraîne pas. Le travail du prototype consiste à connecter ses détections au suivi, aux places, aux compteurs et à l’interface.

## Comment une image traverse le système

1. **Acquisition** : l’utilisateur charge un fichier vidéo, ou autorise le navigateur à transmettre les images de la caméra.
2. **Détection et suivi** : YOLO cherche les véhicules. ByteTrack essaie de garder le même identifiant pour un véhicule au fil des images.
3. **Calculs** : le programme met à jour les franchissements de la ligne et le statut des places configurées.
4. **Annotation** : OpenCV dessine les boîtes, identifiants, zones et ligne sur une copie de l’image.
5. **Affichage** : le serveur publie l’image annotée et un état JSON; la page actualise le flux vidéo, les cartes de statistiques et le journal.

## Explication des parties du code

### `app.py` : serveur, traitement vidéo et interface

#### Configuration et constantes

- `load_config()` lit `config.json`. Si le fichier n’existe pas, il crée des valeurs par défaut : modèle `yolo11n.pt`, seuil de confiance `0.35`, aucune place définie, ligne verticale au centre et seuil d’occupation `0.20`.
- `VEHICLE_CLASSES` associe les identifiants de classes COCO utilisés ici aux noms `car`, `motorcycle`, `bus` et `truck`.
- `ParkingSystem` conserve l’état partagé : modèle YOLO chargé, dernière image, source en cours, compteurs, places, événements, performances et éventuelle erreur.

#### Démarrage, arrêt et traitements

- `start(source, label)` arrête la source précédente, remet à zéro les compteurs de la session et lance `_run()` dans un thread. Cela permet au serveur web de continuer à répondre pendant le traitement.
- `_get_model()` charge YOLO au premier besoin puis conserve le modèle en mémoire.
- `_run()` ouvre la vidéo avec OpenCV, lit les images une à une et appelle `model.track(...)` avec ByteTrack. Pour un fichier vidéo, la lecture repart au début à la fin du fichier. Pour la caméra OpenCV, la boucle se termine lorsque la capture ne fournit plus d’image.
- `start_browser_camera()` prépare l’état d’une session où le navigateur transmet les images au serveur. `process_browser_frame()` passe une image reçue à YOLO + ByteTrack, met à jour les mêmes compteurs et renvoie l’image annotée en JPEG.
- `stop()` demande au thread de s’arrêter et attend sa fin.
- `start_demo()` lance le scénario visuel simulé défini dans `demo_video.py`; ce chemin ne fait pas de détection YOLO.

#### Détection des véhicules

Dans `_run()` et `process_browser_frame()`, l’appel important est de la forme :

```python
model.track(
    frame,
    persist=True,
    tracker="bytetrack.yaml",
    classes=list(VEHICLE_CLASSES),
    conf=...,
)
```

- `frame` est l’image OpenCV courante.
- `persist=True` demande au modèle de conserver le contexte du suivi entre les images.
- `tracker="bytetrack.yaml"` choisit ByteTrack pour relier les détections dans le temps.
- `classes=...` limite les résultats aux classes de véhicules retenues.
- `conf` est le seuil de confiance : une prédiction trop faible est ignorée.

Pour chaque boîte, le code garde ses coordonnées, son identifiant, sa classe et son centre normalisé. Les coordonnées normalisées (de 0 à 1) permettent de décrire les lignes et places indépendamment de la résolution de la vidéo.

#### Comptage des entrées et sorties

`_update_counts()` compare la position horizontale précédente et la position actuelle du centre du véhicule avec le centre horizontal de la ligne configurée. Avec la configuration par défaut, c’est une ligne verticale au milieu de l’image : un passage de gauche à droite augmente les entrées; de droite à gauche, les sorties. Le comptage compare seulement la coordonnée `x`; il ne vérifie pas si le véhicule traverse le segment selon sa coordonnée `y`. La ligne affichée et le comptage correspondent donc pleinement lorsque la ligne reste verticale.

Les positions sont mémorisées par identifiant ByteTrack. Les identifiants qui ne sont plus visibles sont supprimés pour limiter les fausses associations si le tracker réutilise un identifiant. Si une détection disparaît puis réapparaît, ou si le véhicule oscille autour de la ligne, les compteurs peuvent manquer ou répéter un passage.

#### Estimation libre/occupée

Pour chaque place, le programme calcule l’intersection entre le rectangle de la place et la boîte d’un véhicule :

```text
ratio = aire de l’intersection / aire de la place
```

Une image vote « occupée » si le meilleur ratio atteint le seuil `occupied_threshold` (20 % par défaut). Le programme garde les cinq votes les plus récents. Après au moins trois votes, il marque la place occupée si au moins trois votes sont positifs; il la libère si deux votes au plus sont positifs. Ce vote temporel évite qu’un seul résultat instable fasse immédiatement changer la place.

#### Annotation et état du tableau de bord

- `_annotate()` dessine la ligne, les rectangles de places (rouge si occupée, vert si libre) et les boîtes de véhicules avec leur nom de classe et ID.
- `snapshot()` prépare les données affichées par l’interface : nombre de places, occupation, entrées, sorties, véhicules visibles, FPS, latence, événements et erreurs.
- `log()` ajoute des événements horodatés dans une liste limitée aux 100 plus récents.

#### Routes FastAPI principales

| Route | Rôle |
|---|---|
| `GET /` | Sert le tableau de bord HTML. |
| `GET /api/status` | Renvoie l’état courant en JSON. |
| `GET /video_feed` | Sert les images annotées sous forme de flux JPEG multipart. |
| `POST /api/upload` | Reçoit une vidéo téléversée, l’écrit dans un fichier temporaire et démarre son traitement. Le code actuel ne supprime pas explicitement ce fichier après traitement. |
| `POST /api/start-browser-camera` | Prépare une session caméra pilotée depuis le navigateur. |
| `POST /api/process-frame` | Reçoit une image JPEG de la caméra et renvoie son annotation YOLO. |
| `POST /api/start-camera` | Essaie d’ouvrir la caméra directement avec OpenCV. |
| `POST /api/start-demo` | Lance le scénario simulé du tableau de bord. |
| `POST /api/config` | Enregistre les rectangles des places ou la ligne dans `config.json`. |
| `POST /api/stop` | Arrête la source en cours. |

#### JavaScript de la page

Le JavaScript se trouve à la fin de `app.py` dans la chaîne `HTML` :

- `startCamera()` demande l’accès à la caméra via `getUserMedia()`, capture des images avec un canvas et les envoie à `/api/process-frame`.
- `uploadVideo()` envoie le fichier choisi à `/api/upload`.
- `toggleDraw()` active le dessin des rectangles sur l’image; `saveSlots()` les envoie à `/api/config`.
- `refresh()` appelle `/api/status` et met à jour les cartes, les places, la source et les événements. Il est rappelé chaque seconde.
- `runDemo()` démarre le scénario simulé; `stopVideo()` arrête la source et libère aussi les pistes caméra du navigateur.

### `demo_video.py` : scénario visuel simulé

Ce fichier décrit six places, neuf phases de trois secondes et des voitures dessinées avec OpenCV. Il produit un scénario de 27 secondes où les compteurs et places évoluent. Il sert à présenter toutes les sections de l’interface de façon prévisible. **Les voitures dessinées et leurs états ne sont pas des résultats de YOLO.**

### `config.json` : réglages sauvegardés

Ce fichier contient le nom du modèle, le seuil de confiance, les rectangles des places, la ligne de comptage et le seuil d’intersection. Les rectangles sont des valeurs normalisées entre 0 et 1. Les places doivent être dessinées avec la même caméra et le même cadrage que ceux utilisés pendant l’analyse.

### Autres fichiers

- `requirements.txt` liste les bibliothèques Python nécessaires : FastAPI, Uvicorn, OpenCV, NumPy, Ultralytics et la réception de fichiers multipart.
- `tools/make_tracking_video.py` crée l’extrait annoté de test YOLO.
- `tools/assemble_project_demo.py` assemble la vidéo de démonstration du projet.
- `assets/` contient les vidéos de démonstration et de smoke test.
- `docs/evaluation.md` consigne les essais réalisés et leurs limites.

## Ce que montrent les résultats actuels

Le test d’un extrait vidéo réel a vérifié la détection, les identifiants de suivi et les événements de franchissement de ligne. Aucune place n’était configurée pour ce test, donc il ne prouve pas la précision de la détection libre/occupée. Le scénario de 27 secondes démontre les variations de places et des indicateurs dans le tableau de bord, mais ses états sont simulés. Les limites et mesures observées sont détaillées dans `docs/evaluation.md`.

Pour évaluer l’occupation réelle, il faut une caméra fixe montrant les places, dessiner chaque rectangle sur cette image et comparer les résultats à un comptage manuel. Les rectangles deviennent faux si la caméra bouge ou si le cadrage change.

## Résumé prêt pour une présentation orale

> Notre projet, Smart Parking Monitor, est un prototype de surveillance de parking avec un tableau de bord en temps réel. Il utilise YOLO11n pour détecter les voitures, motos, bus et camions, et ByteTrack pour conserver un identifiant de suivi entre les images. À partir des trajectoires, il compte les passages d’une ligne virtuelle. L’utilisateur peut aussi dessiner les limites des places; le programme estime alors leur occupation en mesurant le chevauchement entre les véhicules détectés et chaque place, avec un vote sur plusieurs images pour stabiliser le résultat. FastAPI sert le tableau de bord, tandis qu’OpenCV lit et annote les images. Le scénario vidéo intégré montre les fonctionnalités de l’interface avec des données simulées. Une évaluation fiable de l’occupation nécessite encore une vidéo fixe annotée et une comparaison avec la vérité terrain.

## Lancer le projet

Depuis le dossier du projet, activer l’environnement Python, installer `requirements.txt`, puis lancer :

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

Ouvrir ensuite <http://127.0.0.1:8000> dans le navigateur.
