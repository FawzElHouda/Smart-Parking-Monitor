# Smart Parking Monitor

Prototype de surveillance de parking pour le Sujet 3 du projet semestriel. L’application suit les voitures, motos, bus et camions avec YOLO + ByteTrack, compte les franchissements d’une ligne virtuelle, suit l’occupation de places dessinées par l’utilisateur et met à jour un dashboard web pendant le traitement.

## Fonctionnalités

- Caméra locale ou fichier vidéo.
- Vidéo annotée avec boîtes et identifiants persistants.
- Places configurables directement en dessinant leurs rectangles sur l’image.
- État libre/occupée avec stabilisation temporelle (vote sur plusieurs images).
- Compteurs d’entrées/sorties, taux d’occupation, véhicules visibles, FPS et latence.
- Journal des changements de place et passages de la ligne.
- Scénario de démonstration intégré qui fait varier les places libres/occupées, les entrées/sorties et le journal.
- Vidéo MP4 du scénario simulé incluse dans `assets/parking_dashboard_demo.mp4`.
- Vidéo de démonstration complète dans `assets/project_demonstration.mp4`, avec la simulation dashboard puis un extrait distinct de tracking YOLO/ByteTrack réel.

## Lancement

Python 3.10 à 3.12 recommandé. Depuis ce dossier :

```bash
python -m venv .venv
source .venv/bin/activate       # macOS / Linux
# .venv\Scripts\activate      # Windows
pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8000
```

Ouvrir ensuite <http://127.0.0.1:8000>. Au premier démarrage de l’analyse, Ultralytics télécharge le poids léger `yolo11n.pt` si nécessaire. Une connexion Internet est donc requise une première fois, ou le fichier de poids peut être placé localement puis indiqué dans `config.json`.

## Utilisation

1. Cliquer sur **Start live YOLO camera** et autoriser l’accès caméra dans le navigateur, ou charger une vidéo.
2. Cliquer sur **Dessiner une place**, puis tracer chaque place sur l’image.
3. Observer les états, les compteurs et le journal qui s’actualisent pendant l’analyse.
4. Arrêter la source avec **Arrêter**.

Pour parcourir rapidement toutes les sections de l’interface, cliquez sur **Run parking demo**. Le scénario de 27 secondes passe de six places libres à plusieurs places occupées, puis les libère. Il anime les cartes KPI et le journal, et peut être téléchargé avec **Download demo video**. Cette séquence est simulée pour démontrer l’interface ; elle ne teste pas YOLO ni la détection vidéo. Pour tester la vision, utilisez **Ouvrir une vidéo** ou la caméra.

Une fiche de tests avec les mesures observées et leurs limites se trouve dans [`docs/evaluation.md`](docs/evaluation.md). Elle sépare le test vidéo avec YOLO de la simulation d’interface.

Pour préparer la présentation et comprendre le parcours des images, les calculs d’occupation et les principales fonctions, consultez le [guide de présentation et de lecture du code](docs/guide_projet_et_code.md).

Le bouton caméra capture les images dans le navigateur puis les envoie au serveur local FastAPI pour l’inférence YOLO + ByteTrack. Le navigateur demande l’autorisation caméra au premier clic. Les images sont traitées en mémoire et ne sont pas enregistrées. L’adresse `127.0.0.1` est utilisée pour garder le flux sur le même ordinateur.

La vidéo combinée est disponible ici : [`assets/project_demonstration.mp4`](assets/project_demonstration.mp4), et peut aussi être téléchargée depuis le dashboard via **Download full project demo**. Les vidéos et leurs sources sont décrites dans [`assets/README.md`](assets/README.md).

Les zones et le seuil de détection sont enregistrés dans `config.json`. La ligne de comptage est verticale au centre par défaut ; gauche → droite correspond à une entrée. Les zones sont liées au cadrage de la caméra : si celui-ci change, redessiner les places.

## Évaluation à réaliser pour le rendu

Le prototype doit être évalué sur des séquences filmées par le binôme, dont une séquence inédite réservée à la démonstration. Comparer le comptage automatique à un comptage manuel, mesurer la précision d’occupation place par place et relever la latence sur plusieurs conditions d’éclairage et d’angle. Documenter les erreurs (occlusion, véhicules partiellement visibles, changements de caméra) et le matériel utilisé. Les mesures de fumée documentées dans `docs/evaluation.md` ne remplacent pas cette évaluation sur vos propres vidéos.

## Arborescence

```text
app.py           API FastAPI, traitement OpenCV/YOLO, dashboard web
demo_video.py    génération du scénario vidéo simulé de 27 secondes
assets/          vidéos de démonstration (simulation et tracking réel)
tools/           scripts pour recréer les vidéos de test
config.json      modèle, seuil et zones de places persistées
requirements.txt dépendances Python
docs/            notes de test et d’évaluation
```

## Limites connues du prototype

- Le comptage par ligne est une estimation basée sur l’identifiant du tracker ; des occultations peuvent couper une trajectoire.
- L’occupation est déterminée par le recouvrement d’une boîte véhicule avec une place. Les places et la caméra doivent rester fixes.
- La caméra doit être autorisée pour le site local dans le navigateur. L’application est conçue pour tourner sur le même ordinateur que la caméra ; l’exposition sur un autre appareil nécessite un déploiement sécurisé adapté.
- Le modèle préentraîné n’est pas réentraîné. Le travail applicatif porte sur l’association du tracking aux places et aux événements ; l’évaluation et la robustesse restent à mesurer.
