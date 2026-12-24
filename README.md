# Projet TAI : reconnaissance et localisation d'objets (SIFT)

Reconnaissance et localisation approximative de 15 objets dans 154 scènes, avec
SIFT et sans Deep Learning.

## Installation

    pip install -r requirements.txt

## Utilisation

    python main.py                                  # menu
    python main.py objet <reference> <scene>        # référence + scène
    python main.py nom "Bol Jaune" 10006-color.png  # nom de l'objet + scène
    python main.py scene 10006-color.png            # tous les objets
    python main.py batch                            # 154 scènes + métriques
    python main.py evaluate                         # métriques
    python main.py evaluate --sans-refs             # test complémentaire
    streamlit run app.py                            # interface web

Les images des démonstrations sont enregistrées dans `Résultats/Demo/`, celles
du traitement global dans `Résultats/Matching/` et `Résultats/Detections/`, les
métriques dans `Résultats/Metrics/`.

## Fichiers

| Fichier | Rôle |
|---|---|
| `sift_detector.py`, `feature_matching.py` | SIFT, matching, test de Lowe |
| `object_localization.py`, `multi_object_detection.py` | RANSAC, homographie, NMS |
| `visualization.py`, `batch_processing.py`, `evaluation.py` | images, traitement, métriques |
| `main.py`, `app.py`, `interface.py` | points d'entrée |
| `tuning.py`, `planning.py`, `analyse.md` | réglages, organisation, analyse |

## Paramètres

ratio 0.80, min_matches 7, ransac_thresh 5.0, min_inliers 6, iou_thresh 0.5,
containment_thresh 0.8, top_k 5.
