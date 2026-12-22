# Projet TAI : reconnaissance et localisation d'objets (SIFT)

Application de reconnaissance et de localisation approximative d'objets (15 classes)
dans des images de scènes, basée sur SIFT, sans Deep Learning.

## État d'avancement

| Partie | Responsable | État |
|---|---|---|
| SIFT, matching, reconnaissance, recherche par nom | Membre 1 | Réalisé |
| Homographie, RANSAC, localisation, multi-objets, NMS | Membre 2 | Réalisé |
| Visualisation, traitement des 154 scènes, évaluation | Membre 3 | À venir |
| `planning.py`, `main.py` | Travail commun | À venir |

## Contraintes

- Python, principalement OpenCV et NumPy
- Matplotlib pour certains affichages, Tkinter pour l'interface
- Aucun modèle de Deep Learning
- Dataset non modifié

## Structure

```text
Projet_TAI_SIFT/
├── Dataset/
│   ├── Object/                    images de référence (15 classes)
│   ├── Scenes/                    154 scènes
│   └── annotations_important.csv  vérité terrain
├── sift_detector.py               Membre 1
├── feature_matching.py            Membre 1
├── object_localization.py         Membre 2
├── multi_object_detection.py      Membre 2
├── interface.py                   interface graphique
├── test_*.py, visualize_matching.py
├── requirements.txt
└── README.md
```

Fichiers à venir : `visualization.py`, `batch_processing.py`, `evaluation.py`
(Membre 3), `planning.py` et `main.py` (travail commun). Les résultats seront
enregistrés dans le dossier `Résultats/`.

## Installation

```bash
pip install -r requirements.txt
```

## Utilisation

```bash
python interface.py
```

L'interface permet d'ouvrir une scène, de détecter les objets, de voir les
correspondances de chaque objet et d'enregistrer l'image des détections.

## Pipeline

1. SIFT : `sift.detect` puis `sift.compute` (comme dans le TP6)
2. Matching : `BFMatcher(NORM_L2)` et `knnMatch(k=2)`
3. Test de Lowe : `m.distance < ratio * n.distance`
4. Filtrage des doublons par `trainIdx`
5. Homographie avec RANSAC : `cv2.findHomography`
6. Polygone : `cv2.perspectiveTransform` des 4 coins de la référence
7. Validation géométrique : `is_valid_polygon`
8. NMS : IoU et inclusion entre polygones

## Paramètres par défaut

Ces valeurs restent à valider avec l'évaluation.

| Paramètre | Valeur | Rôle |
|---|---|---|
| `ratio` | 0.75 | test de Lowe |
| `min_matches` | 10 | correspondances minimales |
| `ransac_thresh` | 5.0 | seuil RANSAC en pixels |
| `min_inliers` | 8 | inliers minimaux à des positions distinctes |
| `min_area` | 500 | aire minimale du polygone en pixels² |
| `iou_thresh` | 0.5 | seuil IoU de la NMS |
| `containment_thresh` | 0.8 | seuil d'inclusion de la NMS |
| `top_k` | 5 | références vérifiées géométriquement par classe |

## Tests

```bash
# Membre 1
python test_task1.py
python test_matching.py
python test_parameters.py
python visualize_matching.py
python test_tp6.py

# Membre 2
python test_localization.py
python test_localization_multi.py
python test_multi_detection.py
```
