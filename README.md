PROJET TAI – RECONNAISSANCE ET LOCALISATION D'OBJETS (SIFT)

Application de reconnaissance et localisation approximative de 15 objets dans
154 images de scenes, basee sur SIFT (OpenCV + NumPy), sans Deep Learning.


CONTRAINTES RESPECTEES

- Python, OpenCV, NumPy uniquement
- Aucun modele de Deep Learning (pas de CNN, YOLO, Transformers, etc.)
- Dataset non modifie


STRUCTURE DU PROJET

Projet_TAI_SIFT/
  Dataset/
    Object/                     (15 classes, images de reference)
    Scenes/                     (154 scenes)
    annotations_important.csv   (Ground Truth)
  sift_detector.py              (Membre 1 : SIFT detect + compute)
  feature_matching.py           (Membre 1 : BFMatcher, Lowe, filtrage)
  object_localization.py        (Membre 2 : homographie + RANSAC + polygone)
  multi_object_detection.py     (Membre 2 : multi-objets + NMS)
  visualization.py              (Membre 3 : les 2 images demandees)
  batch_processing.py           (Membre 3 : traitement des 154 scenes)
  evaluation.py                 (Membre 3 : Precision, Recall, F1, Mean IoU)
  planning.py                   (Travail commun)
  main.py                       (Travail commun : integration)
  test_task1.py                 (Tests Membre 1)
  test_matching.py
  test_parameters.py
  test_localization.py          (Tests Membre 2)
  test_localization_multi.py
  test_multi_detection.py
  visualize_matching.py
  Resultats/
    Matching/
    Detections/
    Metrics/
  requirements.txt
  README.md


INSTALLATION

pip install -r requirements.txt


UTILISATION

python main.py

Le menu permet de :
1. Detecter un objet unique (image de reference + scene)
2. Rechercher un objet par son nom
3. Detecter tous les objets d'une scene (multi-objets)
4. Traiter les 154 scenes et sauvegarder dans Resultats/
5. Evaluer les performances (Precision, Recall, F1, Mean IoU)

Note : main.py sera ajoute par le travail commun.


PIPELINE

1. SIFT : sift.detect puis sift.compute (comme dans le TP6)
2. Matching : BFMatcher(NORM_L2) + knnMatch(k=2)
3. Lowe Ratio Test : m.distance < ratio * n.distance (defaut 0.75)
4. Filtrage : deduplication par trainIdx (filter_matches)
5. Homographie + RANSAC : cv2.findHomography(..., cv2.RANSAC, ...)
6. Polygone : cv2.perspectiveTransform des 4 coins de la reference
7. Validation geometrique : is_valid_polygon
8. NMS : IoU + containment sur les polygones


PARAMETRES PRINCIPAUX

- ratio : 0.75 (Lowe Ratio Test)
- min_matches : 10 (seuil de correspondances)
- ransac_thresh : 5.0 (seuil RANSAC en pixels)
- min_inliers : 8 (inliers minimaux, positions distinctes)
- min_area : 500 (aire minimale du polygone)
- iou_thresh : 0.5 (seuil IoU pour le NMS)
- containment_thresh : 0.8 (seuil de containment pour le NMS)
- top_k : 5 (references testees par classe)


EQUIPE

- Membre 1 : SIFT, matching, Lowe, reconnaissance, recherche par nom
- Membre 2 : homographie, RANSAC, localisation, multi-objets, NMS
- Membre 3 : visualisation, traitement global, evaluation, metriques


TESTS

python test_task1.py
python test_localization.py
python test_localization_multi.py
python test_multi_detection.py
python test_parameters.py


REMARQUE

Le dataset n'est pas modifie. Les resultats generes dans Resultats/ sont
ignores par Git (voir .gitignore), seuls les .gitkeep sont versionnes.
