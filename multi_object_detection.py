"""Membre 2 : détection de tous les objets d'une scène + NMS."""

from functools import lru_cache

import cv2
import numpy as np

from sift_detector import load_image, extract_features
from feature_matching import (OBJECTS_DIR, get_object_names, match_features,
                              apply_lowe_ratio_test, filter_matches)
from object_localization import localize_object, is_valid_polygon


# 1. Recouvrement entre deux polygones
def _intersection(poly1, poly2):
    p1 = poly1.astype(np.float32).reshape(-1, 1, 2)
    p2 = poly2.astype(np.float32).reshape(-1, 1, 2)
    inter, _ = cv2.intersectConvexConvex(p1, p2)
    return inter, cv2.contourArea(p1), cv2.contourArea(p2)


def polygon_iou(poly1, poly2):
    """Intersection / union."""
    inter, area1, area2 = _intersection(poly1, poly2)
    union = area1 + area2 - inter
    return float(inter / union) if union > 0 else 0.0


def polygon_containment(poly_inside, poly_outside):
    """Part de poly_inside située dans poly_outside."""
    inter, area1, _ = _intersection(poly_inside, poly_outside)
    return float(inter / area1) if area1 > 0 else 0.0


# 2. Suppression des doublons
def nms_detections(detections, iou_thresh=0.5, containment_thresh=0.8):
    """Garde les meilleurs scores et retire ce qui les recouvre trop."""
    keep = []
    for d in sorted(detections, key=lambda d: d["score"], reverse=True):
        duplicate = any(
            polygon_iou(k["polygon"], d["polygon"]) >= iou_thresh
            or polygon_containment(d["polygon"], k["polygon"]) >= containment_thresh
            or polygon_containment(k["polygon"], d["polygon"]) >= containment_thresh
            for k in keep
        )
        if not duplicate:
            keep.append(d)
    return keep


# 3. SIFT des références : calculé une seule fois puis gardé en mémoire
@lru_cache(maxsize=None)
def reference_features(path):
    image = load_image(path)
    keypoints, descriptors = extract_features(image)
    return image, keypoints, descriptors


def _list_reference_paths(object_name):
    folder = OBJECTS_DIR / object_name
    if not folder.is_dir():
        raise ValueError(f"Objet inconnu : {object_name}")
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in exts)


# 4. Meilleure localisation d'une classe
def best_localization_for_class(object_name, scene_image, top_k=5,
                                ratio=0.75, min_matches=10,
                                ransac_thresh=5.0, min_inliers=8,
                                scene_feats=None):
    """Retourne la meilleure détection de l'objet, ou None."""
    if scene_feats is None:
        scene_feats = extract_features(scene_image)
    kp_scene, des_scene = scene_feats

    # a) matching avec chaque image de référence
    candidates = []
    for path in _list_reference_paths(object_name):
        try:
            ref_img, kp_ref, des_ref = reference_features(path)
        except FileNotFoundError:
            continue
        good = filter_matches(apply_lowe_ratio_test(
            match_features(des_ref, des_scene), ratio))
        if len(good) >= min_matches:
            candidates.append((path, ref_img, {
                "detected": True,
                "keypoints_ref": kp_ref,
                "keypoints_scene": kp_scene,
                "good_matches": good,
                "num_good_matches": len(good)
            }))

    # b) géométrie sur les top_k références, on garde le plus d'inliers
    candidates.sort(key=lambda c: c[2]["num_good_matches"], reverse=True)
    best = None
    for path, ref_img, res in candidates[:top_k]:
        loc = localize_object(res, ref_img, scene_image,
                              min_matches=min_matches,
                              ransac_thresh=ransac_thresh,
                              min_inliers=min_inliers)
        if not loc["detected"]:
            continue
        if not is_valid_polygon(loc["polygon"], scene_image.shape,
                                ref_shape=ref_img.shape):
            continue
        if best is None or loc["num_inliers"] > best["num_inliers"]:
            best = {
                "object_name": object_name,
                "polygon": loc["polygon"],
                "homography": loc["homography"],
                "num_inliers": loc["num_inliers"],
                "score": loc["num_inliers"],
                "mask": loc["mask"],
                "reference_path": str(path),
                "match_result": res
            }
    return best


# 5. Tous les objets de la scène
def detect_all_objects(scene_image, ratio=0.75, min_matches=10,
                       ransac_thresh=5.0, min_inliers=8,
                       iou_thresh=0.5, top_k=5, containment_thresh=0.8):
    scene_feats = extract_features(scene_image)  # une seule fois par scène

    detections = []
    for name in get_object_names():
        det = best_localization_for_class(
            name, scene_image, top_k=top_k, ratio=ratio,
            min_matches=min_matches, ransac_thresh=ransac_thresh,
            min_inliers=min_inliers, scene_feats=scene_feats)
        if det is not None:
            detections.append(det)

    return nms_detections(detections, iou_thresh, containment_thresh)