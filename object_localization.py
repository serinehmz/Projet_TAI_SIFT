"""Membre 2 : localisation d'un objet (homographie + RANSAC)."""

import cv2
import numpy as np


def reference_corners(ref_shape):
    """Les 4 coins de l'image de référence."""
    h, w = ref_shape[:2]
    return np.float32([[0, 0], [0, h - 1], [w - 1, h - 1], [w - 1, 0]])


def localize_object(matching_result, reference_image, scene_image,
                    min_matches=10, ransac_thresh=5.0, min_inliers=8):
    """Calcule le polygone de l'objet à partir des bonnes correspondances."""
    if matching_result is None or not matching_result.get("detected", False):
        return {"detected": False}

    kp_ref = matching_result["keypoints_ref"]
    kp_scene = matching_result["keypoints_scene"]
    good = matching_result["good_matches"]

    # Une homographie demande au moins 4 correspondances
    if len(good) < max(min_matches, 4):
        return {"detected": False}

    # queryIdx = référence, trainIdx = scène
    src_pts = np.float32([kp_ref[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_scene[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    # RANSAC cherche l'homographie soutenue par le plus de points
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, ransac_thresh)
    if H is None or mask is None:
        return {"detected": False}

    mask = mask.ravel()

    # On compte une seule fois les inliers situés au même pixel
    inliers = dst_pts.reshape(-1, 2)[mask == 1]
    num_inliers = len(np.unique(np.round(inliers), axis=0))
    if num_inliers < min_inliers:
        return {"detected": False}

    # Projection des coins de la référence dans la scène
    corners = reference_corners(reference_image.shape).reshape(-1, 1, 2)
    polygon = cv2.perspectiveTransform(corners, H).reshape(-1, 2)

    return {
        "detected": True,
        "polygon": polygon,
        "homography": H,
        "num_inliers": num_inliers,
        "mask": mask.tolist()
    }


def is_valid_polygon(polygon, scene_shape, ref_shape=None,
                     max_area_ratio=0.95, min_area=500):
    """Rejette les polygones géométriquement impossibles."""
    if polygon is None or len(polygon) != 4:
        return False

    h, w = scene_shape[:2]
    pts = polygon.astype(np.float32).reshape(-1, 1, 2)

    # Aire signée : son signe donne le sens de parcours des sommets
    area = cv2.contourArea(pts, oriented=True)
    if not min_area <= abs(area) <= max_area_ratio * w * h:
        return False

    # Sens inversé par rapport à la référence = image en miroir
    if ref_shape is not None:
        ref_area = cv2.contourArea(reference_corners(ref_shape), oriented=True)
        if area * ref_area <= 0:
            return False

    if not cv2.isContourConvex(pts):
        return False

    # Rejet si le polygone est entièrement hors de la scène
    xs, ys = polygon[:, 0], polygon[:, 1]
    return not (xs.max() < 0 or ys.max() < 0 or xs.min() > w or ys.min() > h)


def draw_polygon(image, polygon, color=(0, 255, 0), thickness=3, label=None):
    """Dessine le polygone et le nom sur une copie de l'image."""
    out = image.copy()
    if polygon is None:
        return out
    pts = polygon.astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(out, [pts], True, color, thickness)
    if label:
        x, y = pts[0][0]
        # max() garde le texte dans l'image
        position = (max(int(x), 0), max(int(y) - 10, 20))
        cv2.putText(out, label, position,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return out