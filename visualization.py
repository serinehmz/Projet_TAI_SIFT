"""Membre 3 : les deux images résultantes."""

import cv2
import numpy as np

from multi_object_detection import reference_features
from object_localization import draw_polygon

COLORS = [(0, 255, 0), (255, 128, 0), (0, 0, 255),
          (255, 255, 0), (255, 0, 255), (0, 255, 255)]
CELL_W, CELL_H = 160, 170  # case d'une image de référence


def boxes_image(scene, detections):
    """Image 2 : polygones et noms uniquement."""
    out = scene.copy()
    for i, d in enumerate(detections):
        out = draw_polygon(out, d["polygon"], color=COLORS[i % len(COLORS)],
                           label=d["object_name"])
    return out


def matches_image(scene, detections):
    """Image 1 : références en haut, scène en bas, correspondances inliers."""
    bottom = boxes_image(scene, detections)
    if not detections:
        return bottom

    scene_h, scene_w = scene.shape[:2]
    columns = max(1, scene_w // CELL_W)
    rows = (len(detections) + columns - 1) // columns
    top_h = rows * CELL_H
    width = max(scene_w, CELL_W)

    canvas = np.zeros((top_h + scene_h, width, 3), np.uint8)
    canvas[top_h:, :scene_w] = bottom

    for i, d in enumerate(detections):
        color = COLORS[i % len(COLORS)]
        reference = reference_features(d["reference_path"])[0]
        h, w = reference.shape[:2]
        # réduire la référence pour qu'elle tienne dans sa case
        scale = min(1.0, (CELL_W - 10) / w, (CELL_H - 30) / h)
        small = cv2.resize(reference, None, fx=scale, fy=scale)
        x = (i % columns) * CELL_W + 5
        y = (i // columns) * CELL_H + 25
        canvas[y:y + small.shape[0], x:x + small.shape[1]] = small
        cv2.putText(canvas, d["object_name"], (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        result = d["match_result"]
        for match, inlier in zip(result["good_matches"], d["mask"]):
            if not inlier:
                continue
            xr, yr = result["keypoints_ref"][match.queryIdx].pt
            xs, ys = result["keypoints_scene"][match.trainIdx].pt
            start = (int(x + xr * scale), int(y + yr * scale))
            end = (int(xs), int(top_h + ys))  # décalage vertical de la scène
            cv2.line(canvas, start, end, color, 1, cv2.LINE_AA)
            cv2.circle(canvas, start, 3, color, 1)
            cv2.circle(canvas, end, 3, color, 1)
    return canvas