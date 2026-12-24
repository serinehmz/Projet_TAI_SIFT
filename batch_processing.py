"""Membre 3 : traite toutes les scènes, sauvegarde dans Résultats, puis évalue."""

from pathlib import Path

import cv2

from sift_detector import load_image
from multi_object_detection import detect_all_objects
from visualization import boxes_image, matches_image
from evaluation import (load_ground_truth, polygon_to_box, save_reports,
                        SCENES_DIR)

OUTPUT_DIR = Path(__file__).resolve().parent / "Résultats"
MATCHING_DIR = OUTPUT_DIR / "Matching"
DETECTIONS_DIR = OUTPUT_DIR / "Detections"


def save_image(path, image):
    # imencode + tofile : fonctionne avec l'accent de "Résultats" sous Windows
    cv2.imencode(".png", image)[1].tofile(str(path))


def main():
    truth = load_ground_truth()  # vérifié avant le long traitement
    MATCHING_DIR.mkdir(parents=True, exist_ok=True)
    DETECTIONS_DIR.mkdir(parents=True, exist_ok=True)
    predictions = {}
    scenes = sorted(SCENES_DIR.glob("*.png"))
    if not scenes:
        raise FileNotFoundError(f"Aucune scène dans {SCENES_DIR}")

    for number, path in enumerate(scenes, 1):
        print(f"{number}/{len(scenes)} {path.name}", flush=True)
        scene = load_image(path)
        detections = detect_all_objects(scene)

        save_image(MATCHING_DIR / f"{path.stem}.png",
                   matches_image(scene, detections))
        save_image(DETECTIONS_DIR / f"{path.stem}.png",
                   boxes_image(scene, detections))

        predictions[path.name] = [
            (d["object_name"], polygon_to_box(d["polygon"], scene.shape))
            for d in detections
        ]

    save_reports(predictions, truth)


if __name__ == "__main__":
    main()