import cv2
from sift_detector import load_image
from multi_object_detection import best_localization_for_class
from object_localization import draw_polygon

CASES = [
    ("10006-color.png", "Assiette",      True),
    ("10006-color.png", "Bol Jaune",     True),
    ("10006-color.png", "Mug Jaune",     True),
    ("10006-color.png", "Cereal Flakes", False),
]

for scene_file, obj, expected in CASES:
    scene = load_image(f"Dataset/Scenes/{scene_file}")
    det = best_localization_for_class(obj, scene)
    detected = det is not None
    ok = "OK" if detected == expected else "!! INATTENDU"
    inliers = det["num_inliers"] if det else 0
    print(f"[{ok}] {obj:15s} | inliers={inliers} | loc={detected}")

    if detected:
        cv2.imwrite(f"test_loc_{obj.replace(' ', '_')}.png",
                    draw_polygon(scene, det["polygon"], label=obj))