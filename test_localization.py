import cv2
from sift_detector import load_image
from multi_object_detection import best_localization_for_class
from object_localization import draw_polygon

scene = load_image("Dataset/Scenes/10105-color.png")
det = best_localization_for_class("Casquette Blanche", scene)

print("Detected :", det is not None)
if det is not None:
    print("Inliers RANSAC :", det["num_inliers"])
    print("Reference :", det["reference_path"])
    out = draw_polygon(scene, det["polygon"], label="Casquette Blanche")
    cv2.imwrite("test_loc_casquette.png", out)
    print("Polygone valide -> test_loc_casquette.png")