import cv2
from sift_detector import load_image
from multi_object_detection import detect_all_objects
from object_localization import draw_polygon

scene = load_image("Dataset/Scenes/10006-color.png")

dets = detect_all_objects(scene)

print("Détections retenues :", len(dets))
for d in dets:
    print(f"  - {d['object_name']:15s} | inliers={d['num_inliers']} | score={d['score']}")

# Image 2 : polygones + noms uniquement
out = scene.copy()
colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255),
          (255, 255, 0), (255, 0, 255), (0, 255, 255)]

for i, d in enumerate(dets):
    out = draw_polygon(out, d["polygon"],
                       color=colors[i % len(colors)],
                       label=d["object_name"])

cv2.imwrite("test_multi_10006_polygons.png", out)
print("Image sauvegardée : test_multi_10006_polygons.png")