
import cv2
import matplotlib.pyplot as plt

from sift_detector import load_image
from feature_matching import match_object_by_name


# Load the scene
scene = load_image(
   "Dataset/Scenes/10105-color.png"
)

# Search for one object
result = match_object_by_name(
    "Casquette Blanche",
    scene,
   ratio=0.75,
    min_matches=10
)

# Load the best reference image
reference = load_image(
    result["reference_path"]
)

# Draw retained matches
matched_image = cv2.drawMatches(
    reference,
    result["keypoints_ref"],
    scene,
    result["keypoints_scene"],
    result["good_matches"],
    None,
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)

# Convert BGR to RGB
matched_image = cv2.cvtColor(
    matched_image,
    cv2.COLOR_BGR2RGB
)

# Display
plt.figure(figsize=(15, 7))
plt.imshow(matched_image)
plt.title("SIFT Matching - Casquette Blanche - Scene 10105 - Ratio 0.80")
plt.axis("off")
plt.show()

print("Reference:", result["reference_path"])
print("Good matches:", result["num_good_matches"])
print("Detected:", result["detected"])
