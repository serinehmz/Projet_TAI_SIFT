
from sift_detector import load_image, extract_features

from feature_matching import (
    match_features,
    apply_lowe_ratio_test,
    filter_matches,
    is_object_detected
)


# 1. Load reference and scene images
reference = load_image("Dataset/Object/Assiette/00148.png")
scene = load_image("Dataset/Scenes/10006-color.png")


# 2. Extract SIFT features
kp_ref, des_ref = extract_features(reference)
kp_scene, des_scene = extract_features(scene)


# 3. Match descriptors
matches = match_features(des_ref, des_scene)


# 4. Apply Lowe's Ratio Test
good_matches = apply_lowe_ratio_test(matches, ratio=0.85)


# 5. Filter matches
filtered_matches = filter_matches(good_matches, min_matches=10)


# 6. Check object detection
detected = is_object_detected(good_matches, min_matches=10)


# 7. Display results
print("Reference keypoints:", len(kp_ref))
print("Scene keypoints:", len(kp_scene))
print("Matches before Lowe:", len(matches))
print("Matches after Lowe:", len(good_matches))
print("Matches after filtering:", len(filtered_matches))
print("Object detected:", detected)
