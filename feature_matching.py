import cv2
from pathlib import Path

from sift_detector import (
    load_image,
    create_sift,
    extract_features
)

# Dataset paths
BASE_DIR = Path(__file__).resolve().parent

OBJECTS_DIR = BASE_DIR / "Dataset" / "Object"


# ==================================================
# 1. FEATURE MATCHING
# ==================================================

def match_features(descriptors_ref, descriptors_scene):
    """
    Match descriptors between reference and scene images
    using Brute Force Matcher.
    """

    if descriptors_ref is None or descriptors_scene is None:
        return []

    if len(descriptors_ref) == 0 or len(descriptors_scene) < 2:
        return []

    # Brute Force, comme dans le TP6
    bf = cv2.BFMatcher(cv2.NORM_L2)
    matches = bf.knnMatch(descriptors_ref, descriptors_scene, k=2)

    return matches


# ==================================================
# 2. LOWE RATIO TEST
# ==================================================

def apply_lowe_ratio_test(matches, ratio=0.75):
    """
    Keep matches that pass Lowe's Ratio Test.
    """

    good_matches = []

    for m, n in matches:
        if m.distance < ratio * n.distance:
            good_matches.append(m)

    return good_matches


# ==================================================
# 3. ADDITIONAL MATCH FILTERING
# ==================================================

def filter_matches(good_matches):
    """
    Remove duplicate correspondences that point
    to the same scene keypoint.
    """

    best_matches = {}

    for match in good_matches:

        scene_index = match.trainIdx

        if (
            scene_index not in best_matches
            or match.distance < best_matches[scene_index].distance
        ):
            best_matches[scene_index] = match

    filtered_matches = list(best_matches.values())

    filtered_matches.sort(
        key=lambda match: match.distance
    )

    return filtered_matches


# ==================================================
# 4. PRELIMINARY OBJECT RECOGNITION
# ==================================================

def is_object_detected(good_matches, min_matches=10):
    """
    Decide whether there are enough matches
    for a preliminary detection.
    """

    return len(good_matches) >= min_matches


# ==================================================
# 5. MATCH ONE REFERENCE IMAGE WITH ONE SCENE
# ==================================================

def match_object(reference_image, scene_image,
                 ratio=0.75, min_matches=10,
                 scene_features=None):
    """
    Compare one reference image with one scene image.

    scene_features : optional tuple (kp_scene, des_scene) déjà calculé
                     pour éviter de recalculer SIFT de la scène.

    Return keypoints, descriptors and matching results.
    """

    sift = create_sift()

    # Extract SIFT features (reference)
    kp_ref, des_ref = extract_features(
        reference_image, sift
    )

    # Scene features : utiliser le cache si fourni
    if scene_features is None:
        kp_scene, des_scene = extract_features(
            scene_image, sift
        )
    else:
        kp_scene, des_scene = scene_features

    # Match descriptors
    matches = match_features(
        des_ref,
        des_scene
    )

    # Apply Lowe's Ratio Test
    good_matches = apply_lowe_ratio_test(
        matches,
        ratio
    )

    # Apply additional filtering
    filtered_matches = filter_matches(
        good_matches
    )

    # Preliminary recognition
    detected = is_object_detected(
        filtered_matches,
        min_matches
    )

    return {
        "detected": detected,

        "keypoints_ref": kp_ref,
        "keypoints_scene": kp_scene,

        "descriptors_ref": des_ref,
        "descriptors_scene": des_scene,

        "matches": matches,
        "good_matches": filtered_matches,

        "num_keypoints_ref": len(kp_ref),
        "num_keypoints_scene": len(kp_scene),

        "num_matches": len(matches),
        "num_good_matches": len(filtered_matches)
    }


# ==================================================
# 6. GET AVAILABLE OBJECT CLASSES
# ==================================================

def get_object_names():
    """
    Return the names of all object class folders.
    """

    if not OBJECTS_DIR.is_dir():
        raise FileNotFoundError(
            f"Object folder not found: {OBJECTS_DIR}"
        )

    return sorted(
        folder.name
        for folder in OBJECTS_DIR.iterdir()
        if folder.is_dir()
    )


# ==================================================
# 7. SEARCH FOR AN OBJECT BY ITS NAME
# ==================================================

def match_object_by_name(object_name, scene_image,
                         ratio=0.75, min_matches=10,
                         scene_features=None):
    """
    Search for an object by its class name.

    Compare every reference image in the object's
    folder with the scene image.

    Return the best matching reference image.
    """

    object_folder = OBJECTS_DIR / object_name

    if not object_folder.is_dir():
        raise ValueError(
            f"Unknown object: {object_name}. "
            f"Available objects: {get_object_names()}"
        )

    extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp"
    }

    reference_paths = sorted(
        path for path in object_folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in extensions
    )

    if not reference_paths:
        raise ValueError(
            f"No reference images found for {object_name}"
        )

    best_result = None
    best_reference_path = None

    for reference_path in reference_paths:

        try:
            reference_image = load_image(reference_path)

        except FileNotFoundError:
            continue

        result = match_object(
            reference_image,
            scene_image,
            ratio,
            min_matches,
            scene_features=scene_features
        )

        if (
            best_result is None
            or result["num_good_matches"]
            > best_result["num_good_matches"]
        ):

            best_result = result
            best_reference_path = reference_path

    if best_result is None:
        raise ValueError(
            f"No readable reference images for {object_name}"
        )

    best_result["object_name"] = object_name

    best_result["reference_path"] = str(
        best_reference_path
    )

    best_result["num_reference_images"] = len(
        reference_paths
    )

    return best_result


# ==================================================
# 8. SEARCH ALL OBJECT CLASSES IN ONE SCENE
# ==================================================

def search_all_objects(scene_image,
                       ratio=0.75,
                       min_matches=10,
                       scene_features=None):
    """
    Search all available object classes in one scene.

    Return the best reference matching result
    for each object class.
    """

    results = {}

    object_names = get_object_names()

    for object_name in object_names:

        result = match_object_by_name(
            object_name,
            scene_image,
            ratio,
            min_matches,
            scene_features=scene_features
        )

        results[object_name] = result

    return results