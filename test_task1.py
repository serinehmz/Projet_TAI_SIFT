
  #Tests your main functionalities
from sift_detector import load_image
from feature_matching import (
    get_object_names,
    match_object,
    match_object_by_name,
    search_all_objects
)


# ==================================================
# TEST 1: LOAD ONE SCENE IMAGE
# ==================================================

scene_path = "Dataset/Scenes/10006-color.png"

scene_image = load_image(scene_path)

print("Scene loaded successfully!")


# ==================================================
# TEST 2: DISPLAY ALL OBJECT CLASSES
# ==================================================

object_names = get_object_names()

print("\nAVAILABLE OBJECT CLASSES:")
print("-------------------------")

for name in object_names:
    print(name)

print("\nTotal classes:", len(object_names))


# ==================================================
# TEST 3: MATCH ONE REFERENCE WITH ONE SCENE
# ==================================================

reference_path = "Dataset/Object/Assiette/00148.png"

reference_image = load_image(reference_path)

result = match_object(
    reference_image,
    scene_image
)

print("\nONE REFERENCE IMAGE TEST:")
print("-------------------------")

print("Reference keypoints:",
      result["num_keypoints_ref"])

print("Scene keypoints:",
      result["num_keypoints_scene"])

print("Matches before Lowe:",
      result["num_matches"])

print("Good matches:",
      result["num_good_matches"])

print("Object detected:",
      result["detected"])


# ==================================================
# TEST 4: SEARCH BY OBJECT NAME
# ==================================================

object_name = "Bol Vert"

result = match_object_by_name(
    object_name,
    scene_image
)

print("\nSEARCH BY OBJECT NAME:")
print("----------------------")

print("Object:", object_name)

print("Reference images:",
      result["num_reference_images"])

print("Best reference:",
      result["reference_path"])

print("Good matches:",
      result["num_good_matches"])

print("Detected:",
      result["detected"])


# ==================================================
# TEST 5: SEARCH ALL 15 OBJECT CLASSES
# ==================================================

print("\nSEARCHING ALL OBJECT CLASSES...")
print("--------------------------------")

all_results = search_all_objects(
    scene_image,
    ratio=0.75,
    min_matches=10
)

for name, result in all_results.items():

    print(
        f"{name}: "
        f"{result['num_good_matches']} good matches | "
        f"Detected: {result['detected']}"
    )

print("\nALL TESTS FINISHED.")
