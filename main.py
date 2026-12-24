"""Point d'entrée du projet Projet_TAI_SIFT."""

import sys
from pathlib import Path

import cv2

from sift_detector import load_image
from feature_matching import match_object, match_object_by_name, get_object_names
from multi_object_detection import best_localization_for_class, detect_all_objects
from object_localization import localize_object, is_valid_polygon
from visualization import matches_image, boxes_image

BASE_DIR = Path(__file__).resolve().parent
SCENES_DIR = BASE_DIR / "Dataset" / "Scenes"
OUTPUT_DIR = BASE_DIR / "Résultats" / "Demo"

# Mêmes valeurs que la détection multi-objets
RATIO, MIN_MATCHES, MIN_INLIERS = 0.80, 7, 6

USAGE = """Utilisation :
  python main.py                                  menu
  python main.py objet <reference> <scene>        image de référence + scène
  python main.py nom "<objet>" <scene>            nom de l'objet + scène
  python main.py scene <scene>                    tous les objets d'une scène
  python main.py batch                            toutes les scènes + métriques
  python main.py evaluate                         métriques uniquement
  python main.py evaluate --sans-refs             test sans les références de la scène
  python main.py interface                        interface Tkinter

<scene> est un chemin ou un nom de fichier, par exemple 10006-color.png"""


def load_scene(text):
    """Accepte un chemin complet ou le nom d'une scène du dataset."""
    path = Path(text.strip().strip('"'))
    if not path.is_file():
        path = SCENES_DIR / path
    return load_image(path), path.stem


def save_results(scene, detections, name):
    """Enregistre les deux images : correspondances et polygones."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for prefix, image in (("matching", matches_image(scene, detections)),
                          ("detection", boxes_image(scene, detections))):
        path = OUTPUT_DIR / f"{prefix}_{name}.png"
        image_bytes = cv2.imencode(".png", image)[1]
        image_bytes.tofile(str(path))  # fonctionne avec l'accent de Résultats
        print("Image enregistrée :", path)


def run_reference(reference_path, scene_text):
    """Partie 1 : une image de référence et une image de scène."""
    reference_path = reference_path.strip().strip('"')
    reference = load_image(reference_path)
    scene, scene_name = load_scene(scene_text)

    result = match_object(reference, scene, ratio=RATIO, min_matches=MIN_MATCHES)
    location = localize_object(result, reference, scene,
                               min_matches=MIN_MATCHES, min_inliers=MIN_INLIERS)

    if not location["detected"] or not is_valid_polygon(
            location["polygon"], scene.shape, ref_shape=reference.shape):
        print(f"Objet non détecté ({result['num_good_matches']} bonnes "
              "correspondances).")
        return

    print(f"Objet détecté : {location['num_inliers']} inliers RANSAC.")
    detection = {"object_name": Path(reference_path).parent.name,
                 "reference_path": reference_path,
                 "match_result": result,
                 "mask": location["mask"],
                 "polygon": location["polygon"]}
    save_results(scene, [detection], f"{scene_name}_reference")


def run_name(object_name, scene_text):
    """Partie 1 : recherche directement par le nom de l'objet."""
    if object_name not in get_object_names():
        print("Objet inconnu. Objets disponibles :", ", ".join(get_object_names()))
        return
    scene, scene_name = load_scene(scene_text)
    detection = best_localization_for_class(object_name, scene)
    if detection is None:
        # indication utile : le meilleur matching avant la géométrie
        best = match_object_by_name(object_name, scene, RATIO, MIN_MATCHES)
        print(f"{object_name} non détecté ({best['num_good_matches']} bonnes "
              "correspondances).")
        return
    print(f"{object_name} détecté : {detection['num_inliers']} inliers RANSAC.")
    save_results(scene, [detection],
                 f"{scene_name}_{object_name.replace(' ', '_')}")


def run_scene(scene_text):
    """Partie 2 : tous les objets d'une scène."""
    scene, scene_name = load_scene(scene_text)
    detections = detect_all_objects(scene)
    print(len(detections), "objet(s) détecté(s)")
    for d in detections:
        print(f"  - {d['object_name']} : {d['num_inliers']} inliers")
    save_results(scene, detections, scene_name)


def run_batch():
    import batch_processing
    batch_processing.main()


def run_evaluate(*options):
    import evaluation
    evaluation.main()  # lit l'option --sans-refs dans sys.argv


def run_interface():
    import interface  # la fenêtre s'ouvre à l'import


# commande : (fonction, questions posées dans le menu)
COMMANDS = {
    "objet": (run_reference, ["Image de référence : ", "Scène : "]),
    "nom": (run_name, ["Nom de l'objet : ", "Scène : "]),
    "scene": (run_scene, ["Scène : "]),
    "batch": (run_batch, []),
    "evaluate": (run_evaluate, []),
    "interface": (run_interface, []),
}


def run(command, args):
    try:
        COMMANDS[command][0](*args)
    except (FileNotFoundError, ValueError) as error:
        print("Erreur :", error)


def menu():
    names = list(COMMANDS)
    while True:
        print()
        for number, name in enumerate(names, 1):
            print(f"{number}. {name}")
        choice = input("Choix (0 pour quitter) : ").strip()
        if choice == "0":
            return
        if not choice.isdigit() or not 1 <= int(choice) <= len(names):
            print("Choix invalide.")
            continue
        command = names[int(choice) - 1]
        run(command, [input(question) for question in COMMANDS[command][1]])


def main():
    if len(sys.argv) == 1:
        menu()
        return
    command, args = sys.argv[1], sys.argv[2:]
    valid = command in COMMANDS and (
        len(args) == len(COMMANDS[command][1])
        or (command == "evaluate" and args == ["--sans-refs"]))
    if valid:
        run(command, args)
    else:
        print(USAGE)


if __name__ == "__main__":
    main()