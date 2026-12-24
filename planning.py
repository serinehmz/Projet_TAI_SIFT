"""Organisation du projet (trinôme)."""

PLANNING = {
    "Membre 1 - SIFT, matching, reconnaissance": [
        ("sift_detector.py", "terminé"),
        ("feature_matching.py", "terminé"),
    ],
    "Membre 2 - localisation, multi-objets": [
        ("object_localization.py", "terminé"),
        ("multi_object_detection.py", "terminé"),
    ],
    "Membre 3 - résultats et évaluation": [
        ("visualization.py", "à tester sur le dataset"),
        ("batch_processing.py", "à tester sur le dataset"),
        ("evaluation.py", "à tester sur le dataset"),
        ("Analyse des résultats", "à faire"),
    ],
}

if __name__ == "__main__":
    for member, tasks in PLANNING.items():
        print(member)
        for name, state in tasks:
            print(f"  - {name} : {state}")