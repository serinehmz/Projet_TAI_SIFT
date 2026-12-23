"""Point d'entrée du projet Projet_TAI_SIFT."""

import sys

USAGE = """Utilisation :
  python main.py interface   interface graphique
  python main.py batch       toutes les scènes + métriques
  python main.py evaluate    métriques uniquement"""


def main():
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "interface":
        import interface  # la fenêtre s'ouvre à l'import
    elif command == "batch":
        import batch_processing
        batch_processing.main()
    elif command == "evaluate":
        import evaluation
        evaluation.main()
    else:
        print(USAGE)


if __name__ == "__main__":
    main()
