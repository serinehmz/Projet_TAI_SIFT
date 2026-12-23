"""Membre 3 : évaluation (Precision, Recall, F1-score, IoU)."""

import csv
import io
from contextlib import redirect_stdout
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
GT_FILE = BASE_DIR / "Dataset" / "annotations_important.csv"
SCENES_DIR = BASE_DIR / "Dataset" / "Scenes"
METRICS_DIR = BASE_DIR / "Résultats" / "Metrics"


# 1. Lecture des annotations : {scene: [(objet, boite), ...]}
def load_ground_truth(path=GT_FILE):
    truth = {}
    with open(path, newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            box = tuple(float(row[k]) for k in ("x", "y", "w", "h"))
            truth.setdefault(row["scene"], []).append((row["object"], box))
    return truth


# 2. Polygone -> rectangle (x, y, w, h), limité à l'image
def polygon_to_box(polygon, scene_shape):
    height, width = scene_shape[:2]
    xs = [min(max(float(p[0]), 0), width) for p in polygon]
    ys = [min(max(float(p[1]), 0), height) for p in polygon]
    return (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))


# 3. IoU entre deux rectangles
def box_iou(a, b):
    width = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    height = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    inter = max(width, 0) * max(height, 0)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


# 4. Métriques à partir des compteurs
def scores(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    total = precision + recall
    f1 = 2 * precision * recall / total if total else 0.0
    return precision, recall, f1


# 5. Evaluation
def evaluate(predictions, truth, use_iou=False, iou_thresh=0.5):
    """
    predictions : {scene: [(objet, boite), ...]}
    use_iou=False : seule l'identité de l'objet compte.
    use_iou=True  : il faut aussi IoU >= iou_thresh.
    """
    classes = sorted({name for items in truth.values() for name, _ in items}
                     | {name for items in predictions.values() for name, _ in items})
    counts = {c: {"tp": 0, "fp": 0, "fn": 0, "ious": []} for c in classes}

    for scene in set(truth) | set(predictions):
        remaining = list(truth.get(scene, []))
        for name, box in predictions.get(scene, []):
            # annotations de la même classe pas encore utilisées
            found = [(box_iou(box, gt_box), i)
                     for i, (gt_name, gt_box) in enumerate(remaining)
                     if gt_name == name]
            iou, index = max(found, default=(0.0, None))
            if index is not None and (not use_iou or iou >= iou_thresh):
                counts[name]["tp"] += 1
                counts[name]["ious"].append(iou)
                remaining.pop(index)
            else:
                counts[name]["fp"] += 1
        for name, _ in remaining:
            counts[name]["fn"] += 1

    return counts


# 6. Affichage : par classe puis global
def print_report(counts, title, show_iou=False):
    def line(label, c):
        p, r, f1 = scores(c["tp"], c["fp"], c["fn"])
        text = (f"{label:22s} TP={c['tp']:3d} FP={c['fp']:3d} FN={c['fn']:3d} "
                f"P={p:.3f} R={r:.3f} F1={f1:.3f}")
        if show_iou:
            mean = sum(c["ious"]) / len(c["ious"]) if c["ious"] else 0.0
            text += f" mIoU={mean:.3f}"
        print(text)

    print(f"\n===== {title} =====")
    for name, c in counts.items():
        line(name, c)
    total = {k: sum((c[k] for c in counts.values()), [] if k == "ious" else 0)
             for k in ("tp", "fp", "fn", "ious")}
    line("GLOBAL", total)


# 7. Lancer le système sur toutes les scènes annotées
def run_system(truth, **params):
    from sift_detector import load_image
    from multi_object_detection import detect_all_objects

    predictions = {}
    for number, scene_name in enumerate(sorted(truth), 1):
        print(f"{number}/{len(truth)} {scene_name}", flush=True)
        image = load_image(SCENES_DIR / scene_name)
        predictions[scene_name] = [
            (d["object_name"], polygon_to_box(d["polygon"], image.shape))
            for d in detect_all_objects(image, **params)
        ]
    return predictions


# 8. Les deux rapports, affichés puis enregistrés dans Résultats/Metrics
def save_reports(predictions, truth):
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    text = io.StringIO()
    with redirect_stdout(text):
        print_report(evaluate(predictions, truth),
                     "RECONNAISSANCE (sans localisation)")
        print_report(evaluate(predictions, truth, use_iou=True),
                     "RECONNAISSANCE + LOCALISATION (IoU >= 0.5)", show_iou=True)
    print(text.getvalue())
    (METRICS_DIR / "metrics.txt").write_text(text.getvalue(), encoding="utf-8")


def main():
    truth = load_ground_truth()
    save_reports(run_system(truth), truth)


if __name__ == "__main__":
    main()