"""Compare plusieurs réglages. Usage : python tuning.py [pas]  (1 = toutes les scènes)"""

import sys

from evaluation import load_ground_truth, run_system, evaluate, scores

CONFIGS = {
    "actuel":         {},
    "ratio 0.80":     {"ratio": 0.80},
    "min_matches 7":  {"min_matches": 7},
    "min_inliers 6":  {"min_inliers": 6},
    "permissif":      {"ratio": 0.80, "min_matches": 7, "min_inliers": 6},
}


def global_scores(predictions, truth):
    counts = evaluate(predictions, truth, use_iou=True).values()
    return scores(*(sum(c[k] for c in counts) for k in ("tp", "fp", "fn")))


def main():
    step = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    truth = load_ground_truth()
    truth = {name: truth[name] for name in sorted(truth)[::step]}

    lines = []
    for label, params in CONFIGS.items():
        print(f"\n--- {label} ---")
        p, r, f1 = global_scores(run_system(truth, **params), truth)
        lines.append(f"{label:16s} P={p:.3f} R={r:.3f} F1={f1:.3f}")

    print(f"\nAvec IoU >= 0.5, sur {len(truth)} scènes :")
    print("\n".join(lines))


if __name__ == "__main__":
    main()