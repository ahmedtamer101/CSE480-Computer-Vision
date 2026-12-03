"""Use existing colour feature matrices to finish JSON + K-NN VAL grid.

Run on Google Colab after mounting Drive. No need to redownload the dataset.
This script never evaluates TEST or selects anything using TEST data.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from cse480.color import make_color_feature_dictionary
from cse480.knn import fit_standardizer, nearest_indices, predict_knn, transform_standardizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-dir", type=Path, required=True)
    args = parser.parse_args()

    project = args.project_dir
    features = project / "features"
    results = project / "results"
    results.mkdir(parents=True, exist_ok=True)

    required = (
        "X_train_color.npy", "y_train_color.npy",
        "X_val_color.npy", "y_val_color.npy",
    )
    missing = [name for name in required if not (features / name).is_file()]
    if missing:
        raise SystemExit(f"Missing files in {features}: {', '.join(missing)}")

    X_train = np.load(features / "X_train_color.npy")
    y_train = np.load(features / "y_train_color.npy")
    X_val = np.load(features / "X_val_color.npy")
    y_val = np.load(features / "y_val_color.npy")
    if X_train.shape[1] != 90 or X_val.shape[1] != 90:
        raise SystemExit("Expected 90 colour features per image")

    with (features / "feature_dictionary_color.json").open("w", encoding="utf-8") as f:
        json.dump(make_color_feature_dictionary(), f, indent=2, ensure_ascii=False)

    mean, std = fit_standardizer(X_train)
    Xtr = transform_standardizer(X_train, mean, std)
    Xva = transform_standardizer(X_val, mean, std)

    rows = []
    for distance in ("euclidean", "cosine"):
        candidates = nearest_indices(Xtr, Xva, distance=distance, max_k=15)
        for k in (3, 5, 9, 15):
            predicted = predict_knn(candidates, y_train, k)
            row = {
                "feature_set": "color",
                "distance": distance,
                "K": k,
                "VAL_accuracy": round(float(accuracy_score(y_val, predicted)), 6),
                "VAL_macro_F1": round(float(f1_score(y_val, predicted, average="macro")), 6),
            }
            rows.append(row)
            print(row)

    destination = results / "knn_grid_color_val.csv"
    with destination.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved JSON: {features / 'feature_dictionary_color.json'}")
    print(f"Saved VAL grid: {destination}")
    print("TEST was not used to select any settings.")


if __name__ == "__main__":
    main()
