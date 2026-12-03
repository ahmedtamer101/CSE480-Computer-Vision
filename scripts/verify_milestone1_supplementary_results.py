"""Verify all saved supplementary results and assemble Tables 1.1–1.5 without inference."""

import argparse
from collections import Counter
from math import isclose, isfinite
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from milestone1_comprehensive_common import ORIGINAL_FILES, ROOT, TEST_OUT, VAL_OUT, check_hashes, digest, read_json
from milestone1_revision_common import official_rows, verified_lock, write_json
from run_milestone1_val_v2 import read_csv, write_csv

LOCK_SHA = "3e504421dedeb1a4571f105ac2f1620d737ff9985391525df9656fd82f687689"
STAGE_A = VAL_OUT / "submission_evidence"
EVIDENCE = TEST_OUT / "submission_evidence"


def require(condition, error):
    if not condition:
        raise ValueError(error)


def verify(annotations):
    lock_path = VAL_OUT / "validation_lock.json"
    require(digest(lock_path) == LOCK_SHA, "The VAL lock differs from the authorized digest")
    lock = read_json(lock_path)
    verified_lock()
    originals = read_json(ORIGINAL_FILES)
    check_hashes(ROOT, originals)
    for field in ("split_sha256", "train_val_sha256", "test_input_sha256", "source_sha256"):
        check_hashes(ROOT, lock[field])
    check_hashes(VAL_OUT, lock["VAL_evidence_sha256"])
    stage_a = read_json(STAGE_A / "evidence_provenance.json")
    require(stage_a["lock_sha256"] == LOCK_SHA, "Stage A tables refer to a different VAL lock")
    check_hashes(STAGE_A, stage_a["files_sha256"])
    feature_manifest = ROOT / "features/milestone1_comprehensive_v3/feature_manifest.json"
    require(digest(feature_manifest) == lock["feature_manifest_sha256"], "Feature manifest changed")
    require(digest(annotations) == lock["annotation_sha256"], "Official annotation digest changed")
    labels = [label for _, label in official_rows(annotations, ("test",))["test"]]
    support = np.bincount(labels, minlength=37)

    execution = read_json(TEST_OUT / "execution_manifest.json")
    require(execution == {"lock_sha256": LOCK_SHA, "cases": lock["cases"]}, "Executed case list differs from the lock")
    records = read_csv(TEST_OUT / "val_vs_test.csv")
    expected_ids = [case["case_id"] for case in lock["cases"]]
    require(len(set(expected_ids)) == len(records) == 30 and expected_ids == [row["case_id"] for row in records],
            "Results must contain the 30 named cases in lock order")
    counts = Counter("mrmr" if row["variant"].startswith("mrmr_") else row["variant"] for row in records)
    require(counts == {"1nn": 9, "knn": 9, "mrmr": 12}, "Unexpected evaluation scope")

    metadata = read_json(TEST_OUT / "reproducibility.json")
    tracked = {"val_vs_test.csv", "execution_manifest.json", "table_1_2_full_test.csv",
               "table_1_3_selected_knn_test.csv", "table_1_4_mrmr_test.csv"}
    for row, case in zip(records, lock["cases"], strict=True):
        key = row["case_id"]
        tracked.update((f"cases/{key}.json", f"cases/{key}.started.json", f"confusion/{key}.npy", f"confusion/{key}.png"))
        finished = read_json(TEST_OUT / "cases" / f"{key}.json")
        require(row == {name: str(value) for name, value in finished.items()}, f"CSV and case record disagree: {key}")
        require(read_json(TEST_OUT / "cases" / f"{key}.started.json") == {"case_id": key}, f"Wrong execution marker: {key}")
        for field in ("case_id", "feature_key", "variant", "feature_count", "K", "distance", "VAL_accuracy",
                      "VAL_macro_F1", "VAL_prediction_s"):
            require(finished[field] == case[field], f"{key}: {field} differs from the lock")

        matrix = np.load(TEST_OUT / "confusion" / f"{key}.npy", allow_pickle=False)
        require(matrix.shape == (37, 37) and np.issubdtype(matrix.dtype, np.integer)
                and (matrix >= 0).all() and np.array_equal(matrix.sum(axis=1), support),
                f"Invalid class order or support in confusion matrix: {key}")
        hits = np.diag(matrix)
        denom = matrix.sum(axis=1) + matrix.sum(axis=0)
        f1_by_class = np.divide(2 * hits, denom, out=np.zeros(37), where=denom > 0)
        require(isclose(float(row["TEST_accuracy"]), float(hits.sum() / len(labels)), abs_tol=1e-15, rel_tol=0),
                f"Accuracy does not reconcile with the saved confusion matrix: {key}")
        require(isclose(float(row["TEST_macro_F1"]), float(f1_by_class.mean()), abs_tol=1e-15, rel_tol=0),
                f"Macro-F1 does not reconcile with the saved confusion matrix: {key}")
        times = [float(row[field]) for field in ("scaling_s", "neighbor_setup_s", "TEST_prediction_s",
                                                  "TEST_prediction_s_per_image")]
        require(all(isfinite(value) and value > 0 for value in times)
                and isclose(times[2] / len(labels), times[3], rel_tol=1e-12), f"Invalid measured timing: {key}")
        with Image.open(TEST_OUT / "confusion" / f"{key}.png") as img:
            require(img.format == "PNG" and min(img.size) >= 1000, f"Wrong confusion plot format: {key}")
            img.verify()

    require(metadata["lock_sha256"] == LOCK_SHA and metadata["count"] == 30 and metadata["software"] == lock["software"]
            and metadata["class_names"] == lock["class_names"] and metadata["fit_split"] == "TRAIN only"
            and metadata["hypers_selected_on"] == "VAL only" and metadata["peak_process_resident_bytes"] > 0,
            "Unexpected execution provenance")
    require(tracked == set(metadata["files_sha256"]), "Incomplete reproducibility checksum inventory")
    actual = {p.relative_to(TEST_OUT).as_posix() for p in TEST_OUT.rglob("*") if p.is_file() and EVIDENCE not in p.parents}
    require(actual == tracked | {"reproducibility.json"}, "Unexpected files in the execution output")
    check_hashes(TEST_OUT, metadata["files_sha256"])
    for name, expected in (
        ("table_1_2_full_test.csv", [r for r in records if r["variant"] in {"1nn", "knn"}]),
        ("table_1_3_selected_knn_test.csv", [r for r in records if r["variant"] == "knn"]),
        ("table_1_4_mrmr_test.csv", [r for r in records if r["variant"].startswith("mrmr_")]),
    ):
        require(read_csv(TEST_OUT / name) == expected, f"Wrong subset of results in {name}")
    return records, metadata, {
        "authorized_lock_sha256": LOCK_SHA, "historical_files_verified": len(originals),
        "reproducibility_files_verified": len(tracked), "reproducibility_sha256": digest(TEST_OUT / "reproducibility.json"),
        "case_counts": dict(counts), "numeric_confusion_matrices_verified": len(records),
        "confusion_pngs_verified": len(records), "confusion_shape": [37, 37], "test_images_per_case": len(labels),
        "scope": "Read-only verification using saved confusions. No new predictions or hyperparameter changes.",
    }


def add_test_fields(row, measured):
    case_id = measured["case_id"]
    row.update(TEST_accuracy=measured["TEST_accuracy"], TEST_macro_F1=measured["TEST_macro_F1"],
               TEST_prediction_s=measured["TEST_prediction_s"], TEST_prediction_s_per_image=measured["TEST_prediction_s_per_image"],
               confusion_npy=f"../confusion/{case_id}.npy", confusion_png=f"../confusion/{case_id}.png")


def build_tables(stage, records, metadata):
    by_id = {row["case_id"]: row for row in records}
    preprocessing = read_csv(STAGE_A / "table_1_1_preprocessing.csv")
    write_csv(stage / "table_1_1_preprocessing.csv", preprocessing)

    full = read_csv(STAGE_A / "table_1_2_feature_sets.csv")
    for row in full:
        row.pop("confusion_matrix_status")
        for variant, prefix in (("1nn", "1NN"), ("knn", "KNN")):
            measured = by_id[f"{row['feature_key']}__{variant}"]
            details = {}
            add_test_fields(details, measured)
            row.update({f"{prefix}_{name}": value for name, value in details.items()})
    write_csv(stage / "table_1_2_feature_sets.csv", full)

    grid = read_csv(STAGE_A / "table_1_3_knn_grid.csv")
    for row in grid:
        if row["selected_on_VAL"] == "True":
            add_test_fields(row, by_id[f"{row['feature_key']}__knn"])
        else:
            row.update(TEST_accuracy="", TEST_macro_F1="", TEST_prediction_s="", TEST_prediction_s_per_image="",
                       confusion_npy="", confusion_png="")
        row["TEST_status"] = "Measured locked winner" if row["selected_on_VAL"] == "True" else "VAL grid only"
    write_csv(stage / "table_1_3_knn_grid.csv", grid)

    mrmr = read_csv(STAGE_A / "table_1_4_mrmr.csv")
    rankings = read_json(VAL_OUT / "rankings.json")
    for row in mrmr:
        key, k = row["feature_key"], row["selected_features"]
        add_test_fields(row, by_id[f"{key}__mrmr_{k}"])
        ordered = rankings[key]["subsets"][k]
        row["selected_indices_in_rank_order"] = " ".join(str(item["index"]) for item in ordered)
        row["ranking_mapping_json"] = "../../milestone1_comprehensive_v3/rankings.json"
    write_csv(stage / "table_1_4_mrmr.csv", mrmr)

    costs = [row for row in read_csv(STAGE_A / "table_1_5_cost.csv") if row["section"] != "TEST inference"]
    device = f"{metadata['platform']} / {metadata['processor']}"
    timing_scope = {"scaling_s": "TRAIN scaling fit and TRAIN/TEST transforms",
                    "neighbor_setup_s": "Setup of the TRAIN neighbor reference",
                    "TEST_prediction_s": metadata["prediction_timing_scope"]}
    for row in records:
        for field, scope in timing_scope.items():
            inference = field == "TEST_prediction_s"
            costs.append(dict(section="TEST inference" if inference else field, feature=row["case_id"],
                              split="test" if inference else "train / test" if field == "scaling_s" else "train",
                              images=3669 if inference else "", total_s=row[field],
                              seconds_per_image=row["TEST_prediction_s_per_image"] if inference else "",
                              peak_resident_bytes="", device=device, status="Measured", scope=scope,
                              source=f"../cases/{row['case_id']}.json"))
    costs.append(dict(section="peak resident memory", feature="Complete supplementary TEST process", split="test", images="",
                      total_s="", seconds_per_image="", peak_resident_bytes=metadata["peak_process_resident_bytes"],
                      device=device, status="Measured", scope="Whole process including inputs, prediction, imports and figure rendering",
                      source="../reproducibility.json"))
    write_csv(stage / "table_1_5_cost.csv", costs)
    return preprocessing, full, grid, mrmr


def plot_test_cost(stage, records, names):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5.2), layout="constrained")
    for key, color in zip(names, plt.rcParams["axes.prop_cycle"].by_key()["color"], strict=False):
        for variant, marker in (("1nn", "^"), ("knn", "o"), ("mrmr", "s")):
            rows = [r for r in records if r["feature_key"] == key and r["variant"].startswith(variant)]
            ax.scatter([1e6 * float(row["TEST_prediction_s_per_image"]) for row in rows],
                       [100 * float(row["TEST_accuracy"]) for row in rows], marker=marker, color=color,
                       alpha=.8, label=names[key] if variant == "knn" else None)
    ax.set(xscale="log", xlabel="Prediction cost (µs per TEST image)", ylabel="TEST accuracy (%)", ylim=(0, 100),
           title="Supplementary TEST accuracy and prediction cost across 30 locked cases")
    ax.text(.02, .98, "Circles: tuned KNN   Triangles: 1-NN   Squares: mRMR subsets", transform=ax.transAxes,
            va="top", fontsize=8)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1, .5))
    fig.savefig(stage / "supplementary_test_accuracy_vs_cost.png", dpi=175)
    plt.close(fig)


def summary(stage, tables, records, metadata):
    preprocessing, full, _, mrmr = tables
    names = {row["feature_key"]: row["representation"] for row in full}
    lines = ["# Milestone 1 Tables 1.1–1.5 evidence", "",
             f"Supplementary run for the 30 cases under SHA-256 `{LOCK_SHA}`. The six earlier TEST outcomes retain their own historical protocol. All scores and measured costs below come from saved artifacts.", "",
             "## Table 1.1 · Preprocessing", "",
             "Euclidean 1-NN over 170 LBP features. The fixed descriptor and classifier isolate each preprocessing alternative. Timing covers TRAIN/VAL preprocessing and extraction as separate stages.", "",
             "| Variant | VAL accuracy | VAL macro-F1 | Preprocess + extract (ms/image) |",
             "|---|---:|---:|---:|"]
    for row in preprocessing:
        time = 1000 * (float(row["preprocessing_s_per_image"]) + float(row["lbp_extraction_s_per_image"]))
        title = row["configuration"] + (" (selected)" if row["selected_on_VAL"] == "True" else "")
        lines.append(f"| {title} | {float(row['VAL_accuracy']):.4%} | {float(row['VAL_macro_F1']):.6f} | {time:.3f} |")
    lines.extend(("", "[Complete Table 1.1](table_1_1_preprocessing.csv) · [Before/after examples](../../../features/milestone1_revision_v2/figures/preprocessing_before_after.png) · [Histograms](../../../features/milestone1_revision_v2/figures/preprocessing_histograms_by_units.png) · [VAL ablation plot](../../../docs/milestone1_assets/revision_v2/preprocessing_ablation_val_accuracy.png)", "",
                  "## Table 1.2 · Full feature sets", "", "Scores are accuracy / macro-F1. Each TEST case has a 37×37 integer confusion matrix and a labeled visualization.", "",
                  "| Feature set | Width | 1-NN VAL | 1-NN TEST | KNN VAL | KNN TEST |",
                  "|---|---:|---:|---:|---:|---:|"))
    for row in full:
        metrics = [f"{float(row[f'{classifier}_{split}_accuracy']):.4%} / {float(row[f'{classifier}_{split}_macro_F1']):.6f}"
                   for classifier in ("1NN", "KNN") for split in ("VAL", "TEST")]
        lines.append(f"| {row['representation']} | {row['features']} | {' | '.join(metrics)} |")
    lines.extend(("", "[Complete Table 1.2](table_1_2_feature_sets.csv) · [Confusion matrices and PNGs](../confusion)", "",
                  "## Table 1.3 · KNN grid", "",
                  "Each full feature set has 8 measured VAL rows (Euclidean and cosine at K=3, 5, 9 and 15), for 72 total. The nine preselected winners have paired TEST scores. Selection used VAL accuracy followed by macro-F1.", "",
                  "| Feature set | K | Distance | Selected VAL accuracy | TEST accuracy |",
                  "|---|---:|---|---:|---:|"))
    for row in records:
        if row["variant"] == "knn":
            lines.append(f"| {names[row['feature_key']]} | {row['K']} | {row['distance']} | {float(row['VAL_accuracy']):.4%} | {float(row['TEST_accuracy']):.4%} |")
    lines.extend(("", "[All 72 grid rows and the nine selected TEST rows](table_1_3_knn_grid.csv) · [VAL accuracy versus K](../../milestone1_comprehensive_v3/submission_evidence/knn_val_accuracy_all_feature_sets.png) · [VAL macro-F1 versus K](../../milestone1_comprehensive_v3/submission_evidence/knn_val_macro_f1_all_feature_sets.png)", "",
                  "## Table 1.4 · mRMR", "",
                  "Four independent TRAIN rankings supply the ordered k=20, 50 and 100 prefixes. Every prefix used its full feature set’s VAL-selected KNN setting. VAL selected k=100 for all four families.", "",
                  "| Feature set | k | VAL accuracy / macro-F1 | TEST accuracy / macro-F1 | TEST µs/image |",
                  "|---|---:|---:|---:|---:|"))
    for row in mrmr:
        metrics = [f"{float(row[f'{split}_accuracy']):.4%} / {float(row[f'{split}_macro_F1']):.6f}" for split in ("VAL", "TEST")]
        lines.append(f"| {names[row['feature_key']]} | {row['selected_features']} | {' | '.join(metrics)} | {1e6*float(row['TEST_prediction_s_per_image']):.1f} |")
    time = sum(float(row["TEST_prediction_s"]) for row in records)
    peak = metadata["peak_process_resident_bytes"] / 2**20
    lines.extend(("", "[Complete Table 1.4](table_1_4_mrmr.csv) · [Ordered rankings](../../milestone1_comprehensive_v3/rankings.json) · [Four sweep plots](../../milestone1_comprehensive_v3/submission_evidence/mrmr_val_accuracy_four_representations.png)", "",
                  "## Table 1.5 · Cost", "",
                  f"Across the 30 cases, the measured TEST prediction intervals total **{time:.3f} s**. The supplementary process peaked at **{peak:.1f} MiB** resident memory, including imports, inputs and figure rendering. Per-case timings separate scaling, neighbor setup and prediction. The table also records the available extraction measurements, four shared TRAIN ranking durations, VAL inference and VAL worker peaks. Unavailable raw-image and GPU measurements are labeled.", "",
                  "[Complete Table 1.5](table_1_5_cost.csv) · [TEST accuracy versus cost](supplementary_test_accuracy_vs_cost.png) · [Reproducibility metadata](../reproducibility.json) · [Verification record](verification.json)", ""))
    (stage / "evidence_summary.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    plot_test_cost(stage, records, names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--publish-evidence", action="store_true")
    args = parser.parse_args()
    records, metadata, proof = verify(args.annotations)
    if EVIDENCE.exists():
        existing = read_json(EVIDENCE / "verification.json")
        require(all(existing.get(k) == v for k, v in proof.items()), "Existing summary does not match the verified run")
        check_hashes(EVIDENCE, existing["evidence_sha256"])
    elif args.publish_evidence:
        with tempfile.TemporaryDirectory(dir=TEST_OUT, prefix=".verified_tables_") as temp:
            stage = Path(temp) / "bundle"
            stage.mkdir()
            tables = build_tables(stage, records, metadata)
            summary(stage, tables, records, metadata)
            write_json(stage / "verification.json", {**proof, "verifier_sha256": digest(Path(__file__)),
                       "evidence_sha256": {p.name: digest(p) for p in sorted(stage.iterdir())}})
            stage.rename(EVIDENCE)
    print("Verified 30 locked results, all saved scores, 30 confusion matrices and PNGs, timings and all original hashes.")
    if EVIDENCE.exists():
        print(f"Verified Tables 1.1–1.5 evidence at {EVIDENCE}")


if __name__ == "__main__":
    main()
