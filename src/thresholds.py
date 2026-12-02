"""Aplicar una única política de umbrales a predicciones guardadas de validación.

No carga modelos ni predice sobre holdout/test. No cambia informes o referencias anteriores.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

try:
    from .metrics import FINE, fit_thresholds, metrics
except ImportError:
    from src.metrics import FINE, fit_thresholds, metrics

ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / "configs/threshold_policy.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def fit_fixed(labels, probabilities, policy):
    global_threshold, local_thresholds = fit_thresholds(
        labels, probabilities, FINE,
        min_support=policy["min_positive_and_negative_rows"],
    )
    alpha = policy["local_weight"]
    thresholds = alpha * local_thresholds + (1 - alpha) * global_threshold
    return global_threshold, local_thresholds, thresholds


def calibrate_run(run, require_completed=True):
    run = Path(run).resolve()
    execution_path = run / "execution.json"
    # El notebook interactivo no crea execution.json; su entrenamiento sí guarda
    # metadatos y predicciones, que se validan antes de cualquier calibración.
    state = (json.loads(execution_path.read_text()) if execution_path.exists()
             else {"mode": "train", "status": "notebook"})
    if state.get("mode") != "train" or (require_completed and state.get("status") != "completed"):
        raise ValueError(f"Se requiere un entrenamiento completado: {run.name}")
    policy = json.loads(POLICY_PATH.read_text())
    if (policy["id"] != "fine_shrink_0.5_v1" or policy["local_weight"] != 0.5
            or policy["min_positive_and_negative_rows"] != 10):
        raise ValueError("La política v1 está fijada; crear otra versión para cambiarla.")
    prediction_path = run / "validation_predictions.npz"
    metadata_path = run / "run_metadata.json"
    signature = {"policy_sha256": digest(POLICY_PATH),
                 "predictions_sha256": digest(prediction_path),
                 "metadata_sha256": digest(metadata_path)}
    report_path = run / "fixed_validation_metrics.json"
    thresholds_path = run / "thresholds.json"
    if report_path.exists() and thresholds_path.exists():
        previous = json.loads(report_path.read_text())
        if (previous.get("input_signature") == signature
                and previous.get("thresholds_sha256") == digest(thresholds_path)):
            return previous
    manifest = json.loads((ROOT / "configs/particion/shared.json").read_text())
    metadata = json.loads(metadata_path.read_text())
    if (metadata["dataset_fingerprint"] != manifest["dataset_fingerprint"]
            or metadata["label_order"] != manifest["label_order"]
            or metadata["trained_row_ids"] != manifest["training_row_ids"]):
        raise ValueError(f"Dataset, etiquetas o entrenamiento distintos del acuerdo: {run.name}")
    with np.load(prediction_path, allow_pickle=False) as data:
        ids = data["row_ids"]
        if not np.array_equal(ids, manifest["partitions"]["validation"]):
            raise ValueError("Solo se admiten exactamente las filas de validación compartidas.")
        labels = data["labels"].copy()
        probabilities = data["probabilities"].copy()
    expected_shape = (len(ids), len(manifest["label_order"]))
    if (labels.shape != expected_shape or probabilities.shape != expected_shape
            or not np.isin(labels, [0, 1]).all()
            or not np.isfinite(probabilities).all()
            or np.any((probabilities < 0) | (probabilities > 1))):
        raise ValueError("Predicciones o etiquetas de validación inválidas.")
    labels = labels.astype(int)
    assignments = pd.read_csv(ROOT / "configs/particion/assignments.csv").set_index("row_id")
    groups = assignments.loc[ids, "group_id"].to_numpy()
    global_threshold, local_thresholds, thresholds = fit_fixed(labels, probabilities, policy)
    out_of_fold = np.zeros_like(labels, dtype=bool)
    for calibration, evaluation in GroupKFold(n_splits=3).split(probabilities, labels, groups):
        if set(groups[calibration]) & set(groups[evaluation]):
            raise ValueError("Fuga de duplicados en la calibración cruzada.")
        _, _, fold_thresholds = fit_fixed(labels[calibration], probabilities[calibration], policy)
        out_of_fold[evaluation] = probabilities[evaluation] >= fold_thresholds
    threshold_report = {"policy_id": policy["id"], "input_signature": signature,
                        "label_order": manifest["label_order"], "mode": "fine_shrink_0.5",
                        "calibration_partition": "validation", "local_weight": 0.5,
                        "min_positive_and_negative_rows": 10,
                        "global_threshold": global_threshold,
                        "local_thresholds": local_thresholds.tolist(),
                        "thresholds": thresholds.tolist(), "grid": FINE.tolist(),
                        "positive_support_rows": labels.sum(axis=0).tolist(),
                        "holdout_used": False}
    write_json(thresholds_path, threshold_report)
    report = {"policy_id": policy["id"], "input_signature": signature,
              "thresholds_sha256": digest(thresholds_path),
              "validation": metrics(labels, probabilities >= thresholds),
              "crossfit": metrics(labels, out_of_fold),
              "crossfit_note": "Threshold calibration only; checkpoints/models already selected on validation. Not an independent model evaluation.",
              "validation_rows": len(ids), "validation_groups": len(np.unique(groups)),
              "holdout_used": False}
    write_json(report_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--run", type=Path)
    choice.add_argument("--all", action="store_true")
    args = parser.parse_args()
    if args.run:
        runs = [args.run]
    else:
        runs = []
        for run in sorted((ROOT / "results/transformers").iterdir()):
            execution = run / "execution.json"
            if not execution.is_file():
                continue
            state = json.loads(execution.read_text())
            if state.get("mode") == "train" and state.get("status") == "completed":
                runs.append(run)
    rows = []
    for run in runs:
        report = calibrate_run(run)
        state = json.loads((run / "execution.json").read_text())
        config = state["config"]
        rows.append({"run": run.name, "model": config["model_name"],
                     "lr": config["learning_rate"], "seed": state["seed"],
                     **{f"validation_{k}": v for k, v in report["validation"].items()},
                     **{f"crossfit_{k}": v for k, v in report["crossfit"].items()}})
        print(run.name, "F1:", round(report["validation"]["f1"], 6), flush=True)
    if args.all and rows:
        output = ROOT / "reports/thresholds"
        output.mkdir(exist_ok=True)
        pd.DataFrame(rows).sort_values("validation_f1", ascending=False).to_csv(output / "results.csv", index=False)
        print("Informe:", output / "results.csv")


if __name__ == "__main__":
    main()
