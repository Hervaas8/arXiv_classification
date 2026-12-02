"""Crear y cargar la partición común sin depender de Transformers ni del notebook.

Generación: python src/data_split.py
Carga: from src.data_split import load_shared_partitions
"""

import argparse
import ast
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer


LABELS = [
    "cs.AI", "cs.CL", "cs.CR", "cs.CV", "cs.CY", "cs.DC", "cs.GR",
    "cs.HC", "cs.IR", "cs.IT", "cs.LG", "cs.MA", "cs.MM", "cs.NE",
    "cs.RO", "cs.SI", "cs.SY", "eess.IV", "eess.SP", "eess.SY",
    "math.IT", "math.OC", "math.ST", "physics.chem-ph", "stat.AP",
    "stat.ME", "stat.ML", "stat.TH",
]


def dataset_fingerprint(frame):
    """Huella del contenido y orden; compatible con el notebook de Transformers."""
    digest = hashlib.sha256()
    for title, summary, terms in frame[["titles", "summaries", "label_list"]].itertuples(index=False, name=None):
        payload = json.dumps([title, summary, sorted(set(terms))], ensure_ascii=False)
        digest.update((payload + "\n").encode("utf-8"))
    return digest.hexdigest()


def duplicate_groups(frame):
    """Agrupar coincidencias de título O abstract, incluidas relaciones transitivas."""
    parent = np.arange(len(frame))

    def find(item):
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left, right):
        left, right = find(left), find(right)
        if left != right:
            parent[max(left, right)] = min(left, right)

    for column in ("titles", "summaries"):
        first = {}
        for position, value in enumerate(frame[column]):
            key = re.sub(r"\s+", " ", value).strip().casefold()
            if key:
                if key in first:
                    union(position, first[key])
                else:
                    first[key] = position
    return np.array([find(position) for position in range(len(frame))])


def read_training_data(csv_path):
    frame = pd.read_csv(csv_path)
    if not {"titles", "summaries", "terms"}.issubset(frame.columns):
        raise ValueError("El CSV debe contener titles, summaries y terms.")
    if "row_id" in frame.columns or len(frame) == 0:
        raise ValueError("Utiliza el CSV original, sin row_id añadido y con filas.")
    frame.insert(0, "row_id", np.arange(len(frame)))
    for column in ("titles", "summaries"):
        frame[column] = frame[column].fillna("").astype(str)

    def parse(value):
        if not isinstance(value, str):
            raise ValueError("terms debe contener listas serializadas.")
        terms = ast.literal_eval(value)
        if not isinstance(terms, (list, tuple)) or not terms or any(not isinstance(term, str) for term in terms):
            raise ValueError("Cada artículo debe tener una lista no vacía de etiquetas.")
        if set(terms) - set(LABELS):
            raise ValueError("Hay etiquetas fuera de las 28 oficiales.")
        return sorted(set(terms))

    frame["label_list"] = frame["terms"].map(parse)
    if (frame["titles"].str.strip().eq("") & frame["summaries"].str.strip().eq("")).any():
        raise ValueError("Hay artículos sin título ni abstract.")
    frame["label_key"] = frame["label_list"].map(tuple)
    frame["group_id"] = duplicate_groups(frame)
    return frame


def validate_manifest(manifest, frame):
    if manifest.get("dataset_fingerprint") != dataset_fingerprint(frame):
        raise ValueError("El contenido o el orden del CSV no coincide con la partición común.")
    if manifest.get("label_order") != LABELS:
        raise ValueError("El orden de las 28 etiquetas no coincide.")
    partitions = manifest.get("partitions", {})
    if set(partitions) != {"train", "validation", "holdout"}:
        raise ValueError("Se esperan exactamente train, validation y holdout.")
    all_ids, owners = [], {}
    for name, ids in partitions.items():
        if not isinstance(ids, list) or not ids:
            raise ValueError(f"Partición vacía o inválida: {name}")
        if any(type(item) is not int or not 0 <= item < len(frame) for item in ids):
            raise ValueError(f"Índices inválidos en {name}")
        all_ids.extend(ids)
        for group in frame.iloc[ids]["group_id"].unique():
            if group in owners and owners[group] != name:
                raise ValueError(f"Fuga de duplicados entre {owners[group]} y {name}.")
            owners[group] = name
    if len(all_ids) != len(set(all_ids)) or set(all_ids) != set(range(len(frame))):
        raise ValueError("Las particiones deben cubrir todas las filas sin repetirlas.")
    expected_training_ids = (frame.iloc[partitions["train"]]
                             .drop_duplicates(["titles", "summaries", "label_key"])["row_id"].tolist())
    if manifest.get("training_row_ids") != expected_training_ids:
        raise ValueError("Las filas efectivas de entrenamiento no coinciden con la deduplicación acordada.")
    return {name: np.asarray(ids, dtype=int) for name, ids in partitions.items()}


def create_manifest(frame, seed=42):
    # Solo la generación necesita esta librería; la carga usa pandas/numpy/sklearn.
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

    binarizer = MultiLabelBinarizer(classes=LABELS)
    targets = binarizer.fit_transform(frame["label_list"])
    grouped = frame.groupby("group_id", sort=True).indices
    group_ids = np.asarray(list(grouped))
    group_targets = np.stack([targets[rows].max(axis=0) for rows in grouped.values()])
    first = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=1 - 0.70, random_state=seed)
    train_groups, rest_groups = next(first.split(np.zeros((len(group_ids), 1)), group_targets))
    second = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed + 1)
    validation_local, holdout_local = next(second.split(np.zeros((len(rest_groups), 1)), group_targets[rest_groups]))
    positions = {"train": train_groups, "validation": rest_groups[validation_local], "holdout": rest_groups[holdout_local]}
    partitions = {name: np.flatnonzero(frame["group_id"].isin(group_ids[selected])).tolist()
                  for name, selected in positions.items()}
    training_ids = (frame.iloc[partitions["train"]]
                    .drop_duplicates(["titles", "summaries", "label_key"])["row_id"].tolist())
    manifest = {
        "version": 1,
        "kind": "shared",
        "seed": seed,
        "dataset_fingerprint": dataset_fingerprint(frame),
        "label_order": LABELS,
        "algorithm": "iterative-stratification 0.1.9; two-stage group split; seeds seed and seed+1",
        "requested_group_fractions": {"train": 0.70, "validation": 0.15, "holdout": 0.15},
        "grouping": "connected components of equal whitespace-normalized casefolded title OR abstract; empty strings excluded",
        "training_deduplication": "exact original title, original abstract and canonical label set; training only",
        "evaluation_policy": "all original validation/holdout rows; never tune on holdout",
        "partitions": partitions,
        "training_row_ids": training_ids,
    }
    validate_manifest(manifest, frame)
    coverage = pd.DataFrame({name: targets[ids].sum(axis=0) for name, ids in partitions.items()}, index=LABELS)
    coverage["train_effective"] = targets[training_ids].sum(axis=0)
    if (coverage == 0).any().any():
        raise ValueError("Hay categorías ausentes; revisar el reparto antes de adoptar la partición.")
    return manifest, coverage


def load_shared_partitions(csv_path="data/raw/dataset_train.csv", manifest_path="configs/particion/shared.json"):
    """Devuelve ({train, validation, holdout}, label_order).

    train contiene las filas efectivas sin copias exactas; validation y holdout
    conservan todas sus filas. Se valida el CSV y la ausencia de fuga por duplicados.
    Cada dataframe añade row_id, group_id, label_list y label_key a las columnas originales.
    """
    frame = read_training_data(csv_path)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    partitions = validate_manifest(manifest, frame)
    partitions["train"] = np.asarray(manifest["training_row_ids"], dtype=int)
    return {name: frame.iloc[ids].copy() for name, ids in partitions.items()}, list(LABELS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("data/raw/dataset_train.csv"))
    parser.add_argument("--output", type=Path, default=Path("configs/particion/shared.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    frame = read_training_data(args.csv)
    manifest, coverage = create_manifest(frame, args.seed)
    if args.output.exists() and json.loads(args.output.read_text(encoding="utf-8")) != manifest:
        raise FileExistsError(f"Ya existe otra partición en {args.output}. Usar otra ruta; no sustituir el acuerdo del equipo.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    coverage.index.name = "label"
    coverage.to_csv(args.output.with_name("label_coverage.csv"))
    assignments = frame[["row_id", "group_id"]].copy()
    assignments["split"] = ""
    for name, ids in manifest["partitions"].items():
        assignments.loc[ids, "split"] = name
    assignments["use_for_training"] = assignments["row_id"].isin(manifest["training_row_ids"])
    assignments.to_csv(args.output.with_name("assignments.csv"), index=False)
    for name, ids in manifest["partitions"].items():
        print(f"{name}: {len(ids)} filas ({len(ids) / len(frame):.2%}); {frame.iloc[ids]['group_id'].nunique()} grupos")
    print(f"train efectivo sin copias exactas: {len(manifest['training_row_ids'])}")
    print("Todas las categorías están presentes en train, validation y holdout.")
    print("Huella del CSV:", manifest["dataset_fingerprint"])
    print("Manifiesto:", args.output)


if __name__ == "__main__":
    main()
