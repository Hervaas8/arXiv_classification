# External dataset

Raw data is supplied separately and excluded from Git. Place files in `data/raw/`:

| File | Columns | Purpose |
| --- | --- | --- |
| `dataset_train.csv` | `titles`, `summaries`, `terms` | Training and internal evaluation |
| `dataset_test.csv` | `titles`, `summaries`, optional supplied `keywords` | Official-test inference/export |

`terms` contains the list of labels for a record. The fixed 28-label order is defined in `src/data_split.py` and stored in `configs/particion/shared.json`.

| Split | Original rows | Exact-unique records | Groups |
| --- | ---: | ---: | ---: |
| Train | 30,507 | 22,790 | 22,778 |
| Validation | 6,513 | 4,893 | 4,888 |
| Holdout | 6,535 | 4,901 | 4,898 |

The labeled CSV has **43,555** rows in total, or **32,584** exact-unique records. The official test contains **4,885** articles without accessible labels.

Groups join records with a matching normalized title **or** abstract, including transitive matches. Each group belongs to one split. Exact deduplication uses title, abstract and canonical label set. It is applied to training only in the main protocol; validation and holdout retain their original rows.

Do not resave, sort or modify the original training CSV with the stored split. `configs/particion/dataset.sha256` records its byte-level SHA-256; `shared.json` also records a content fingerprint. `src/common.py` checks the byte hash before loading training data.

The repository includes split assignments, aggregate result tables and configuration metadata, without raw texts, test labels, model weights or access credentials. No download URL or redistribution license is inferred from the source ZIP.
