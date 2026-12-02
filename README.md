# arXiv Article Classification

Multi-label classification of scientific papers from their **titles and abstracts**, covering 28 arXiv categories. The project compares scientific and general-purpose encoders, adapts **Qwen3 with LoRA**, calibrates thresholds and combines models across sizes and seeds.

Developed for **Computational Linguistics, MIARFID, Universitat Politècnica de València**, November 2026.

**Authors:** Alejandro Hervás Castillo (Transformer models, experimentation and evaluation) and Álvaro Prado Expósito (classical text classification). The included code is the Transformer contribution; classical-model scores remain as reference results in the report.

## Highlights

- RoBERTa, DeBERTa-v3, ModernBERT, SPECTER2 and SciBERT comparisons.
- Qwen3 4B/8B adaptation with LoRA and a supervised 28-label head; additional 14B experiments.
- Duplicate-aware grouped splits, training deduplication and a fixed label order.
- Validation-only threshold calibration, frozen thresholds for holdout and probability-level ensembles.
- Experiment catalog, inference and Codabench export utilities.
- Editable Spanish report, vector figures and aggregated experimental data.

## Results

Macro-F1 scores, with evaluation sets and training scopes kept separate:

| System | Validation | Holdout | Official test |
| --- | ---: | ---: | ---: |
| SciBERT, controlled encoder comparison (mean of two seeds) | 0.3679 | — | — |
| Qwen3 4B + 8B ensemble, train only | 0.4212 | 0.4134 | 0.238 |
| Qwen3 4B + 8B ensemble, refit on all labeled data | — | — | **0.244** |
| SciBERT ensemble + kNN | — | — | 0.172 |
| TF-IDF + logistic regression + thresholds (classical reference) | — | — | 0.191 |

The final refit uses **32,584 exact-unique labeled records** and inherits selected thresholds. It has no separate internal evaluation comparable to the train-only ensemble. Official test scores were reported by the project authors from their submissions; test labels are not included. Source tables: [`docs/report/data/`](docs/report/data/).

The report discusses vocabulary differences between development and test data without claiming that they establish the cause of the performance gap. Holdout was consulted in several research stages, and repeated records remain in the original validation and holdout sets.

## Repository layout

```text
experiments.py                 List, resolve and launch experiments
configs/                       Model recipes, thresholds and fixed split metadata
src/                           Training, calibration, representations and prediction
notebooks/01_encoders.ipynb     Tagged encoder pipeline used by the runner
data/                          Dataset instructions; raw CSV files stay local
docs/REPRODUCIBILITY.md         Evaluation protocol and run instructions
docs/report/                   LaTeX report, figures, tables and aggregates
scripts/check_repository.py    Offline structure and metadata checks
tests/                         CPU checks for prediction alignment and export
.github/workflows/checks.yml   Continuous integration
```

## Quick start

### Inspect the catalog without data or model downloads

Python **3.11** is the original training target; catalog inspection uses only the standard library.

```bash
git clone https://github.com/Hervaas8/arXiv_classification.git
cd arXiv_classification
python experiments.py list
python experiments.py show scibert_reference
python experiments.py show qwen8b_best
python scripts/check_repository.py
```

A private repository requires an authenticated GitHub account with access.

### Set up training

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell, instead:
# .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install a **CUDA-compatible PyTorch build** for your hardware before training. The original source targets Transformers 4.57.1 and PEFT 0.17.1. GPU training and model downloads are not part of repository checks. SPECTER2 adapter extraction uses the separate [adapter environment](requirements-adapters.txt), rather than replacing Transformers in the main environment.

Place the externally supplied CSV files at:

```text
data/raw/dataset_train.csv
data/raw/dataset_test.csv        # Only needed for official-test inference/export
```

Keep the original training file content and row order: the stored split and hash depend on them. See [`data/README.md`](data/README.md). Raw data and model weights are not distributed here.

### Check a configuration, then train

```bash
# Dry runs need the dataset and Python dependencies, but do not train
# or download model weights.
python experiments.py run scibert_reference --dry-run
python experiments.py run qwen8b_best --dry-run

# GPU training:
python experiments.py run scibert_reference
python experiments.py run qwen8b_best
```

The launcher defaults `ARXIV_LOCAL_ROOT` to `outputs/artifacts/`. Set it to a sufficiently large local disk for larger models. Checkpoints, caches, predictions and generated run outputs are ignored by Git.

See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for refits, inference, probability blending, frozen-threshold evaluation and submission exports.

## Research report

[Read the final joint report (Spanish PDF)](docs/LC_Memoria.pdf), covering both classical models and Transformers.

[`docs/report/`](docs/report/) contains the earlier editable LaTeX source supplied in `memoria_arxiv_latex.zip`, its figures and aggregates. That earlier source has draft cover fields and a reserved classical-methods section; it does **not** exactly reproduce the final PDF. The report's [README](docs/report/README.md) explains this distinction, editing and figure generation.

## Checks

```bash
python scripts/check_repository.py
python -m pip install -r requirements-checks.txt
python -m unittest discover -s tests -v
python docs/report/scripts/validate_project.py --check-pdf
```

Checks cover Python syntax, notebook tags, aliases, split/group consistency, label order, report assets, prediction alignment and export. They do **not** retrain models or claim to reproduce F1 scores without external data and checkpoints.

## Attribution and reuse

Archive fingerprints and the maintenance changes are listed in [`docs/SOURCES.md`](docs/SOURCES.md).

Research references are included in the report. Dataset and pretrained-model rights remain with their owners. No new license is assigned by this preparation; consult the authors before redistributing project material under a different license.
