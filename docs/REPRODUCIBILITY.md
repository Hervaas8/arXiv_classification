# Reproducibility and evaluation

Run commands from the repository root. Full experiments require original CSV files, the training dependencies, access to the named Hugging Face checkpoints and suitable CUDA GPU resources. Repository checks run on CPU without those assets.

## Fixed protocol

1. Normalize whitespace and group records with matching normalized titles or abstracts.
2. Load `configs/particion/shared.json`, preserving row IDs and label order.
3. Remove exact duplicates from training; retain original validation/holdout rows for main comparisons.
4. Choose checkpoints with validation macro-F1 at threshold 0.5.
5. Calibrate thresholds on validation only using the archived policy.
6. Apply frozen thresholds to holdout and test predictions.

The three-fold cross-fit described in the report calibrates thresholds on validation subsets; it does not retrain the Transformer. Holdout was consulted at several stages and is not claimed to be a completely untouched research test set.

## Catalog and final recipe

```bash
python experiments.py list
python experiments.py show scibert_reference
python experiments.py show qwen8b_best
```

`configs/experiments.json` contains family defaults, explicit overrides and aliases. The runner resolves an experiment to a JSON configuration in `outputs/configs/`. The `pipeline:*` notebook tags are used by `src/train_encoders.py`; preserve them when editing.

The selected train-only ensemble combines seeds 42 and 123 for each of Qwen3 4B and 8B, with equal weights. Members are identified in `configs/final_recipes.json`. The 4B classifier-head LR is `3e-4`, the 8B head LR is `1e-3`, and LoRA LR is `1e-4`.

Training scopes are explicit: `train` for normal selection, `train_validation` for refitting with validation, and `all` for refitting with all labeled splits, including holdout. Refits require an epoch count fixed in advance. Keep the four-epoch learning-rate horizon using `--scheduler-epochs 4`. Example final 4B seed-42 member:

```bash
python experiments.py run qwen4b_final_seed42 --train-scope all --epochs 2 --scheduler-epochs 4
```

Use the per-member epoch counts in `configs/final_recipes.json` for the other members. The final refit inherits `configs/qwen_all_labeled_thresholds.json`; fitting thresholds again on its training records would not be an independent calibration.

## Inference and ensembles

```bash
python -m src.predict --help
python -m src.postprocess --help
python -m src.representations --help
```

Example inference for an existing local checkpoint (replace the checkpoint path):

```bash
python -m src.predict --experiment qwen8b_best --checkpoint outputs/artifacts/path-to-checkpoint --partition holdout --output outputs/predictions/qwen8b_holdout.npz
```

NPZ score files carry row IDs and label order. Blending checks alignment before averaging probabilities:

```bash
python -m src.postprocess blend --inputs outputs/predictions/member1.npz outputs/predictions/member2.npz --weights 0.5 0.5 --output outputs/predictions/ensemble.npz
python -m src.postprocess evaluate --predictions outputs/predictions/ensemble.npz --thresholds configs/qwen_all_labeled_thresholds.json --partition holdout --output outputs/holdout_metrics.json
```

The holdout example applies to predictions from models trained without holdout. After `--train-scope all`, holdout is part of training and cannot serve as held-out evaluation for that refit.

For scores produced on the official test:

```bash
python -m src.postprocess export --predictions outputs/predictions/ensemble_test.npz --thresholds configs/qwen_all_labeled_thresholds.json --test data/raw/dataset_test.csv --output outputs/submission.zip
```

This writes `dataset_test_preds.csv` inside a ZIP; it does not upload anything. The classical-model importer accepts externally produced probability tables, but classical training code is outside this source ZIP.

## Reproducibility limits

- Catalog resolution, structural checks, CPU prediction/export tests, the final PDF and earlier editable report/figures can be inspected without training. The supplied LaTeX is not the final PDF's exact source.
- Recreating model scores requires original datasets, dependencies and GPU training or original checkpoints.
- Test scores are author-reported submission results; official labels and trained weights are not supplied.
- Two training seeds and small F1 differences do not establish statistical significance. Dataset repetition, model selection and distribution differences remain relevant limitations.
