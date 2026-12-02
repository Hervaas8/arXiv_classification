"""CPU checks for aligned ensemble scores and the Codabench output contract."""

import ast
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import zipfile

import numpy as np
import pandas as pd

from src.data_split import LABELS
from src.postprocess import blend, export, read_scores


class PredictionPipelineTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def scores(self, name, probabilities, ids=None):
        path = self.root / name
        np.savez_compressed(path, probabilities=probabilities,
                            row_ids=np.array(ids if ids is not None else [0, 1]),
                            label_order=np.array(LABELS))
        return path

    def test_blending_preserves_row_ids_and_probabilities(self):
        first = self.scores('a.npz', np.full((2, 28), 0.2))
        second = self.scores('b.npz', np.full((2, 28), 0.8))
        output = self.root / 'ensemble.npz'
        blend(SimpleNamespace(inputs=[first, second], weights=[0.25, 0.75], dtype='float64', output=output))
        actual = read_scores(output)
        np.testing.assert_allclose(actual['probabilities'], 0.65)
        np.testing.assert_array_equal(actual['row_ids'], [0, 1])
        self.assertEqual(actual['label_order'].tolist(), LABELS)

    def test_blending_rejects_misaligned_rows(self):
        first = self.scores('a.npz', np.zeros((2, 28)))
        second = self.scores('b.npz', np.ones((2, 28)), ids=[1, 0])
        with self.assertRaises(AssertionError):
            blend(SimpleNamespace(inputs=[first, second], weights=[0.5, 0.5], dtype='float64', output=self.root / 'bad.npz'))

    def test_export_applies_frozen_thresholds_without_forcing_a_label(self):
        scores = np.zeros((2, 28))
        scores[0, :2] = [0.8, 0.6]
        prediction_path = self.scores('test.npz', scores)
        thresholds = [0.5] * 28
        thresholds[1] = 0.7
        threshold_path = self.root / 'thresholds.json'
        threshold_path.write_text(json.dumps({'label_order': LABELS, 'thresholds': thresholds}), encoding='utf-8')
        test_path = self.root / 'test.csv'
        pd.DataFrame({'titles': ['First paper', 'Second paper'], 'summaries': ['A', 'B']}).to_csv(test_path, index=False)
        output = self.root / 'submission.zip'
        export(SimpleNamespace(predictions=prediction_path, thresholds=threshold_path, test=test_path, output=output))
        with zipfile.ZipFile(output) as archive:
            self.assertEqual(archive.namelist(), ['dataset_test_preds.csv'])
            with archive.open('dataset_test_preds.csv') as handle:
                result = pd.read_csv(handle, keep_default_na=False)
        self.assertEqual(result.columns.tolist(), ['titles', 'summaries', 'terms'])
        self.assertEqual([ast.literal_eval(value) for value in result['terms']], [[LABELS[0]], []])
        self.assertEqual(result['titles'].tolist(), ['First paper', 'Second paper'])
        metadata = json.loads(output.with_suffix('.json').read_text())
        self.assertFalse(metadata['uploaded'])
        self.assertFalse(metadata['forced_label_fallback'])


if __name__ == '__main__':
    unittest.main()
