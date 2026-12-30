"""Offline unit tests. All input rows are artificial."""

import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import heart_knn as knn


def sample(age, label=0, cp=1, thal=3):
    features = (age, 0, cp, 120, 200, 0, 0, 130, 0, 0, 1, 0, thal)
    return features, label


class DataTests(unittest.TestCase):
    def test_binary_mapping_and_missing_values(self):
        lines = [f"50,0,2,120,200,0,0,130,0,0,1,?,?,{i}" for i in range(5)]
        parsed = knn.parse_csv("\n".join(lines))
        self.assertEqual([y for _, y in parsed], [0, 1, 1, 1, 1])
        self.assertEqual(parsed[0][0][-2:], (None, None))
        self.assertEqual(len(parsed[0][0]), 13)

    def test_bad_input_is_rejected(self):
        row = "50,0,2,120,200,0,0,130,0,0,1,0,3,1"
        for text in ("", "1,2,3", row[:-1] + "5", row.replace("50", "nan"),
                     row.replace(",2,", ",9,"), row[:-1] + "?"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                knn.parse_csv(text)

    def test_checksum_rejects_unexpected_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "example.data"
            file.write_text("modified input", encoding="ascii")
            with self.assertRaisesRegex(ValueError, "unmodified"):
                knn.load_data(file)


class ModelTests(unittest.TestCase):
    def test_training_statistics_and_constant_features(self):
        encode = knn.fit_encoder([sample(40), sample(60)])
        self.assertEqual(encode(sample(80)[0])[0], 3)
        self.assertEqual(encode(sample(None)[0])[0], 0)
        self.assertTrue(all(map(math.isfinite, encode(sample(50)[0]))))

    def test_mode_and_one_hot_categories(self):
        encode = knn.fit_encoder([sample(40, thal=x) for x in (6, 6, 3)])
        self.assertEqual(encode(sample(40, thal=None)[0])[-3:], (0, 1, 0))
        base = encode(sample(40, cp=1)[0])
        for cp in (2, 3, 4):
            other = encode(sample(40, cp=cp)[0])
            self.assertAlmostEqual(math.dist(base, other), math.sqrt(2))

    def test_neighbour_count_changes_the_vote(self):
        fit = [sample(40, 1), sample(42), sample(44)]
        result = knn.classify(fit, [sample(40)[0]], (1, 3))
        self.assertEqual(result, {1: [1], 3: [0]})

    def test_invalid_k(self):
        for k in (-1, 0, 2, 5):
            with self.subTest(k=k), self.assertRaises(ValueError):
                knn.classify([sample(i) for i in range(3)], [], [k])

    def test_stratification_is_disjoint_and_reproducible(self):
        rows = [sample(i, i % 2) for i in range(53)]
        folds = knn.stratified_folds(rows, 5, 42)
        self.assertEqual(folds, knn.stratified_folds(rows, 5, 42))
        self.assertCountEqual([row for fold in folds for row in fold], rows)
        for label in (0, 1):
            counts = [sum(y == label for _, y in fold) for fold in folds]
            self.assertLessEqual(max(counts) - min(counts), 1)

    def test_holdout_is_absent_from_every_fit(self):
        rows = [sample(i, i % 2) for i in range(100)]
        held_out = set(knn.stratified_folds(rows, 5, 42)[0])
        with patch.object(knn, "fit_encoder", wraps=knn.fit_encoder) as encoder:
            result = knn.evaluate(rows, seed=42)
        self.assertEqual(encoder.call_count, 6)
        for call in encoder.call_args_list:
            self.assertTrue(held_out.isdisjoint(call.args[0]))
        self.assertEqual(result["test_rows"], 20)


class MetricTests(unittest.TestCase):
    def test_confusion_matrix_and_rates(self):
        result = knn.metrics([0, 0, 0, 1, 1], [0, 0, 1, 1, 0])
        self.assertEqual([result[k] for k in ("tn", "fp", "fn", "tp")], [2, 1, 1, 1])
        self.assertAlmostEqual(result["balanced_accuracy"], (2 / 3 + 1 / 2) / 2)
        self.assertAlmostEqual(result["f1"], 0.5)

    def test_all_negative_predictions(self):
        result = knn.metrics([0, 1], [0, 0])
        self.assertEqual(result["precision"], 0)
        self.assertEqual(result["balanced_accuracy"], 0.5)

    def test_bad_metric_inputs(self):
        for actual, predictions in [([], []), ([1], [1]), ([0, 1], [1]), ([0, 1], [0, 2])]:
            with self.subTest(actual=actual), self.assertRaises(ValueError):
                knn.metrics(actual, predictions)


if __name__ == "__main__":
    unittest.main()
