"""modules/tree_model.py: lightgbm'siz (elle yazılmış ağaçlar). LightGBM ile
karşılaştırma lgb_cases.TestTreeModelParity'de (torch'suz alt süreç)."""

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from modules import features as ft  # noqa: E402
from modules import tree_model as tm  # noqa: E402


def _tree(cls, missing, default_left, threshold=0.5, left=1.0, right=-1.0):
    return {"class": cls, "root": 0, "feature": [0], "threshold": [threshold], "default_left": [default_left],
            "missing": [tm.MISSING[missing]], "left": [~0], "right": [~1], "leaf_value": [left, right]}


def _model(*trees, n_features=1):
    return tm.TreeModel({"format": tm.FORMAT, "num_class": 2, "feature_names": [f"f{i}" for i in range(n_features)],
                         "trees": list(trees)})


class TestDecisionRule(unittest.TestCase):
    def raw(self, model, x):
        return model.raw_scores(np.array([[x]]))[0, 0]

    def test_nan_missing_type(self):
        self.assertEqual(self.raw(_model(_tree(0, "NaN", True)), math.nan), 1.0)
        self.assertEqual(self.raw(_model(_tree(0, "NaN", False)), math.nan), -1.0)
        self.assertEqual(self.raw(_model(_tree(0, "NaN", False)), 0.5), 1.0)  # x <= eşik: sol

    def test_none_missing_type_nan_is_zero(self):
        self.assertEqual(self.raw(_model(_tree(0, "None", False, threshold=0.5)), math.nan), 1.0)  # 0 <= 0.5
        self.assertEqual(self.raw(_model(_tree(0, "None", True, threshold=-0.5)), math.nan), -1.0)  # 0 > -0.5

    def test_zero_missing_type(self):
        m = _model(_tree(0, "Zero", False, threshold=-1.0))
        self.assertEqual(self.raw(m, 0.0), -1.0)  # sıfır -> default (sağ)
        self.assertEqual(self.raw(m, 1e-40), -1.0)  # |x| <= 1e-35 sıfır
        self.assertEqual(self.raw(m, math.nan), -1.0)  # NaN -> 0 -> default
        self.assertEqual(self.raw(m, -2.0), 1.0)

    def test_tiny_values_become_zero(self):
        m = _model(_tree(0, "NaN", False, threshold=1e-35))
        self.assertEqual(self.raw(m, 5e-36), 1.0)
        self.assertEqual(self.raw(m, -1e-40), 1.0)
        # LightGBM'in sıfır sınırı float32 1e-35f (= 1.0000000180025095e-35), double 1e-35 değil
        boundary = _model(_tree(0, "NaN", False, threshold=-1.0000000180025095e-35))
        self.assertEqual(self.raw(boundary, -1.0000000180025095e-35), -1.0)  # 0 sayılır -> 0 > eşik: sağ
        self.assertEqual(self.raw(boundary, -1.00000002e-35), 1.0)

    def test_softmax_and_single_leaf(self):
        single = {"class": 1, "root": ~0, "feature": [], "threshold": [], "default_left": [], "missing": [],
                  "left": [], "right": [], "leaf_value": [0.25]}
        m = _model(_tree(0, "NaN", True), single)
        p = m.predict_proba(np.array([[0.0], [1.0]]))
        np.testing.assert_allclose(p.sum(axis=1), 1.0)
        np.testing.assert_allclose(p[0], np.exp([1.0, 0.25]) / np.exp([1.0, 0.25]).sum())
        with self.assertRaises(ValueError):
            m.raw_scores(np.zeros((1, 2)))

    def test_no_lightgbm_import(self):
        self.assertNotIn("lightgbm", sys.modules)


class TestModelDir(unittest.TestCase):
    def _write(self, tmp: Path, **meta_changes):
        names = list(ft.variant_features("y5", "full"))
        tree = _tree(1, "NaN", True)
        tree["feature"] = [names.index("voiced_ms")]
        tree["threshold"] = [400.0]
        (tmp / "y5_full_all_w750.json").write_text(json.dumps(
            {"format": tm.FORMAT, "num_class": 3, "feature_names": names, "trees": [tree]}), encoding="utf-8")
        meta = {"feature_version": ft.FEATURE_VERSION, "feature_signature": ft.feature_signature(),
                "feature_sets": {k: list(v) for k, v in ft.FEATURE_SETS.items()},
                "models": {"y5_full_all_w750": {"set": "y5", "variant": "full", "subset": "all", "window_ms": 750.0,
                                                "json": "y5_full_all_w750.json", "features": names, "threshold": 0.4}}}
        meta.update(meta_changes)
        (tmp / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    def test_load_and_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self._write(tmp)
            _, models = tm.load_model_dir(tmp, "y5")
            model, thr, names = models[750.0]
            self.assertEqual((thr, len(names)), (0.4, len(ft.FEATURE_SETS["y5"])))
            with self.assertRaises(tm.ModelMismatchError):
                tm.load_model_dir(tmp, "y3")  # bu küme yok
            self._write(tmp, feature_signature="0" * 16)
            with self.assertRaisesRegex(tm.ModelMismatchError, "features.py değişmiş"):
                tm.load_model_dir(tmp, "y5")
        with self.assertRaisesRegex(FileNotFoundError, "model bulunamadı"):
            tm.load_model_dir(Path(tmp) / "yok", "y5")


if __name__ == "__main__":
    unittest.main()
