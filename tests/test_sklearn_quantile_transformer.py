# SPDX-License-Identifier: Apache-2.0

"""
Tests scikit-learn's polynomial features converter.
"""

import time
import unittest
import numpy as np
from sklearn.preprocessing import QuantileTransformer
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from test_utils import dump_data_and_model, TARGET_OPSET


class TestSklearnQuantileTransformer(unittest.TestCase):
    def test_quantile_transformer_simple(self):
        X = np.empty((100, 2), dtype=np.float32)
        X[:, 0] = np.arange(X.shape[0])
        X[:, 1] = np.arange(X.shape[0]) * 2
        model = QuantileTransformer(n_quantiles=6).fit(X)
        model_onnx = convert_sklearn(
            model,
            "test",
            [("input", FloatTensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        dump_data_and_model(
            X.astype(np.float32),
            model,
            model_onnx,
            basename="SklearnQuantileTransformerSimple",
        )

    def test_quantile_transformer_int(self):
        X = np.random.randint(0, 5, (100, 20))
        model = QuantileTransformer(n_quantiles=6).fit(X)
        model_onnx = convert_sklearn(
            model,
            "test",
            [("input", FloatTensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        dump_data_and_model(
            X.astype(np.float32),
            model,
            model_onnx,
            basename="SklearnQuantileTransformerInt",
        )

    def test_quantile_transformer_nan(self):
        X = np.random.randint(0, 5, (100, 20))
        X = X.astype(np.float32)
        X[0][0] = np.nan
        X[1][1] = np.nan
        model = QuantileTransformer(n_quantiles=6).fit(X)
        model_onnx = convert_sklearn(
            model,
            "test",
            [("input", FloatTensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        dump_data_and_model(
            X.astype(np.float32),
            model,
            model_onnx,
            basename="SklearnQuantileTransformerNan",
        )

    def test_quantile_transformer_conversion_time_bounded(self):
        # Regression test for an exponential-in-depth blowup in
        # OnnxOperator._verify_add_to_: unpatched, n_quantiles=256 here took
        # ~24s to convert (and n_quantiles=1000 took ~73s) because every
        # add_to() call re-walked the node's entire upstream ancestry with
        # no memoization. A fixed/memoized implementation converts this in
        # well under a second; 10s leaves ample headroom for slow CI while
        # still catching a reintroduction of the unbounded blowup.
        X = np.random.RandomState(0).rand(1000, 1).astype(np.float32)
        model = QuantileTransformer(output_distribution="uniform", n_quantiles=256).fit(
            X
        )

        start = time.time()
        convert_sklearn(
            model,
            "test",
            [("input", FloatTensorType([None, X.shape[1]]))],
            target_opset=TARGET_OPSET,
        )
        elapsed = time.time() - start
        self.assertLess(
            elapsed,
            10,
            "QuantileTransformer conversion took %.1fs, expected a few "
            "seconds at most; this likely means the add_to() ancestry "
            "verification is re-walking the graph without memoization "
            "again." % elapsed,
        )


if __name__ == "__main__":
    unittest.main()
