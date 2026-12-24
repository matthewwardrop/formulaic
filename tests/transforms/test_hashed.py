import time

import numpy
import pandas as pd
import pytest
import scipy.sparse as spsparse

from formulaic import model_matrix
from formulaic.materializers import FactorValues
from formulaic.transforms.hashed import hashed
from formulaic.utils.sparse import SparseColumns


def _compare_factor_values(a, b, comp=lambda x, y: numpy.allclose(x, y)):
    assert type(a) is type(b)
    if isinstance(a, spsparse.csc_matrix):
        assert comp(
            a.toarray(),
            b,
        )
    else:
        assert comp(a, b)


def test_basic_usage():
    _compare_factor_values(
        hashed(["a", "b", "c"], levels=10),
        FactorValues(
            numpy.array([7, 3, 3]),
            kind="categorical",
            spans_intercept=False,
            column_names=None,
            drop_field=None,
            format="{name}[{field}]",
            encoded=False,
        ),
    )


def test_non_object_input_data():
    _compare_factor_values(
        hashed([1, 2, 35], levels=10),
        FactorValues(
            numpy.array([1, 2, 6]),
            kind="categorical",
            spans_intercept=False,
            column_names=None,
            drop_field=None,
            format="{name}[{field}]",
            encoded=False,
        ),
    )


@pytest.mark.parametrize("levels", [10, 100, 1000])
@pytest.mark.parametrize("dtype", [numpy.int64, numpy.float64, numpy.str_])
def test_usage_in_model_matrix(levels, dtype):
    df = pd.DataFrame({"feature": numpy.array([1, 22, 333]).astype(dtype)})

    m = model_matrix(f"1 + hashed(feature, levels={levels})", df)

    assert m.shape == (3, levels + 1)
    assert m.columns.str.startswith("hashed").sum() == levels


@pytest.mark.parametrize(
    "formula",
    [
        "1 + hashed(x, 32)",
        "0 + hashed(x, 32)",
        "2:hashed(x, 32)",
        "y * hashed(x, 32)",
        "hashed(x, 32) * y",
        "hashed(x, 16):C(z)",
        "C(z):hashed(x, 16)",
        "1 + hashed(x, 16, spans_intercept=True)",
    ],
)
def test_sparse_hashed_matches_dense(formula):
    df = pd.DataFrame(
        {
            "x": ["a", "b", "c", "a", "d"],
            "y": [1.0, 2.0, -3.5, 4.0, 0.5],
            "z": ["p", "q", "p", "r", "q"],
        }
    )
    mm_sparse = model_matrix(formula, df, output="sparse")
    mm_dense = model_matrix(formula, df, output="numpy")

    assert isinstance(mm_sparse, spsparse.csc_matrix)
    assert mm_sparse.model_spec.column_names == mm_dense.model_spec.column_names
    assert numpy.allclose(mm_sparse.toarray(), mm_dense)

    df_new = pd.DataFrame({"x": ["b", "e"], "y": [10.0, -1.0], "z": ["q", "p"]})
    mm_sparse_new = model_matrix(mm_sparse.model_spec, df_new, output="sparse")
    mm_dense_new = model_matrix(mm_dense.model_spec, df_new, output="numpy")
    assert numpy.allclose(mm_sparse_new.toarray(), mm_dense_new)


@pytest.mark.parametrize(
    "formula,max_slices",
    [
        ("1 + hashed(x, 1024)", 0),
        ("0 + hashed(x, 1024)", 0),
        ("2:hashed(x, 1024)", 0),
        ("y:hashed(x, 1024)", 0),
        ("hashed(x, 1024):C(z)", 3),
        ("C(z):hashed(x, 1024)", 3),
    ],
)
def test_sparse_hashed_avoids_per_column_slicing(monkeypatch, formula, max_slices):
    df = pd.DataFrame(
        {
            "x": ["a", "b", "c", "a", "d"],
            "y": [1.0, 2.0, -3.5, 4.0, 0.5],
            "z": ["p", "q", "p", "r", "q"],
        }
    )
    original_slice = SparseColumns._slice_column
    calls = 0

    def counting_slice(self, idx):
        nonlocal calls
        calls += 1
        return original_slice(self, idx)

    monkeypatch.setattr(SparseColumns, "_slice_column", counting_slice)

    mm = model_matrix(formula, df, output="sparse")
    assert calls <= max_slices

    calls = 0
    model_matrix(mm.model_spec, df.iloc[:2], output="sparse")
    assert calls <= max_slices


def test_sparse_hashed_large_levels_performance():
    rng = numpy.random.default_rng(0)
    df = pd.DataFrame(
        {
            "x": [f"u{i}" for i in rng.integers(0, 50_000, 5_000)],
            "z": rng.choice(["p", "q", "r"], 5_000),
        }
    )

    t0 = time.perf_counter()
    mm = model_matrix("hashed(x, 131072)", df, output="sparse")
    elapsed = time.perf_counter() - t0

    assert mm.shape == (5_000, 131_073)
    assert elapsed < 5.0

    t0 = time.perf_counter()
    mm_inter = model_matrix("C(z):hashed(x, 32768)", df, output="sparse")
    elapsed_inter = time.perf_counter() - t0

    assert mm_inter.shape == (5_000, 98_305)
    assert elapsed_inter < 5.0
