import copy

import numpy
import pandas
import pytest
import scipy.sparse

from formulaic import FactorValues
from formulaic.utils.cast import as_columns
from formulaic.utils.sparse import SparseColumns


def test_as_columns():
    assert as_columns(1) == 1
    assert as_columns([1, 2, 3, 4]) == [1, 2, 3, 4]

    # Check pandas types
    series = pandas.Series([1, 2, 3])
    assert as_columns(series) is series
    assert list(
        as_columns(pandas.DataFrame({"a": [1, 2, 3], "b": [1, 2, 3]})).keys()
    ) == ["a", "b"]

    # Check numpy types
    assert numpy.all(as_columns(numpy.array([1, 2, 3])) == numpy.array([1, 2, 3]))
    assert numpy.all(
        as_columns(numpy.array([1, 2, 3]).reshape((-1, 1)))[0] == numpy.array([1, 2, 3])
    )
    assert numpy.all(
        as_columns(
            FactorValues(numpy.array([1, 2, 3]).reshape((-1, 1)), column_names=("a"))
        )["a"]
        == numpy.array([1, 2, 3])
    )

    with pytest.raises(
        ValueError,
        match="Formulaic does not know how to convert numpy arrays with more than two dimensions into columns.",
    ):
        as_columns(numpy.array([1, 2, 3]).reshape((1, 1, 3)))

    # Check sparse types
    assert numpy.all(
        as_columns(scipy.sparse.csc_matrix([[1, 2, 3]]))[0] == numpy.array([1])
    )
    assert numpy.all(
        as_columns(
            FactorValues(
                scipy.sparse.csc_matrix([[1, 2, 3]]), column_names=("a", "b", "c")
            )
        )["a"]
        == numpy.array([1])
    )

    # Check metadata propagation
    values = FactorValues([1, 2, 3], encoded=True, spans_intercept=False, format="foo")
    assert as_columns(values).__formulaic_metadata__.encoded is True
    assert as_columns(values).__formulaic_metadata__.spans_intercept is False
    assert as_columns(values).__formulaic_metadata__.format == "foo"


def test_sparse_columns_mapping_behavior():
    mat = scipy.sparse.csc_matrix([[1, 2, 3], [4, 5, 6]])
    cols = as_columns(FactorValues(mat, column_names=("a", "b", "c")))

    assert isinstance(cols, dict)
    assert list(cols.keys()) == ["a", "b", "c"]
    assert list(reversed(cols)) == ["c", "b", "a"]
    assert len(cols) == 3
    assert "b" in cols
    assert cols.get("missing") is None
    assert numpy.allclose(cols.get("b").toarray(), [[2], [5]])
    assert numpy.allclose(cols["b"].toarray(), [[2], [5]])
    assert repr(cols) == "SparseColumns(shape=(2, 3))"
    assert cols == copy.copy(cols)
    assert cols != {"a": 1}

    copied = cols.copy()
    del copied["a"]
    assert list(copied.keys()) == ["b", "c"]
    assert list(cols.keys()) == ["a", "b", "c"]
    assert numpy.allclose(copied.to_csc_matrix().toarray(), [[2, 3], [5, 6]])

    reordered = copied.reorder(["c", "b"])
    assert numpy.allclose(reordered.to_csc_matrix().toarray(), [[3, 2], [6, 5]])

    scaled = cols.scaled(2)
    assert numpy.allclose(scaled.to_csc_matrix().toarray(), [[2, 4, 6], [8, 10, 12]])

    copied["d"] = scipy.sparse.csc_matrix([[7], [8]])
    assert copied.pop("b").toarray().tolist() == [[2], [5]]
    assert copied.pop("missing", "fallback") == "fallback"
    with pytest.raises(KeyError):
        copied.pop("missing")
    with pytest.raises(TypeError):
        copied.pop("c", 1, 2)
    assert numpy.allclose(copied.to_csc_matrix().toarray(), [[3, 7], [6, 8]])

    # Methods with overrides preserve overrides cleanly
    renamed_over = copied.rename_columns("f", "{name}[{field}]")
    assert list(renamed_over.keys()) == ["f[c]", "f[d]"]
    assert numpy.allclose(renamed_over.to_csc_matrix().toarray(), [[3, 7], [6, 8]])

    reordered_over = copied.reorder(["d", "c"])
    assert numpy.allclose(reordered_over.to_csc_matrix().toarray(), [[7, 3], [8, 6]])

    scaled_over = copied.scaled(2)
    assert numpy.allclose(scaled_over.to_csc_matrix().toarray(), [[6, 14], [12, 16]])

    merged_left = copied | {"e": scipy.sparse.csc_matrix([[9], [10]])}
    assert list(merged_left.keys()) == ["c", "d", "e"]
    merged_right = {"z": scipy.sparse.csc_matrix([[0], [0]])} | copied
    assert list(merged_right.keys()) == ["z", "c", "d"]

    copied |= {"e": scipy.sparse.csc_matrix([[9], [10]])}
    assert list(copied.keys()) == ["c", "d", "e"]
    assert copied.setdefault("e", None).toarray().tolist() == [[9], [10]]
    assert copied.setdefault(
        "f", scipy.sparse.csc_matrix([[11], [12]])
    ).toarray().tolist() == [[11], [12]]

    last_key, last_val = copied.popitem()
    assert last_key == "f"
    assert last_val.toarray().tolist() == [[11], [12]]

    deep = copy.deepcopy(copied)
    assert list(deep.keys()) == ["c", "d", "e"]
    deep.clear()
    assert len(deep) == 0
    assert deep.to_csc_matrix().shape == (2, 0)
    with pytest.raises(KeyError):
        deep.popitem()

    default_cols = SparseColumns(mat)
    assert list(default_cols.keys()) == [0, 1, 2]
