import re

import numpy
import pandas
import pytest
import scipy.sparse

from formulaic.materializers.types import FactorValues
from formulaic.utils.null_handling import drop_rows, find_nulls


def test_find_nulls():
    assert find_nulls(None) == set()
    assert find_nulls(FactorValues(None)) == set()
    assert find_nulls(1) == set()
    assert find_nulls(1.0) == set()
    assert find_nulls("string") == set()
    assert find_nulls(numpy.array(1)) == set()
    assert find_nulls([None, 1, 2]) == {0}
    assert find_nulls({"key": [1, 2, numpy.nan], "key2": [numpy.nan, 1, 0]}) == {0, 2}
    assert find_nulls(FactorValues([None, 1, 2])) == {0}
    assert find_nulls(numpy.array([numpy.nan, 1, 2])) == {0}
    assert find_nulls(numpy.array([[numpy.nan, 1], [0, numpy.nan], [1, 1]])) == {0, 1}
    assert find_nulls(numpy.array([numpy.nan, 1 + 2j], dtype=complex)) == {0}
    assert find_nulls(numpy.array("hello")) == set()
    assert find_nulls(numpy.array(["a", "b", "c"])) == set()
    assert find_nulls(numpy.array([["a", "b"], ["c", "d"]])) == set()
    assert find_nulls(numpy.array(b"hello")) == set()
    assert find_nulls(numpy.array([b"a", b"b"])) == set()
    assert find_nulls(numpy.array(True)) == set()
    assert find_nulls(numpy.array([True, False])) == set()
    assert find_nulls(numpy.array([1, 2, 3], dtype=int)) == set()
    assert find_nulls(numpy.array("a", dtype=object)) == set()
    assert find_nulls(numpy.array([None, "a", numpy.nan], dtype=object)) == {0, 2}
    assert find_nulls(numpy.array([["a", None], ["b", "c"]], dtype=object)) == {0}
    assert find_nulls(numpy.array(numpy.datetime64("2020-01-01", "D"))) == set()
    assert find_nulls(
        numpy.array([numpy.datetime64("NaT", "D"), numpy.datetime64("2020-01-01", "D")])
    ) == {0}
    assert find_nulls(
        numpy.array(
            [
                [numpy.datetime64("2020-01-01", "D"), numpy.datetime64("NaT", "D")],
                [
                    numpy.datetime64("2020-01-02", "D"),
                    numpy.datetime64("2020-01-03", "D"),
                ],
            ]
        )
    ) == {0}
    assert find_nulls(
        numpy.array([numpy.timedelta64("NaT", "D"), numpy.timedelta64(1, "D")])
    ) == {0}
    assert find_nulls(FactorValues(numpy.array([numpy.nan, 1, 2]))) == {0}
    assert find_nulls(pandas.Series([None, 1, 2])) == {0}
    assert find_nulls(FactorValues(pandas.Series([None, 1, 2]))) == {0}
    assert find_nulls(scipy.sparse.csc_matrix([[numpy.nan], [1], [2]])) == {0}
    assert find_nulls(
        FactorValues(scipy.sparse.csc_matrix([[numpy.nan], [1], [2]]))
    ) == {0}

    with pytest.raises(
        ValueError, match=re.escape("Constant value is null, invalidating all rows.")
    ):
        find_nulls(numpy.nan)

    with pytest.raises(
        ValueError, match=re.escape("Constant value is null, invalidating all rows.")
    ):
        find_nulls(numpy.array(numpy.nan))

    with pytest.raises(
        ValueError, match=re.escape("Constant value is null, invalidating all rows.")
    ):
        find_nulls(numpy.array(None, dtype=object))

    with pytest.raises(
        ValueError, match=re.escape("Constant value is null, invalidating all rows.")
    ):
        find_nulls(numpy.array(numpy.datetime64("NaT", "D")))

    with pytest.raises(
        ValueError,
        match=re.escape(
            "Cannot check for null indices for arrays of more than 2 dimensions."
        ),
    ):
        find_nulls(numpy.array([[[1]]]))

    with pytest.raises(
        ValueError,
        match=re.escape(
            "No implementation of `find_nulls()` for type `<class 'tuple'>`."
        ),
    ):
        find_nulls((1, 2, 3))


def test_drop_rows():
    assert drop_rows([1, 2, 3], [1]) == [1, 3]
    assert drop_rows([1, 2, 3, 4], [0, 2, 2]) == [2, 4]
    assert drop_rows([1, 2, 3], []) == [1, 2, 3]
    assert numpy.all(
        drop_rows(pandas.Series([1, 2, 3]), [0]) == pandas.Series([2, 3], index=[1, 2])
    )
    assert numpy.all(drop_rows(numpy.array([1, 2, 3]), [0]) == numpy.array([2, 3]))
    assert numpy.all(
        drop_rows(scipy.sparse.csc_matrix([[1, 2], [3, 4]]), [0]).todense()
        == numpy.array([[3, 4]])
    )

    with pytest.raises(
        ValueError,
        match=re.escape(
            "No implementation of `drop_rows()` for values of type `<class 'tuple'>`."
        ),
    ):
        drop_rows((1, 2, 3), ())


@pytest.mark.parametrize(
    "index,drop_idx,expected_values,expected_index",
    [
        ([0, 0, 1], [0], [2, 3], [0, 1]),
        ([0, 0, 1], [1], [1, 3], [0, 1]),
        ([0, 0, 1], [], [1, 2, 3], [0, 0, 1]),
        (["a", "a", "b"], [0], [2, 3], ["a", "b"]),
        (["a", "a", "b"], [1], [1, 3], ["a", "b"]),
        (["a", "a", "b"], (), [1, 2, 3], ["a", "a", "b"]),
    ],
)
def test_drop_rows_duplicate_pandas_index(
    index, drop_idx, expected_values, expected_index
):
    series = pandas.Series([1, 2, 3], index=index)
    result = drop_rows(series, drop_idx)
    pandas.testing.assert_series_equal(
        result, pandas.Series(expected_values, index=expected_index)
    )
