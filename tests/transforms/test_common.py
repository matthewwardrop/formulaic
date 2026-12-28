import numpy
import pandas
import pytest

from formulaic import model_matrix
from formulaic.transforms import TRANSFORMS


def test_exp10():
    exp10 = TRANSFORMS["exp10"]
    assert exp10(0) == 1
    assert exp10(1) == 10
    assert exp10(2) == 100
    assert exp10(3) == 1000
    numpy.testing.assert_allclose(
        exp10(numpy.array([0.0, 1.0, 2.0, -1.0])),
        numpy.array([1.0, 10.0, 100.0, 0.1]),
    )
    values = numpy.array([1.0, 2.5, 10.0, 100.0])
    numpy.testing.assert_allclose(exp10(TRANSFORMS["log10"](values)), values)

    df = pandas.DataFrame({"x": [0.0, 1.0, 2.0, -1.0]})
    mm = model_matrix("exp10(x)", df)
    numpy.testing.assert_allclose(mm["exp10(x)"], [1.0, 10.0, 100.0, 0.1])


def test_common_transforms():
    values = numpy.array([1.0, 2.0, 4.0, 8.0])
    numpy.testing.assert_allclose(TRANSFORMS["exp"](TRANSFORMS["log"](values)), values)
    numpy.testing.assert_allclose(
        TRANSFORMS["exp2"](TRANSFORMS["log2"](values)), values
    )
    assert TRANSFORMS["log10"](1000.0) == pytest.approx(3.0)
    assert TRANSFORMS["log2"](8.0) == pytest.approx(3.0)
    assert TRANSFORMS["exp2"](3.0) == pytest.approx(8.0)
