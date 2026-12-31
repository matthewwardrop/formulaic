import re
from pyexpat import model

import numpy
import pandas
import pytest
import scipy.sparse

from formulaic import (
    Formula,
    ModelMatrices,
    ModelMatrix,
    ModelSpec,
    ModelSpecs,
    model_matrix,
)
from formulaic.materializers.base import FormulaMaterializerMeta
from formulaic.materializers.pandas import PandasMaterializer
from formulaic.parser.types import Factor, Term


class TestModelSpec:
    @pytest.fixture
    def data(self):
        return pandas.DataFrame(
            {
                "A": ["a", "b", "c"],
                "a": [0, 0, 1],
            }
        )

    @pytest.fixture
    def data2(self):
        return pandas.DataFrame(
            {
                "A": ["a", "a", "a"],
                "a": [0, 0, 1],
            }
        )

    @pytest.fixture
    def formula(self):
        return Formula("a + A + A:a")

    @pytest.fixture
    def model_spec(self, formula, data):
        return formula.get_model_matrix(data).model_spec

    def test_constructor(self):
        with pytest.raises(
            ValueError,
            match=re.escape(
                r"Nominated `Formula` instance has structure, which is not permitted when attaching to a `ModelSpec` instance."
            ),
        ):
            ModelSpec(formula=Formula("y ~ x"))

    @pytest.mark.filterwarnings(
        r"ignore:`ModelSpec\.feature_.*` is deprecated.*:DeprecationWarning"
    )
    def test_attributes(self, model_spec):
        assert model_spec.formula == Formula("a + A + A:a")
        assert model_spec.ensure_full_rank is True
        assert model_spec.materializer == "pandas"
        assert model_spec.column_names == (
            "Intercept",
            "a",
            "A[T.b]",
            "A[T.c]",
            "A[T.b]:a",
            "A[T.c]:a",
        )
        assert model_spec.column_indices == {
            "Intercept": 0,
            "a": 1,
            "A[T.b]": 2,
            "A[T.c]": 3,
            "A[T.b]:a": 4,
            "A[T.c]:a": 5,
        }
        assert model_spec.term_slices == {
            "1": slice(0, 1),
            "a": slice(1, 2),
            "A": slice(2, 4),
            "A:a": slice(4, 6),
        }
        assert model_spec.terms == ["1", "a", "A", "A:a"]
        assert model_spec.term_factors == {
            "1": {"1"},
            "a": {"a"},
            "A": {"A"},
            "A:a": {"a", "A"},
        }
        assert model_spec.term_variables == {
            "1": set(),
            "a": {"a"},
            "A": {"A"},
            "A:a": {"a", "A"},
        }
        assert model_spec.factors == {"1", "a", "A"}
        assert model_spec.factor_terms == {
            "1": {"1"},
            "a": {"a", "A:a"},
            "A": {"A", "A:a"},
        }
        assert model_spec.factor_variables == {"1": set(), "a": {"a"}, "A": {"A"}}
        assert set(model_spec.factor_contrasts) == {"A"}
        assert model_spec.factor_contrasts["A"].levels == ["a", "b", "c"]
        assert model_spec.variables == {"a", "A"}
        assert model_spec.variable_terms == {"a": {"a", "A:a"}, "A": {"A", "A:a"}}
        assert model_spec.variable_indices == {
            "a": [1, 4, 5],
            "A": [2, 3, 4, 5],
        }
        assert model_spec.variables_by_source == {"data": {"a", "A"}}

    def test_get_column_indices(self, model_spec):
        assert model_spec.get_column_indices("a") == [1]
        assert model_spec.get_column_indices("A[T.b]:a") == [4]
        assert model_spec.get_column_indices(["a", "A[T.b]:a"]) == [1, 4]

    def test_get_term_indices(self, model_spec):
        assert model_spec.get_term_indices("a") == [0, 1]
        assert model_spec.get_term_indices(["a"]) == [1]
        assert model_spec.get_term_indices("a + a:A") == [0, 1, 4, 5]
        assert model_spec.get_term_indices(["a", "a:A"]) == [1, 4, 5]
        assert model_spec.get_term_indices(["a:A", "a"], ordering="none") == [4, 5, 1]

    def test_term_indices_lookup_with_colons(self):
        df = pandas.DataFrame({"x": [1.0, 2.0, 3.0], "a": [1.0, 0.0, 1.0]})

        ms_slice = Formula("x[0:3]").get_model_matrix(df).model_spec
        slice_term = next(t for t in ms_slice.terms if t != "1")
        assert repr(slice_term) == "x[0:3]"
        assert repr(slice_term) in ms_slice.term_indices
        assert ms_slice.term_indices["x[0:3]"] == [1]

        ms_dict = (
            Formula("x.replace({'a': 1})", _ordering="none")
            .get_model_matrix(pandas.DataFrame({"x": ["a", "b", "a"]}))
            .model_spec
        )
        dict_term = next(t for t in ms_dict.terms if t != "1")
        assert repr(dict_term) in ms_dict.term_indices

        ms_inter = Formula("x:a").get_model_matrix(df).model_spec
        assert "a:x" in ms_inter.term_indices
        assert "x:a" not in ms_inter.term_indices
        assert ms_inter.term_indices["a:x"] == [1]
        assert ms_inter.get_term_indices("x:a") == [0, 1]

        df_bt = pandas.DataFrame({"a:b": [1.0, 2.0, 3.0], "x": [1.0, 0.0, 1.0]})
        ms_bt = Formula("`a:b` + x:`a:b`").get_model_matrix(df_bt).model_spec
        assert "`a:b`" in ms_bt.term_indices
        assert "a:b" not in ms_bt.term_indices
        assert ms_bt.term_indices["`a:b`"] == [1]
        assert "`a:b`:x" in ms_bt.term_indices
        assert ms_bt.term_indices["`a:b`:x"] == [2]

    def test_get_variable_indices(self, model_spec):
        assert model_spec.get_variable_indices("a") == [1, 4, 5]
        assert model_spec.get_variable_indices("A") == [2, 3, 4, 5]

    def test_required_variables(self, model_spec):
        assert model_spec.structure
        assert model_spec.required_variables == {"a", "A"}

        # Derived using formula instead of structure
        assert model_spec.update(structure=None).required_variables == {"a", "A"}

    def test_get_slice(self, model_spec):
        s = slice(0, 1)
        assert model_spec.get_slice(s) is s
        assert model_spec.get_slice(0) == s
        assert model_spec.get_slice(model_spec.terms[1]) == slice(1, 2)
        assert model_spec.get_slice("A") == slice(2, 4)
        assert model_spec.get_slice("A[T.b]") == slice(2, 3)

        with pytest.raises(
            ValueError,
            match=re.escape(
                r"Model matrices built using this spec do not include term: `missing`."
            ),
        ):
            model_spec.get_slice(Term(factors=[Factor("missing")]))

        with pytest.raises(
            ValueError,
            match=re.escape(
                r"Model matrices built using this spec do not have any columns related to: `'missing'`."
            ),
        ):
            model_spec.get_slice("missing")

    @pytest.mark.parametrize("output", [None, "pandas", "numpy", "sparse"])
    @pytest.mark.parametrize("structured", [False, True])
    @pytest.mark.parametrize("missing", [False, True])
    def test_subset_get_model_matrix_drop_rows(self, output, structured, missing):
        train = pandas.DataFrame({"y": [5, 7, 9], "x": [1, 2, 3], "z": [4, 5, 6]})
        spec = Formula("y ~ x + z").get_model_matrix(train).model_spec
        spec = spec.subset("y ~ 0 + x") if structured else spec.rhs.subset(["x"])
        query = pandas.DataFrame(
            {"y": [10, 20, 30], "x": [4, 5, numpy.nan if missing else 6]},
            index=[10, 20, 30],
        )
        drop_rows = {1}
        matrices = spec.get_model_matrix(
            query, drop_rows=drop_rows, **({"output": output} if output else {})
        )
        matrix = matrices.rhs if structured else matrices
        values = matrix.toarray() if output == "sparse" else numpy.asarray(matrix)
        numpy.testing.assert_array_equal(values, [[4]] if missing else [[4], [6]])
        assert matrix.model_spec.column_names == ("x",)
        assert drop_rows == ({1, 2} if missing else {1})
        if output in (None, "pandas"):
            assert list(matrix.index) == ([10] if missing else [10, 30])
        if structured:
            lhs = matrices.lhs
            values = lhs.toarray() if output == "sparse" else numpy.asarray(lhs)
            numpy.testing.assert_array_equal(
                values, [[10]] if missing else [[10], [30]]
            )

    def test_get_model_matrix(self, model_spec, data2):
        m = model_spec.get_model_matrix(data2)

        assert isinstance(m, pandas.DataFrame)
        assert model_spec.column_names == tuple(m.columns)

        model_spec = model_spec.update(materializer=None)
        m2 = model_spec.get_model_matrix(data2)
        assert isinstance(m2, pandas.DataFrame)
        assert model_spec.column_names == tuple(m2.columns)

        m3 = model_spec.get_model_matrix(data2, output="sparse")
        assert isinstance(m3, scipy.sparse.spmatrix)

    def test_get_model_matrix_drop_rows(self, model_spec):
        df = pandas.DataFrame(
            {
                "A": ["a", "a", "a", "a"],
                "a": [0.0, 1.0, numpy.nan, 2.0],
            }
        )

        drop_rows = {0}
        m = model_spec.get_model_matrix(df, drop_rows=drop_rows, output="pandas")
        assert list(m.index) == [1, 3]
        assert drop_rows == {0, 2}

        drop_rows_override = {0}
        m2 = model_spec.get_model_matrix(
            df, drop_rows=drop_rows_override, ensure_full_rank=False
        )
        assert list(m2.index) == [1, 3]
        assert drop_rows_override == {0, 2}

    @pytest.mark.filterwarnings(
        "ignore:Data has categories outside:formulaic.errors.DataMismatchWarning"
    )
    def test_get_model_matrix_sparse_matches_pandas(self, model_spec, data2):
        pandas_matrix = model_spec.get_model_matrix(data2, output="pandas")
        sparse_matrix = model_spec.get_model_matrix(data2, output="sparse")

        numpy.testing.assert_allclose(
            sparse_matrix.todense(), pandas_matrix.to_numpy(), equal_nan=True
        )

        data2.loc[1, "A"] = "unknown"
        pandas_matrix = model_spec.get_model_matrix(data2, output="pandas")
        sparse_matrix = model_spec.get_model_matrix(data2, output="sparse")

        numpy.testing.assert_allclose(
            sparse_matrix.todense(), pandas_matrix.to_numpy(), equal_nan=True
        )

    def test_get_linear_constraints(self, model_spec):
        lc = model_spec.get_linear_constraints("`A[T.b]` - a = 3")
        assert numpy.allclose(lc.constraint_matrix, [[0.0, -1.0, 1.0, 0, 0.0, 0.0]])
        assert lc.constraint_values == [3]
        assert lc.variable_names == model_spec.column_names

    def test_differentiate(self, model_spec, formula):
        assert model_spec.differentiate("a").formula == formula.differentiate("a")

    def test_empty(self):
        model_spec = ModelSpec([])

        assert model_spec.factor_contrasts == {}

        with pytest.raises(
            RuntimeError,
            match=re.escape(
                "`ModelSpec.structure` has not yet been populated. This will "
                "likely be resolved by using the `ModelSpec` instance attached "
                "to the model matrix generated when calling `.get_model_matrix()`."
            ),
        ):
            model_spec.column_names

        with pytest.raises(
            RuntimeError,
            match=re.escape(
                "`ModelSpec.structure` has not yet been populated. This will "
                "likely be resolved by using the `ModelSpec` instance attached "
                "to the model matrix generated when calling `.get_model_matrix()`."
            ),
        ):
            model_spec.term_indices

        with pytest.raises(
            RuntimeError,
            match=re.escape(
                "`ModelSpec.structure` has not yet been populated. This will "
                "likely be resolved by using the `ModelSpec` instance attached "
                "to the model matrix generated when calling `.get_model_matrix()`."
            ),
        ):
            model_spec.term_variables

        with pytest.raises(
            RuntimeError,
            match=re.escape(
                "`ModelSpec.structure` has not yet been populated. This will "
                "likely be resolved by using the `ModelSpec` instance attached "
                "to the model matrix generated when calling `.get_model_matrix()`."
            ),
        ):
            model_spec.factor_variables

    def test_unrepresented_term(self):
        model_spec = (
            Formula("A")
            .get_model_matrix(pandas.DataFrame({"A": ["a", "a", "a"]}))
            .model_spec
        )

        assert model_spec.term_indices == {
            "1": [0],
            "A": [],
        }
        assert model_spec.term_slices == {
            "1": slice(0, 1),
            "A": slice(0, 0),
        }

    def test_subset(self, model_spec, data2):
        subset = model_spec.subset(["a"])
        assert subset.formula == ["a"]
        assert subset.variables == {"a"}
        assert numpy.allclose(
            model_spec.get_model_matrix(data2).values[:, model_spec.get_slice("a")],
            subset.get_model_matrix(data2).values,
        )

        subset = model_spec.subset(["a:A", "A"])
        assert subset.formula == ["A", "a:A"]
        assert subset.variables == {"a", "A"}
        assert numpy.allclose(
            model_spec.get_model_matrix(data2).values[
                :, model_spec.get_term_indices(["A", "a:A"])
            ],
            subset.get_model_matrix(data2).values,
        )

        with pytest.raises(
            ValueError,
            match=re.escape(
                "Cannot subset a `ModelSpec` using a formula that has structure."
            ),
        ):
            model_spec.subset("a | b")

        with pytest.raises(
            ValueError,
            match=re.escape(
                r"Cannot subset a model spec with terms not present in the original model spec: {new_var}"
            ),
        ):
            model_spec.subset("new_var")

    def test_model_specs(self, model_spec, data2):
        model_specs = ModelSpecs(a=model_spec)

        assert isinstance(model_specs.get_model_matrix(data2), ModelMatrices)
        assert isinstance(model_specs.get_model_matrix(data2).a, ModelMatrix)
        assert numpy.all(
            model_specs.get_model_matrix(data2).a == model_spec.get_model_matrix(data2)
        )
        assert model_specs.required_variables == {"a", "A"}
        sparse_matrices = model_specs.get_model_matrix(data2, output="sparse")
        assert isinstance(sparse_matrices, ModelMatrices)
        assert isinstance(sparse_matrices.a, scipy.sparse.spmatrix)

        # Validate missing materializer and output type behaviour
        model_specs2 = ModelSpecs(
            lhs=ModelSpec(formula="A"), rhs=ModelSpec(formula="a")
        )
        assert numpy.all(
            model_specs2.get_model_matrix(data2).lhs
            == ModelSpec(formula="A").get_model_matrix(data2)
        )

        # Validate non-joint generation of model matrices
        class MyPandasMaterializer(PandasMaterializer):
            REGISTER_NAME = "my_pandas_materializer"

        incompatible_specs = ModelSpecs(
            a=model_spec, b=model_spec.update(materializer=MyPandasMaterializer)
        )
        matrices = incompatible_specs.get_model_matrix(data2)
        assert isinstance(matrices, ModelMatrices)
        assert numpy.all(matrices.a == model_spec.get_model_matrix(data2))
        assert numpy.all(matrices.b == model_spec.get_model_matrix(data2))

        FormulaMaterializerMeta.REGISTERED_NAMES.pop("my_pandas_materializer")

        # Validate differentiation
        assert model_specs.differentiate("a").a == model_spec.differentiate("a")

        # Validate invalid type checking
        with pytest.raises(TypeError, match="`ModelSpecs` instances expect all.*"):
            ModelSpecs("invalid type!")

    def test_model_specs_subset(self, data, data2):
        ms = Formula("a ~ A + A:a").get_model_matrix(data).model_spec

        mss = ms.subset("a ~ A")

        assert mss.lhs.formula == ["a"]
        assert mss.rhs.formula == ["1", "A"]

        with pytest.raises(
            ValueError,
            match=re.escape(
                "Cannot subset a `ModelSpecs` instance using a formula with a different structure [indexing path `('rhs', 0)` not found]."
            ),
        ):
            ms.subset("a ~ A | A:a")

        with pytest.raises(
            ValueError,
            match=re.escape(
                "Formula has no structure, and hence does not match the structure of the `ModelSpec` instance."
            ),
        ):
            ms.subset("a + b")

    def test_model_specs_drop_rows(self):
        df = pandas.DataFrame(
            {
                "y": [1.0, 2.0, 3.0, numpy.nan],
                "x": [10.0, 20.0, numpy.nan, 40.0],
            }
        )

        drop_rows = {0}
        matrices = model_matrix("y ~ x", df, drop_rows=drop_rows)
        assert list(matrices.lhs.index) == [1]
        assert list(matrices.rhs.index) == [1]
        assert drop_rows == {0, 2, 3}

        spec = matrices.model_spec
        assert isinstance(spec, ModelSpecs)

        drop_rows_specs = {0}
        matrices2 = spec.get_model_matrix(df, drop_rows=drop_rows_specs)
        assert list(matrices2.lhs.index) == [1]
        assert list(matrices2.rhs.index) == [1]
        assert drop_rows_specs == {0, 2, 3}

        drop_rows_override = {0}
        matrices3 = spec.get_model_matrix(
            df, drop_rows=drop_rows_override, output="pandas"
        )
        assert list(matrices3.lhs.index) == [1]
        assert list(matrices3.rhs.index) == [1]
        assert drop_rows_override == {0, 2, 3}
