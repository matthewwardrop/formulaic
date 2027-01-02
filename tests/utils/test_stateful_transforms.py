import re

import numpy
import pandas
import pytest

from formulaic import model_matrix
from formulaic.utils.stateful_transforms import stateful_eval, stateful_transform
from formulaic.utils.variables import Variable


@stateful_transform
def dummy_transform(data, _state=None, _spec=None, _metadata=None):
    if _metadata is not None:
        _metadata["added"] = True
    if "data" not in _state:
        _state["data"] = data
    return _state["data"]


def test_stateful_transform():
    state = {}
    metadata = {}
    assert dummy_transform(1, _state=state, _metadata=metadata) == 1
    assert state["data"] == 1
    assert metadata.get("added") is True
    assert dummy_transform(2, _state=state) == 1
    assert dummy_transform(2) == 2
    assert not hasattr(dummy_transform, "get_required_variables")


def test_stateful_eval():
    state = {}

    assert (
        stateful_eval(
            "dummy_transform(data)",
            {"dummy_transform": dummy_transform, "data": 1},
            None,
            state,
            None,
        )
        == 1
    )
    assert state == {"dummy_transform(data)": {"data": 1}}
    assert (
        stateful_eval(
            "dummy_transform(data)",
            {"dummy_transform": dummy_transform, "data": 2},
            None,
            state,
            None,
        )
        == 1
    )

    with pytest.raises(
        RuntimeError,
        match=re.escape(
            "Reserved names {'__FORMULAIC_CONTEXT__'} are already in use in the "
            "evaluation environment."
        ),
    ):
        stateful_eval(
            "dummy_transform(data)",
            {
                "dummy_transform": dummy_transform,
                "data": 1,
                "__FORMULAIC_CONTEXT__": {},
            },
            None,
            state,
            None,
        )


def test_stateful_eval_keyword_column_reuses_state():
    # A column named like a Python keyword (e.g. `class`) must reuse the
    # state trained on the first evaluation, not silently retrain.
    state = {}
    assert (
        stateful_eval(
            "dummy_transform(`class`)",
            {"dummy_transform": dummy_transform, "class": 1},
            None,
            state,
            None,
        )
        == 1
    )
    assert (
        stateful_eval(
            "dummy_transform(`class`)",
            {"dummy_transform": dummy_transform, "class": 2},
            None,
            state,
            None,
        )
        == 1
    )
    assert list(state) == ["dummy_transform(class_1)"]


def test_stateful_eval_variable_name_sanitization():
    assert (
        stateful_eval(
            "`data_a`",
            {"data_a": 1},
            None,
            None,
            None,
        )
        == 1
    )
    assert (
        stateful_eval(
            "`data|a`",
            {"data|a": 1},
            None,
            None,
            None,
        )
        == 1
    )
    assert (
        stateful_eval(
            "`data|a` / `data|b`",
            {"data|a": 1, "data|b": 2, "data_b": 3},
            None,
            None,
            None,
        )
        == 0.5
    )
    assert (
        stateful_eval(
            "`2data|a` / `2data|b`",
            {"2data|a": 1, "2data|b": 2, "2data_b": 3},
            None,
            None,
            None,
        )
        == 0.5
    )
    assert (
        stateful_eval(
            "sum([`2data|a` / `2data|b`, `2data_b`])",
            {"2data|a": 1, "2data|b": 2, "2data_b": 3},
            None,
            None,
            None,
        )
        == 3.5
    )

    with pytest.raises(SyntaxError):
        stateful_eval(
            "`2data|a",
            {"2data|a": 1, "2data|b": 2, "2data_b": 3},
            None,
            None,
            None,
        )


def test_stateful_eval_distribution():
    state = {}

    assert stateful_eval(
        "dummy_transform(data)",
        {
            "dummy_transform": dummy_transform,
            "data": {"__property__": "value", "a": 1, "b": 2},
        },
        None,
        state,
        None,
    ) == {"__property__": "value", "a": 1, "b": 2}
    assert state == {"dummy_transform(data)": {"a": {"data": 1}, "b": {"data": 2}}}
    assert stateful_eval(
        "dummy_transform(data)",
        {
            "dummy_transform": dummy_transform,
            "data": {"__property__": "value2", "a": 3, "b": 4},
        },
        None,
        state,
        None,
    ) == {"__property__": "value2", "a": 1, "b": 2}


def test_stateful_eval_func_attr():
    assert stateful_eval("numpy.exp(0)", {"numpy": numpy}, None, {}, None) == 1.0

    with pytest.raises(NameError):
        assert stateful_eval("non_existent.me_too(0)", {}, None, {}, None)

    with pytest.raises(AttributeError):
        stateful_eval("numpy.non_existent(0)", {"numpy": numpy}, None, {}, None)


def test_stateful_eval_no_double_arg_evaluation():
    calls = []

    def track(val):
        calls.append(val)
        return val

    stateful_eval(
        "dummy_transform(track(data))",
        {"dummy_transform": dummy_transform, "track": track, "data": 42},
        None,
        {},
        None,
        variables=set(),
    )
    assert calls == [42]

    inner_calls = []

    @stateful_transform
    def inner_stateful(val):
        inner_calls.append(val)
        return val

    @stateful_transform(
        get_required_variables=lambda data, col, *args, **kwargs: (
            Variable(col, roles={Variable.Role.VALUE}),
        )
    )
    def outer_hook(data, col, _context=None):
        return data + _context[col]

    vars_out = set()
    result = stateful_eval(
        "outer_hook(inner_stateful(data), 'extra')",
        {
            "outer_hook": outer_hook,
            "inner_stateful": inner_stateful,
            "data": 42,
            "extra": 8,
        },
        None,
        {},
        None,
        variables=vars_out,
    )
    assert result == 50
    assert inner_calls == [42]
    assert "extra" in vars_out
    assert "data" in vars_out


def test_stateful_eval_nested_transforms_and_context():
    df = pandas.DataFrame({"x": [1.0, 2.0, 3.0], "y": [4.0, 5.0, 6.0]})

    mm = model_matrix("center(Q('x'))", df)
    assert numpy.allclose(mm["center(Q('x'))"], [-1.0, 0.0, 1.0])
    assert mm.model_spec.required_variables == {"x"}

    @stateful_transform(
        get_required_variables=lambda data, col, *args, **kwargs: (
            Variable(col, roles={Variable.Role.VALUE}),
        )
    )
    def add_col(data, col, _context=None):
        return data + _context.data[col]

    mm2 = model_matrix("add_col(Q('x'), 'y')", df, context={"add_col": add_col})
    assert numpy.allclose(mm2["add_col(Q('x'), 'y')"], [5.0, 7.0, 9.0])
    assert mm2.model_spec.required_variables == {"x", "y"}

    @stateful_transform(
        get_required_variables=lambda data, key, _context=None: (
            Variable(_context[key], roles={Variable.Role.VALUE}),
        )
    )
    def add_indirect(data, key, _context=None):
        return data + _context.data[_context[key]]

    mm3 = model_matrix(
        "add_indirect(Q('x'), 'target')",
        df,
        context={"add_indirect": add_indirect, "target": "y"},
    )
    assert numpy.allclose(mm3["add_indirect(Q('x'), 'target')"], [5.0, 7.0, 9.0])
    assert mm3.model_spec.required_variables == {"x", "y"}

    # Arbitrarily deep nesting combining standard transforms, Q, and custom hooks.
    df_deep = pandas.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0],
            "y": [10.0, 20.0, 30.0, 40.0, 50.0],
            "z": [100.0, 200.0, 300.0, 400.0, 500.0],
        }
    )
    mm_deep = model_matrix(
        "add_col(add_col(center(Q('x')), 'y'), 'z')",
        df_deep,
        context={"add_col": add_col},
    )
    assert numpy.allclose(
        mm_deep["add_col(add_col(center(Q('x')), 'y'), 'z')"],
        [-2.0 + 110.0, -1.0 + 220.0, 0.0 + 330.0, 1.0 + 440.0, 2.0 + 550.0],
    )
    assert mm_deep.model_spec.required_variables == {"x", "y", "z"}

    mm_deep_std = model_matrix("scale(center(bs(Q('x'), df=3)))", df_deep)
    assert mm_deep_std.model_spec.required_variables == {"x"}

    # Chained method calls on stateful transforms.
    df_na = pandas.DataFrame({"x": [1.0, numpy.nan, 3.0], "y": [4.0, 5.0, 6.0]})
    mm_chain = model_matrix("{Q('x').fillna(0)}", df_na)
    assert numpy.allclose(mm_chain["Q('x').fillna(0)"], [1.0, 0.0, 3.0])
    assert mm_chain.model_spec.required_variables == {"x"}

    mm_chain_nested = model_matrix("{center(Q('x').fillna(0))}", df_na)
    assert numpy.allclose(
        mm_chain_nested["center(Q('x').fillna(0))"],
        [1.0 - 4.0 / 3.0, 0.0 - 4.0 / 3.0, 3.0 - 4.0 / 3.0],
    )
    assert mm_chain_nested.model_spec.required_variables == {"x"}

    mm_chain_custom = model_matrix(
        "{add_col(Q('x').fillna(0), 'y')}", df_na, context={"add_col": add_col}
    )
    assert numpy.allclose(
        mm_chain_custom["add_col(Q('x').fillna(0), 'y')"], [5.0, 5.0, 9.0]
    )
    assert mm_chain_custom.model_spec.required_variables == {"x", "y"}

    # Dynamic / curried callable returning a transform.
    def make_transform(col):
        def inner(data):
            return data + df_deep[col]

        return inner

    mm_curried = model_matrix(
        "{make_transform('y')(Q('x'))}",
        df_deep,
        context={"make_transform": make_transform},
    )
    assert numpy.allclose(
        mm_curried["make_transform('y')(Q('x'))"], [11.0, 22.0, 33.0, 44.0, 55.0]
    )
    assert mm_curried.model_spec.required_variables == {"x"}

    # Fitted ModelSpec with custom hook wrapping bs() re-materialized on a 1-row DataFrame.
    df_spline = pandas.DataFrame(
        {"x": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], "y": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]}
    )

    mm_fit = model_matrix(
        "add_col(bs(x, df=5), 'y')",
        df_spline,
        context={"add_col": add_col},
    )
    saved_state = {
        k: (v.copy() if isinstance(v, dict) else v)
        for k, v in mm_fit.model_spec.transform_state.items()
    }
    df_one = pandas.DataFrame({"x": [2.5], "y": [100.0]})
    mm_pred = mm_fit.model_spec.get_model_matrix(df_one, context={"add_col": add_col})
    assert mm_pred.shape == (1, mm_fit.shape[1])
    assert mm_pred.model_spec.required_variables == {"x", "y"}
    assert mm_fit.model_spec.transform_state == saved_state


def test_stateful_eval_duplicate_calls():
    state = {}
    assert (
        stateful_eval(
            "dummy_transform(data) + dummy_transform(data)",
            {"dummy_transform": dummy_transform, "data": 3},
            None,
            state,
            None,
        )
        == 6
    )
    assert state == {"dummy_transform(data)": {"data": 3}}
    assert (
        stateful_eval(
            "dummy_transform(data) + dummy_transform(data)",
            {"dummy_transform": dummy_transform, "data": 10},
            None,
            state,
            None,
        )
        == 6
    )

    df_train = pandas.DataFrame({"x": [1.0, 2.0, 3.0]})
    df_test = pandas.DataFrame({"x": [4.0, 5.0]})

    mm_q = model_matrix("{Q('x') + Q('x')}", df_train)
    assert numpy.allclose(mm_q["Q('x') + Q('x')"].to_numpy(), [2.0, 4.0, 6.0])

    mm_scale_train = model_matrix("{scale(x) + scale(x)}", df_train)
    expected_train = 2 * (df_train["x"] - df_train["x"].mean()) / df_train["x"].std()
    assert numpy.allclose(
        mm_scale_train["scale(x) + scale(x)"].to_numpy(), expected_train.to_numpy()
    )

    mm_scale_test = model_matrix(mm_scale_train.model_spec, df_test)
    expected_test = 2 * (df_test["x"] - df_train["x"].mean()) / df_train["x"].std()
    assert numpy.allclose(
        mm_scale_test["scale(x) + scale(x)"].to_numpy(), expected_test.to_numpy()
    )


def test_stateful_eval_quotes_and_backslashes():
    @stateful_transform
    def echo(key, _state=None, _context=None):
        if "seen" not in _state:
            _state["seen"] = key
        return _context[key]

    for key in ["a'b", 'a"b', "a\\b"]:
        state = {}
        expr = f"echo({key!r})"
        assert stateful_eval(expr, {"echo": echo, key: 7}, None, state, None) == 7
        assert expr in state
        assert state[expr] == {"seen": key}

    df = pandas.DataFrame({"a'b": [1.0, 2.0], 'a"b': [3.0, 4.0], "a\\b": [5.0, 6.0]})

    mm_single = model_matrix("""Q("a'b")""", df)
    assert numpy.allclose(mm_single["""Q("a'b")"""].to_numpy(), [1.0, 2.0])

    mm_double = model_matrix("""Q('a"b')""", df)
    assert numpy.allclose(mm_double["""Q('a"b')"""].to_numpy(), [3.0, 4.0])

    mm_backslash = model_matrix(r"Q('a\\b')", df)
    assert numpy.allclose(mm_backslash[r"Q('a\\b')"].to_numpy(), [5.0, 6.0])


def test_model_matrix_keyword_column_name():
    df = pandas.DataFrame({"class": [1.0, numpy.e, numpy.e**2]})
    mm = model_matrix("log(`class`)", df)
    assert numpy.allclose(mm["log(`class`)"].to_numpy(), [0.0, 1.0, 2.0])
