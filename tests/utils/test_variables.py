from formulaic.transforms.patsy_compat import Q
from formulaic.transforms.scale import center, scale
from formulaic.utils.layered_mapping import LayeredMapping
from formulaic.utils.stateful_transforms import stateful_transform
from formulaic.utils.variables import (
    Variable,
    get_expression_variables,
    get_required_variables,
)


def test_get_expression_variables():
    assert get_expression_variables("a + b", {}) == {"a", "b"}
    variables = get_expression_variables(
        "a + b * c.d",
        LayeredMapping(
            {"a": 1},
            LayeredMapping(
                {"b": 1},
                LayeredMapping({"c": 1}, name="subchild"),
                name="child",
            ),
        ),
    )
    assert variables == {"a", "b", "c.d"}
    vd = {variable: variable for variable in variables}
    assert vd["a"].source is None
    assert vd["b"].source == "child"
    assert vd["c.d"].source == "child:subchild"


class test_variable:
    v_a = Variable("a", roles=["value"], source="data")
    v_a_2 = Variable("a", roles=["callable"], source="data")
    v_b = Variable("b", roles=["value"], source="data")

    combined = {v: v for v in Variable.union({v_a}, {v_a_2, v_b})}
    assert combined["a"].roles == {"value", "callable"}
    assert combined["a"].source == "data"
    assert combined["b"].roles == {"value"}
    assert combined["b"].source == "data"
    assert len(combined) == 2


def test_get_required_variables_stateful_transforms():
    # Without custom get_required_variables, variables come from AST args.
    assert get_required_variables("scale(x)", {"scale": scale}) == {"scale", "x"}
    assert get_required_variables("center(Q('x'))", {"center": center, "Q": Q}) == {
        "center",
        "Q",
        "x",
    }

    # Unresolvable arguments should not discard variables from AST traversal.
    assert get_required_variables("Q(col_name)", {"Q": Q}) == {"Q", "col_name"}

    @stateful_transform(
        get_required_variables=lambda data, col, *args, **kwargs: (
            Variable(col, roles={Variable.Role.VALUE}),
        )
    )
    def combine(data, col, _context=None):
        return data + _context.data[col]

    # Nested stateful transform with _context in delegated evaluation.
    ctx = LayeredMapping(
        LayeredMapping({"x": [1, 2], "y": [3, 4]}, name="data"),
        LayeredMapping({"combine": combine, "Q": Q}, name="transforms"),
    )
    req_vars = get_required_variables("combine(Q('x'), 'y')", ctx)
    assert req_vars == {"combine", "Q", "x", "y"}

    # Transform whose get_required_variables accepts _context.
    @stateful_transform(
        get_required_variables=lambda data, key, _context=None: (
            Variable(_context[key], roles={Variable.Role.VALUE}),
        )
    )
    def combine_indirect(data, key, _context=None):
        return data + _context.data[_context[key]]

    ctx_indirect = LayeredMapping(
        LayeredMapping({"x": [1, 2], "y": [3, 4]}, name="data"),
        LayeredMapping(
            {"combine_indirect": combine_indirect, "Q": Q}, name="transforms"
        ),
        LayeredMapping({"target": "y"}, name="context"),
    )
    req_vars_indirect = get_required_variables(
        "combine_indirect(Q('x'), 'target')", ctx_indirect
    )
    assert req_vars_indirect == {"combine_indirect", "Q", "x", "y"}

    # Pre-materialization (no data layer) with unresolvable args still extracts
    # variables from both outer custom hooks and inner nested transforms.
    pre_env = {"combine": combine, "center": center, "Q": Q}
    assert get_required_variables("combine(x, 'y')", pre_env) == {"combine", "x", "y"}
    assert get_required_variables("combine(center(Q('x')), 'y')", pre_env) == {
        "combine",
        "center",
        "Q",
        "x",
        "y",
    }
    assert get_required_variables(
        "combine(combine(center(Q('x')), 'y'), 'z')", pre_env
    ) == {"combine", "center", "Q", "x", "y", "z"}

    # Chained method / attribute calls on stateful transforms and curried calls.
    assert get_required_variables("Q('x').fillna(0)", {"Q": Q}) == {"Q", "x"}
    assert get_required_variables("scale(x).clip(0)", {"scale": scale}) == {
        "scale",
        "x",
    }
    assert get_required_variables("Q('x').values", {"Q": Q}) == {"Q", "x"}
    assert get_required_variables(
        "center(Q('x').fillna(0))", {"center": center, "Q": Q}
    ) == {
        "center",
        "Q",
        "x",
    }
    assert get_required_variables(
        "make_transform('y')(Q('x'))", {"make_transform": lambda c: lambda d: d, "Q": Q}
    ) == {"make_transform", "Q", "x"}

    # Pre-materialization _context hook without a data layer, and missing key fallback.
    assert get_required_variables(
        "combine_indirect(x, 'target')",
        {"combine_indirect": combine_indirect, "target": "y"},
    ) == {"combine_indirect", "x", "y"}
    assert get_required_variables(
        "combine_indirect(x, 'missing')",
        {"combine_indirect": combine_indirect},
    ) == {"combine_indirect", "x"}

    # Custom hook whose inspected argument is a stateful transform call.
    assert get_required_variables("Q(center(x))", {"Q": Q, "center": center}) == {
        "Q",
        "center",
        "x",
    }
    assert get_required_variables(
        "Q(center(x))", {"Q": Q, "center": center, "x": [1.0, 2.0]}
    ) == {"Q", "center", "x"}

    # Named keyword argument passed to a custom hook.
    assert get_required_variables("combine(x, col='y')", {"combine": combine}) == {
        "combine",
        "x",
        "y",
    }

    # *args / **kwargs unpacking in custom hook calls (resolvable and unresolvable).
    assert get_required_variables(
        "combine(*hook_args)", {"combine": combine, "hook_args": (1, "y")}
    ) == {"combine", "hook_args", "y"}
    assert get_required_variables(
        "combine(**hook_kwargs)",
        {"combine": combine, "hook_kwargs": {"data": 1, "col": "y"}},
    ) == {"combine", "hook_kwargs", "y"}
    assert get_required_variables("combine(*missing_args)", {"combine": combine}) == {
        "combine",
        "missing_args",
    }
    assert get_required_variables(
        "combine(**missing_kwargs)", {"combine": combine}
    ) == {"combine", "missing_kwargs"}

    # Dotted access on a backtick-sanitized name.
    assert get_required_variables("`a b`.fillna(0)", {}) == {"a b.fillna"}
    assert get_required_variables("`a b`.values", {}) == {"a b.values"}
