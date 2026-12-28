import functools
import itertools

import pytest

from formulaic.errors import FormulaSyntaxError
from formulaic.parser import DefaultOperatorResolver
from formulaic.parser.algos.sanitize_tokens import sanitize_tokens
from formulaic.parser.algos.tokenize import tokenize
from formulaic.parser.algos.tokens_to_ast import tokens_to_ast
from formulaic.parser.types import Operator, Token


class ExtendedOperatorResolver(DefaultOperatorResolver):
    @property
    def operators(self):
        return super().operators + [
            # Acts like '+' but as a postfix operator
            Operator(
                "@",
                arity=2,
                precedence=1000,
                associativity="right",
                fixity="postfix",
                to_terms=lambda *args: set(
                    itertools.chain(*[arg.to_terms() for arg in args])
                ),
            ),
        ]


FORMULA_TO_AST_TESTS = {
    "": None,
    " ": None,
    " \n": None,
    # Token passthrough
    "1": "1",
    "a": "a",
    # Simple addition
    "1 + 2": ["+", "1", "2"],
    "a + 1": ["+", "a", "1"],
    "a 1 @": ["@", "a", "1"],
    # Parentheses
    "(a + 1)": ["+", "a", "1"],
    "(((a)))": "a",
    # Order of operations
    "a + b + 1": ["+", ["+", "a", "b"], "1"],
    "(a + (b + 1))": ["+", "a", ["+", "b", "1"]],
    # Python token parsing
    "np.log(a) + np.cos(b)": ["+", "np.log(a)", "np.cos(b)"],
    # LHS / RHS separator
    "~ a": ["~", "a"],
    "a ~ b + c": ["~", "a", ["+", "b", "c"]],
    # Unary operators
    "-1": ["-", "1"],
    "a + -b": ["-", "a", "b"],
    "1 + -x": ["-", "1", "x"],
    "a + (-b)": ["+", "a", ["-", "b"]],
    "a * -x": ["*", "a", ["-", "x"]],
    "a * +x": ["*", "a", ["+", "x"]],
    "a : -x": [":", "a", ["-", "x"]],
    "a * -b:c": ["*", "a", [":", ["-", "b"], "c"]],
    "a * -b + c": ["+", ["*", "a", ["-", "b"]], "c"],
    "a * -b * c": ["*", ["*", "a", ["-", "b"]], "c"],
    "x / -2 * b": ["*", ["/", "x", ["-", "2"]], "b"],
    "a / +b * c": ["*", ["/", "a", ["+", "b"]], "c"],
    "a * ++x": ["*", "a", ["+", "x"]],
    "a * --x": ["*", "a", ["+", "x"]],
    "a * +-x": ["*", "a", ["-", "x"]],
    # Check operator precedences
    "a + b ~ c * d": ["~", ["+", "a", "b"], ["*", "c", "d"]],
    "a + b * c": ["+", "a", ["*", "b", "c"]],
    "a * b + c": ["+", ["*", "a", "b"], "c"],
    "a * b - c": ["-", ["*", "a", "b"], "c"],
    "a + b:c": ["+", "a", [":", "b", "c"]],
    "(a + b):c": [":", ["+", "a", "b"], "c"],
    "a * b:c": ["*", "a", [":", "b", "c"]],
    "a * b:c + d": ["+", ["*", "a", [":", "b", "c"]], "d"],
    "a + b / c": ["+", "a", ["/", "b", "c"]],
    "-a**2": ["-", ["**", "a", "2"]],
    "-a:b": [":", ["-", "a"], "b"],
    "a 1 @ + b": ["+", ["@", "a", "1"], "b"],
}

FORMULA_ERRORS = {
    "a b +": [
        FormulaSyntaxError,
        r"Operator `\+` has insufficient arguments and/or is misplaced.",
    ],
    "a * @": [
        FormulaSyntaxError,
        r"Operator `\*@` is incorrectly used.",
    ],
    "a * ~b": [
        FormulaSyntaxError,
        r"Operator `\*~` is incorrectly used.",
    ],
    "( a + b": [FormulaSyntaxError, r"Could not find matching context marker."],
    "a + b )": [FormulaSyntaxError, r"Could not find matching context marker."],
    "(a + [b)": [FormulaSyntaxError, r"Could not find matching context marker."],
    "[a + (b]": [FormulaSyntaxError, r"Could not find matching context marker."],
    "a b": [FormulaSyntaxError, r"Missing operator between `a` and `b`."],
    "(a b) + c": [FormulaSyntaxError, r"Missing operator between `a` and `b`."],
    "a + (b c)": [FormulaSyntaxError, r"Missing operator between `b` and `c`."],
    "y + y2 y3 ~ x + z": [
        FormulaSyntaxError,
        r"Missing operator between `y2` and `y3`.",
    ],
}


@pytest.mark.parametrize("formula,flattened", FORMULA_TO_AST_TESTS.items())
def test_formula_to_ast(formula, flattened):
    ast = tokens_to_ast(tokenize(formula), ExtendedOperatorResolver())
    if flattened is None:
        assert ast is flattened
    else:
        assert ast.flatten(str_args=True) == flattened


def test_separate_infix_and_prefix_tokens():
    tokens = [
        Token("a", kind=Token.Kind.NAME),
        Token("+", kind=Token.Kind.OPERATOR),
        Token("-", kind=Token.Kind.OPERATOR),
        Token("b", kind=Token.Kind.NAME),
    ]
    ast = tokens_to_ast(tokens, ExtendedOperatorResolver())
    assert ast.flatten(str_args=True) == ["+", "a", ["-", "b"]]

    tokens = [
        Token("a", kind=Token.Kind.NAME),
        Token("*", kind=Token.Kind.OPERATOR),
        Token("-", kind=Token.Kind.OPERATOR),
        Token("b", kind=Token.Kind.NAME),
    ]
    ast = tokens_to_ast(tokens, ExtendedOperatorResolver())
    assert ast.flatten(str_args=True) == ["*", "a", ["-", "b"]]


def test_eager_postfix_and_arbitrary_arities():
    class CustomOperatorResolver(DefaultOperatorResolver):
        @property
        def operators(self):
            return super().operators + [
                # Low-precedence unary postfix (below '+' and '*')
                Operator("!", arity=1, precedence=50, fixity="postfix"),
                # Low-precedence binary postfix (below '*')
                Operator("@", arity=2, precedence=50, fixity="postfix"),
                # High-precedence unary prefix (above '@' and '*')
                Operator("#", arity=1, precedence=400, fixity="prefix"),
                # Binary prefix operator
                Operator("$", arity=2, precedence=300, fixity="prefix"),
            ]

    resolver = CustomOperatorResolver()

    # Low-precedence postfix followed by higher-precedence infix
    assert tokens_to_ast(tokenize("a + b! * c"), resolver).flatten(str_args=True) == [
        "*",
        ["!", ["+", "a", "b"]],
        "c",
    ]
    assert tokens_to_ast(tokenize("a 1 @ * b"), resolver).flatten(str_args=True) == [
        "*",
        ["@", "a", "1"],
        "b",
    ]
    # Unclaimed left operand claimed by a later multi-arity postfix after a prefix arg
    assert tokens_to_ast(tokenize("a #b @"), resolver).flatten(str_args=True) == [
        "@",
        "a",
        ["#", "b"],
    ]
    # Multi-arity prefix operator
    assert tokens_to_ast(tokenize("$ a b + c"), resolver).flatten(str_args=True) == [
        "+",
        ["$", "a", "b"],
        "c",
    ]
    assert tokens_to_ast(tokenize("$ #a #b"), resolver).flatten(str_args=True) == [
        "$",
        ["#", "a"],
        ["#", "b"],
    ]
    assert tokens_to_ast(tokenize("$ a -b"), resolver).flatten(str_args=True) == [
        "$",
        "a",
        ["-", "b"],
    ]


def test_higher_precedence_prefix_does_not_shadow_infix():
    class HighPrecUnaryResolver(DefaultOperatorResolver):
        @property
        def operators(self):
            ops = []
            for op in super().operators:
                if op.symbol in ("+", "-") and op.fixity is Operator.Fixity.PREFIX:
                    ops.append(
                        Operator(
                            op.symbol,
                            arity=1,
                            precedence=400,
                            associativity="right",
                            fixity="prefix",
                            to_terms=op._to_terms,
                        )
                    )
                else:
                    ops.append(op)
            return ops

    resolver = HighPrecUnaryResolver()
    assert tokens_to_ast(tokenize("a - b"), resolver).flatten(str_args=True) == [
        "-",
        "a",
        "b",
    ]
    assert tokens_to_ast(tokenize("a * -b * c"), resolver).flatten(str_args=True) == [
        "*",
        ["*", "a", ["-", "b"]],
        "c",
    ]


@pytest.mark.parametrize(
    "formula,flattened",
    [
        (".", ["."]),
        (".^2", ["^", ["."], "2"]),
        ("a + .", ["+", "a", ["."]]),
        ("a . @", ["@", "a", ["."]]),
    ],
)
def test_nullary_operator(formula, flattened):
    ast = tokens_to_ast(sanitize_tokens(tokenize(formula)), ExtendedOperatorResolver())
    assert ast.flatten(str_args=True) == flattened


@pytest.mark.parametrize("formula,exception_info", FORMULA_ERRORS.items())
def test_tokenize_exceptions(formula, exception_info):
    with pytest.raises(exception_info[0], match=exception_info[1]):
        list(tokens_to_ast(tokenize(formula), ExtendedOperatorResolver()))
