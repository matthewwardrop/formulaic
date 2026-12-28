import pytest

from formulaic.errors import FormulaSyntaxError
from formulaic.parser.algos.tokenize import tokenize

TOKEN_TESTS = {
    "": [],
    "a": ["name:a"],
    "a+b": ["name:a", "operator:+", "name:b"],
    "a + b": ["name:a", "operator:+", "name:b"],
    "a * b": ["name:a", "operator:*", "name:b"],
    "a * (b + c:d)": [
        "name:a",
        "operator:*",
        "context:(",
        "name:b",
        "operator:+",
        "name:c",
        "operator::",
        "name:d",
        "context:)",
    ],
    "[a + b]": ["context:[", "name:a", "operator:+", "name:b", "context:]"],
    "a() + d(a=1, b=2, c  = 3)": [
        "python:a()",
        "operator:+",
        "python:d(a=1, b=2, c  = 3)",
    ],
    '1.32 + "string" / b': [
        "value:1.32",
        "operator:+",
        'value:"string"',
        "operator:/",
        "name:b",
    ],
    "1e3+2.5E-4-.5e+2+1.e2": [
        "value:1e3",
        "operator:+",
        "value:2.5E-4",
        "operator:-",
        "value:.5e+2",
        "operator:+",
        "value:1.e2",
    ],
    "x1e3 + 1e3foo + 1e - 3": [
        "name:x1e3",
        "operator:+",
        "name:1e3foo",
        "operator:+",
        "name:1e",
        "operator:-",
        "value:3",
    ],
    "a ++ b": ["name:a", "operator:++", "name:b"],
    "a +   + b": ["name:a", "operator:++", "name:b"],
    "a(b() + c())": ["python:a(b() + c())"],
    "len({})": ["python:len({})"],
    r"'\''": [r"value:'\''"],
    '"abc" + "def"': ['value:"abc"', "operator:+", 'value:"def"'],
    "`a|b * 2:a{}`": ["name:a|b * 2:a{}"],
    "{`a|b` @ `b2:1`}": ["python:`a|b` @ `b2:1`"],
    "I(`a|b`)": ["python:I(`a|b`)"],
    "a + `a+b` + {a / b}": [
        "name:a",
        "operator:+",
        "name:a+b",
        "operator:+",
        "python:a / b",
    ],
    "a + `a(` + {a(`a`, '{`', '}`')}": [
        "name:a",
        "operator:+",
        "name:a(",
        "operator:+",
        "python:a(`a`, '{`', '}`')",
    ],
    "a%in%%custom op%": [
        "name:a",
        "operator:in",
        "operator:custom op",
    ],
    "A[T.a]": [
        "python:A[T.a]",
    ],
    "A(T.a)": [
        "python:A(T.a)",
    ],
    "A(T.a)[b](c)": [
        "python:A(T.a)[b](c)",
    ],
    "A(T.a)[b](c)a": ["python:A(T.a)[b](c)", "name:a"],
    "f('a)b')": ["python:f('a)b')"],
    "C(a, levels=['u(', 'v'])": ["python:C(a, levels=['u(', 'v'])"],
    'C(a, levels=["u)", "v"])': ['python:C(a, levels=["u)", "v"])'],
    "{ {'a': 1} }": ["python: {'a': 1} "],
    r'f("a\"b)c")': [r'python:f("a\"b)c")'],
    "f({1: 2})": ["python:f({1: 2})"],
    r"""f({"key": [{"nested": 'value ( [ { ) ] }', "escaped": "quote: \" ( [ { ) ] }"}]})""": [
        r"""python:f({"key": [{"nested": 'value ( [ { ) ] }', "escaped": "quote: \" ( [ { ) ] }"}]})"""
    ],
    "{{}}": ["python:{}"],
    "{}": [],
    "{}a": ["name:a"],
    "{} + a": ["operator:+", "name:a"],
    "``a": ["name:a"],
    "%%a": ["name:a"],
    r"f(a \)": [r"python:f(a \)"],
    'f("""a " ) b""")': ['python:f("""a " ) b""")'],
    "f('''a ' ) b''')": ["python:f('''a ' ) b''')"],
    'f("""""")': ['python:f("""""")'],
    r'f("""a\"""" )': [r'python:f("""a\"""" )'],
    '"""a " b"""': ['value:"""a " b"""'],
    "`a'b` + `c\"d`": ["name:a'b", "operator:+", 'name:c"d'],
    "a %in's% b": ["name:a", "operator:in's", "name:b"],
    'a %in"s% b': ["name:a", 'operator:in"s', "name:b"],
}

TOKEN_ERRORS = {
    'a"hello"': [FormulaSyntaxError, "Unexpected character '\"' following token `a`."],
    "`a": [
        FormulaSyntaxError,
        "Formula ended before quote context was closed. Expected: `",
    ],
    "A[(T.a]": [
        FormulaSyntaxError,
        r"Unexpected closing delimiter '\]'; expected '\)'\.",
    ],
    "A([T.a)": [
        FormulaSyntaxError,
        r"Unexpected closing delimiter '\)'; expected '\]'\.",
    ],
    "f('a)b)": [
        FormulaSyntaxError,
        "Formula ended before quote context was closed. Expected: '",
    ],
    "f({1: 2)": [
        FormulaSyntaxError,
        r"Unexpected closing delimiter '\)'; expected '\}'\.",
    ],
    'f({"key": [1, 2})': [
        FormulaSyntaxError,
        r"Unexpected closing delimiter '\}'; expected '\]'\.",
    ],
    'f("""unclosed)': [
        FormulaSyntaxError,
        'Formula ended before quote context was closed. Expected: """',
    ],
}


@pytest.mark.parametrize("formula,tokens", TOKEN_TESTS.items())
def test_tokenize(formula, tokens):
    assert [
        f"{token.kind.value}:{token.token}" for token in tokenize(formula)
    ] == tokens


@pytest.mark.parametrize("formula,exception_info", TOKEN_ERRORS.items())
def test_tokenize_exceptions(formula, exception_info):
    with pytest.raises(exception_info[0], match=exception_info[1]):
        list(tokenize(formula))


@pytest.mark.parametrize(
    "before,opener,after",
    [
        ("", "'", "value"),
        ("f", "(", "g(1)"),
        ("f([[1], ", "[", "2"),
        ("f(", '"""', "unclosed)"),
    ],
)
def test_tokenize_highlights_unclosed_opener(before, opener, after):
    with pytest.raises(FormulaSyntaxError) as exc_info:
        list(tokenize(before + opener + after))

    assert str(exc_info.value).endswith(
        f"\n\n{before}\u29db\x1b[1;31m{opener}\x1b[0m\u29da{after}"
    )


@pytest.mark.parametrize(
    "formula,expected_locs",
    [
        ("{} + a", [(3, 3), (5, 5)]),
        ("``a", [(2, 2)]),
        ("%%a", [(2, 2)]),
    ],
)
def test_tokenize_resets_source_loc_after_empty_delimited_token(formula, expected_locs):
    assert [token.source_loc for token in tokenize(formula)] == expected_locs


@pytest.mark.parametrize(
    "formula,expected_locs",
    [
        ("{} + a", [(3, 3), (5, 5)]),
        ("``a", [(2, 2)]),
        ("%%a", [(2, 2)]),
    ],
)
def test_tokenize_resets_source_loc_after_empty_delimited_token(formula, expected_locs):
    assert [token.source_loc for token in tokenize(formula)] == expected_locs


def test_tokenize_highlights_unexpected_closer():
    with pytest.raises(FormulaSyntaxError) as exc_info:
        list(tokenize("{)}"))

    assert str(exc_info.value) == (
        "Unexpected closing delimiter ')'; expected '}'.\n\n"
        "{\u29db\x1b[1;31m)\x1b[0m\u29da}"
    )
