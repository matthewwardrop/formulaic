import pickle
import re
from io import BytesIO
from xml.etree.ElementInclude import include

import pytest

from formulaic.errors import FormulaParsingError, FormulaSyntaxError
from formulaic.parser import DefaultFormulaParser, DefaultOperatorResolver
from formulaic.parser.types import Token
from formulaic.parser.types.term import Term
from formulaic.utils.layered_mapping import LayeredMapping
from formulaic.utils.structured import Structured

FORMULA_TO_TOKENS = {
    "": ["1"],
    " ": ["1"],
    " \n": ["1"],
    # Test insertion of '1 + '
    "1": ["1", "+", "1"],
    "a": ["1", "+", "a"],
    "a ~ b": ["a", "~", "1", "+", "b"],
    "a ~": ["a", "~", "1"],
    "~ 1 + a": ["~", "1", "+", "1", "+", "a"],
    # Test translation of '0'
    "0": ["1", "-", "1"],
    "0 ~": ["~", "1"],
}

FORMULA_TO_TERMS = {
    "": ["1"],
    "a": ["1", "a"],
    "a + b": ["1", "a", "b"],
    "b + a": ["1", "b", "a"],
    # Interpretation of set differences
    "a - 1": ["a"],
    "a + 0": ["a"],
    "a + b - a": ["1", "b"],
    # Contexts
    "(a + b) - a": ["1", "b"],
    "(a - a) + b": ["1", "b"],
    "a + (b - a)": ["1", "a", "b"],
    "[a + b] - a": ["1", "b"],
    "(b - a) + a": ["1", "b", "a"],
    # Check that "0" -> "-1" substitution works as expected
    "+0": [],
    "(+0)": ["1"],
    "0 + 0": [],
    "0 + 0 + 1": ["1"],
    "0 + 0 + 1 + 0": [],
    "0 - 0": ["1"],
    "0 ~ 0": {"lhs": [], "rhs": []},
    "+0 ~ +0": {"lhs": [], "rhs": []},
    "a ~ +0": {"lhs": ["a"], "rhs": []},
    "a ~ -0": {"lhs": ["a"], "rhs": ["1"]},
    # Formula separators
    "~ a + b": ["1", "a", "b"],
    "a ~ b + c": {"lhs": ["a"], "rhs": ["1", "b", "c"]},
    "a ~ (b + c)": {"lhs": ["a"], "rhs": ["1", "b", "c"]},
    # Formula parts
    "a | b": (["1", "a"], ["1", "b"]),
    "a | b | c": (["1", "a"], ["1", "b"], ["1", "c"]),
    "a | b ~ c | d": {
        "lhs": (["a"], ["b"]),
        "rhs": (["1", "c"], ["1", "d"]),
    },
    # Formula stages
    "[ a ~ b ]": {"root": ["1", "a_hat"], "deps": ({"lhs": ["a"], "rhs": ["1", "b"]},)},
    "y ~ [ a ~ b ]": {
        "lhs": ["y"],
        "rhs": {"root": ["1", "a_hat"], "deps": ({"lhs": ["a"], "rhs": ["1", "b"]},)},
    },
    "[ a ~ [ b ~ c ] ]": {
        "root": ["1", "a_hat"],
        "deps": (
            {
                "lhs": ["a"],
                "rhs": {
                    "root": ["1", "b_hat"],
                    "deps": ({"lhs": ["b"], "rhs": ["1", "c"]},),
                },
            },
        ),
    },
    "y ~ [ a ~ [ b ~ c ] + [d ~ e] ]": {
        "lhs": ["y"],
        "rhs": {
            "root": ["1", "a_hat"],
            "deps": (
                {
                    "lhs": ["a"],
                    "rhs": {
                        "root": ["1", "b_hat", "d_hat"],
                        "deps": (
                            {"lhs": ["b"], "rhs": ["1", "c"]},
                            {"lhs": ["d"], "rhs": ["1", "e"]},
                        ),
                    },
                },
            ),
        },
    },
    "y ~ [ a:b ~ c + d ]": {
        "lhs": ["y"],
        "rhs": {
            "root": ["1", "`a:b_hat`"],
            "deps": ({"lhs": ["a:b"], "rhs": ["1", "c", "d"]},),
        },
    },
    # Products
    "a:b": ["1", "a:b"],
    "b:a + a:b": ["1", "b:a"],
    "a * b": ["1", "a", "b", "a:b"],
    "(a+b):(c+d)": ["1", "a:c", "a:d", "b:c", "b:d"],
    "(c+d):(a+b)": ["1", "c:a", "c:b", "d:a", "d:b"],
    "(a+b)**2": ["1", "a", "a:b", "b"],
    "(a+b)^2": ["1", "a", "a:b", "b"],
    "(a + x) ** 2": ["1", "a", "a:x", "x"],
    "(a + x) ^ 2": ["1", "a", "a:x", "x"],
    "(a+b)**3": ["1", "a", "a:b", "b"],
    "50:a": ["1", "50:a"],
    # Nested products
    "a/b": ["1", "a", "a:b"],
    "(b+a)/c": ["1", "b", "a", "b:a:c"],
    "a/(b+c)": ["1", "a", "a:b", "a:c"],
    "a/(b+c-b)": ["1", "a", "a:c"],
    "b %in% a": ["1", "a", "a:b"],
    "c %in% (a+b)": ["1", "a", "b", "a:b:c"],
    "(b+c) %in% a": ["1", "a", "a:b", "a:c"],
    "(b+c-b) %in% a": ["1", "a", "a:c"],
    # Unary operations
    "+1": ["1"],
    "-0": ["1"],
    "+x": ["1", "x"],
    "-x": ["1"],
    "1 + -x": ["1"],
    "a + -b": ["1", "a"],
    "a + (-b)": ["1", "a"],
    "a * -x": ["1", "a"],
    "a * +x": ["1", "a", "x", "a:x"],
    "a : -x": ["1"],
    "a * b + c": ["1", "a", "b", "a:b", "c"],
    "a * b - c": ["1", "a", "b", "a:b"],
    "a * -b * c": ["1", "a", "c", "a:c"],
    "a * 0 * c": ["1", "a", "c", "a:c"],
    "a / +b * c": ["1", "a", "a:b", "c", "a:c", "a:b:c"],
    "x / -2 * b": ["1", "x", "b", "x:b"],
    "a * 0": ["1", "a"],
    "a : 0": ["1"],
    "a * -[b ~ c]": {
        "root": ["1", "a"],
        "deps": ({"lhs": ["b"], "rhs": ["1", "c"]},),
    },
    "-c : [a ~ b]": {
        "root": ["1"],
        "deps": ({"lhs": ["a"], "rhs": ["1", "b"]},),
    },
    # Quoting
    "`a|b~c*d`": ["1", "a|b~c*d"],
    "{a | b | c}": ["1", "a | b | c"],
    "f('a)b')": ["1", "f('a)b')"],
    "C(a, levels=['u(', 'v'])": ["1", "C(a, levels=['u(', 'v'])"],
    'C(a, levels=["u)", "v"])': ["1", "C(a, levels=['u)', 'v'])"],
    "{ {'a': 1} }": ["1", "{'a': 1}"],
    r'f("a\"b)c")': ["1", "f('a\"b)c')"],
    "f({1: 2})": ["1", "f({1: 2})"],
    "`~` + a": ["1", "~", "a"],
    # Wildcards
    ".": ["1", "a", "b", "c"],
    ".^2": ["1", "a", "a:b", "a:c", "b", "b:c", "c"],
    ".^2 - a:b": ["1", "a", "a:c", "b", "b:c", "c"],
    "a ~ .": {
        "lhs": ["a"],
        "rhs": ["1", "b", "c"],
    },
    "a + b + c ~ .": {
        "lhs": ["a", "b", "c"],
        "rhs": ["1"],
    },
    "`~` + .": ["1", "~", "a", "b", "c"],
    "a ~ + .": {"lhs": ["a"], "rhs": ["1", "b", "c"]},
    "a ~ -b + .": {"lhs": ["a"], "rhs": ["1", "b", "c"]},
    # Operator collapsing
    "a | --b ~ c": {"lhs": (["a"], ["b"]), "rhs": ["1", "c"]},
    "a | ---b ~ c": {"lhs": (["a"], []), "rhs": ["1", "c"]},
    "a | ++b ~ c": {"lhs": (["a"], ["b"]), "rhs": ["1", "c"]},
    "a | +-b ~ c": {"lhs": (["a"], []), "rhs": ["1", "c"]},
    "a ~ --b": {"lhs": ["a"], "rhs": ["1", "b"]},
    "a ~ ---b": {"lhs": ["a"], "rhs": ["1"]},
    "a + --b": ["1", "a", "b"],
    "a - --b": ["1", "a"],
}

FORMULA_TO_TERMS_NO_INTERCEPT = {
    # Operator collapsing
    "a ~ --b": {"lhs": ["a"], "rhs": ["b"]},
    "a ~ ---b": {"lhs": ["a"], "rhs": []},
    "a ~ ++b": {"lhs": ["a"], "rhs": ["b"]},
    "a ~ +-b": {"lhs": ["a"], "rhs": []},
    # Wildcards
    ".": ["a", "b", "c"],
    ".^2": ["a", "a:b", "a:c", "b", "b:c", "c"],
    "~ .": ["a", "b", "c"],
    "a ~ .": {"lhs": ["a"], "rhs": ["b", "c"]},
    "a + b ~ .": {"lhs": ["a", "b"], "rhs": ["c"]},
    "a + b + c ~ .": {"lhs": ["a", "b", "c"], "rhs": []},
    "a ~ + .": {"lhs": ["a"], "rhs": ["b", "c"]},
    "a ~ -b + .": {"lhs": ["a"], "rhs": ["b", "c"]},
    "a ~ --.": {"lhs": ["a"], "rhs": ["b", "c"]},
    "a ~ +b + .": {"lhs": ["a"], "rhs": ["b", "c"]},
}

PARSER = DefaultFormulaParser(feature_flags={"all"})
PARSER_NO_INTERCEPT = DefaultFormulaParser(
    include_intercept=False, feature_flags={"all"}
)
PARSER_CONTEXT = {"__formulaic_variables_available__": ["a", "b", "c"]}


class TestFormulaParser:
    # @pytest.mark.parametrize("formula,tokens", FORMULA_TO_TOKENS.items())
    # def test_get_tokens(self, formula, tokens):
    #     assert PARSER.get_tokens(formula) == tokens

    @pytest.mark.parametrize("formula,terms", FORMULA_TO_TERMS.items())
    def test_to_terms(self, formula, terms):
        generated_terms: Structured[list[Term]] = PARSER.get_terms(
            formula, context=PARSER_CONTEXT
        )
        if generated_terms._has_keys:
            comp = generated_terms._map(list)._to_dict()
        elif generated_terms._has_root and isinstance(generated_terms.root, tuple):
            comp = tuple([str(term) for term in group] for group in generated_terms)
        else:
            comp = [str(term) for term in generated_terms]
        assert comp == terms

    @pytest.mark.parametrize("formula,terms", FORMULA_TO_TERMS_NO_INTERCEPT.items())
    def test_to_terms_no_intercept(self, formula, terms):
        generated_terms: Structured[list[Term]] = PARSER_NO_INTERCEPT.get_terms(
            formula, context=PARSER_CONTEXT
        )
        if generated_terms._has_keys:
            comp = generated_terms._map(list)._to_dict()
        elif generated_terms._has_root and isinstance(generated_terms.root, tuple):
            comp = tuple([str(term) for term in group] for group in generated_terms)
        else:
            comp = [str(term) for term in generated_terms]
        assert comp == terms

    def test_invalid_formula_separation(self):
        with pytest.raises(FormulaParsingError):
            PARSER.get_terms("a ~ b ~ c")

        assert list(PARSER.get_tokens("a | ~ b")) == ["a", "|", "~", "1", "+", "b"]
        with pytest.raises(FormulaSyntaxError):
            PARSER.get_terms("a | ~ b")

    def test_invalid_part_separation(self):
        with pytest.raises(FormulaParsingError):
            PARSER.get_terms("(a | b)")

    @pytest.mark.parametrize(
        "formula",
        [
            "a**b",
            "a**(b+c)",
            "(a + x) ** (-1)",
            "(a + x) ** -1",
            "(a + x) ** (2 + y)",
            "(a + x) ** 0",
            "(a + x) ** (0)",
            "(a + x) ** 00",
            "(a + x) ** 02",
            "(a + x) ** 1.5",
            "(a + x) ** 1e2",
            "(a + x) ** '2'",
            "(a + x) ** True",
            "(a + x) ** False",
            "(a + x) ** (b:c)",
            "(a + x) ^ (-1)",
            "(a + x) ^ 0",
            "(a + x) ^ (2 + y)",
        ],
    )
    def test_invalid_power(self, formula):
        with pytest.raises(
            FormulaSyntaxError,
            match=r"The right-hand argument of `\*\*` must be a positive integer.",
        ):
            PARSER.get_terms(formula)

    def test_empty_formula(self):
        assert PARSER_NO_INTERCEPT.get_terms("") == Structured([])

    def test_unary_on_structured(self):
        terms = PARSER_NO_INTERCEPT.get_terms("-[b ~ c]")
        assert terms._map(list)._to_dict() == {
            "root": [],
            "deps": ({"lhs": ["b"], "rhs": ["c"]},),
        }

    def test_long_formula(self):
        names = {f"x{i}" for i in range(1000)}
        expr = "+".join(names)

        # Test recursion handling in string representation of ASTNode
        assert "..." in repr(PARSER.get_ast(expr))

        terms = PARSER_NO_INTERCEPT.get_terms(expr)
        assert {str(term) for term in terms} == names

    def test_invalid_literals(self):
        with pytest.raises(
            FormulaSyntaxError,
            match=re.escape(
                "Numeric literals other than `1` can only be used to scale other terms."
            ),
        ):
            PARSER.get_terms("50")
        with pytest.raises(
            FormulaSyntaxError,
            match=re.escape("String literals are not valid in formulae."),
        ):
            PARSER.get_terms("'asd'")
        with pytest.raises(
            FormulaSyntaxError,
            match=re.escape("Term already seen with a different numerical scaling."),
        ):
            PARSER.get_terms("1 * a")
        with pytest.raises(
            FormulaSyntaxError,
            match=re.escape(
                "Numeric literals other than `1` can only be used to scale other terms."
            ),
        ):
            PARSER.get_terms("50*a")
        with pytest.raises(
            FormulaSyntaxError,
            match=re.escape("String literals are not valid in formulae."),
        ):
            PARSER.get_terms("'asd':a")
        with pytest.raises(
            FormulaSyntaxError,
            match=re.escape("Term already seen with a different numerical scaling."),
        ):
            PARSER.get_terms("50:a + 100:a")

    def test_feature_flags(self):
        assert "lhs" in DefaultFormulaParser(feature_flags={"twosided"}).get_terms(
            "y ~ x"
        )
        with pytest.raises(
            FormulaSyntaxError,
            match=re.escape(
                "Missing operator between `y` and `1`. This may be due to the following operators being at least partially disabled by parser configuration: {~}."
            ),
        ):
            DefaultFormulaParser(feature_flags={}).get_terms("y ~ x")

        assert (
            len(
                DefaultFormulaParser()
                .set_feature_flags({"multipart"})
                .get_terms("x | y")
            )
            == 2
        )
        with pytest.raises(
            FormulaSyntaxError,
            match=re.escape(
                "Operator `|` is at least partially disabled by parser configuration, and/or is incorrectly used."
            ),
        ):
            DefaultFormulaParser().set_feature_flags({}).get_terms("x | y")

    @pytest.mark.parametrize(
        "flags",
        [
            DefaultFormulaParser.FeatureFlags.ALL,
            DefaultFormulaParser.FeatureFlags.NONE,
            DefaultFormulaParser.FeatureFlags.TWOSIDED,
        ],
    )
    def test_pickleable_preserves_feature_flags(self, flags):
        parser = DefaultFormulaParser(feature_flags=flags)
        # Warm operator_table cache before pickling
        assert parser.operator_resolver.operator_table
        assert "operator_table" in parser.operator_resolver.__dict__

        unpickled = pickle.loads(pickle.dumps(parser))

        assert unpickled.feature_flags == flags
        assert unpickled.operator_resolver.feature_flags == flags
        assert "operator_table" not in unpickled.operator_resolver.__dict__

        if DefaultFormulaParser.FeatureFlags.TWOSIDED in flags:
            assert "lhs" in unpickled.get_terms("y ~ x")
        else:
            with pytest.raises(FormulaSyntaxError, match=r"disabled by parser"):
                unpickled.get_terms("y ~ x")

        if DefaultFormulaParser.FeatureFlags.MULTIPART in flags:
            assert len(unpickled.get_terms("x | y")) == 2
        else:
            with pytest.raises(FormulaSyntaxError, match=r"disabled by parser"):
                unpickled.get_terms("x | y")

        if DefaultFormulaParser.FeatureFlags.MULTISTAGE in flags:
            terms = unpickled.get_terms("[a ~ b]")
            assert "deps" in terms
            assert len(terms.deps) == 1
        else:
            with pytest.raises(FormulaSyntaxError, match=r"disabled by parser"):
                unpickled.get_terms("[a ~ b]")

    def test_invalid_multistage_formula(self):
        with pytest.raises(
            NotImplementedError,
            match=re.escape(
                "Nested multistage formulas do not support structured lhs."
            ),
        ):
            DefaultFormulaParser(feature_flags={"all"}).get_terms("[[a ~ b] ~ c]")

    def test_alternative_wildcard_usage(self):
        PARSER.get_terms(
            ".", context=LayeredMapping({"a": 1, "b": 2}, name="data")
        ) == ["1", "a", "b"]

        with pytest.raises(
            FormulaParsingError,
            match=re.escape(
                "The `.` operator requires additional context about which "
            ),
        ):
            PARSER.get_terms(".")


class TestDefaultOperatorResolver:
    @pytest.fixture
    def resolver(self):
        return DefaultOperatorResolver()

    def test_resolve(self, resolver):
        resolved = list(resolver.resolve(Token("+++++")))
        assert len(resolved) == 1
        assert resolved[0][1][0].symbol == "+"
        assert resolved[0][1][0].arity == 2

        resolved = list(resolver.resolve(Token("+++-+")))
        assert len(resolved) == 1
        assert resolved[0][1][0].symbol == "-"
        assert resolved[0][1][0].arity == 2

        resolved = list(resolver.resolve(Token("*+++-+")))
        assert len(resolved) == 2
        assert resolved[0][1][0].symbol == "*"
        assert resolved[0][1][0].arity == 2
        assert resolved[1][1][0].symbol == "-"
        assert resolved[1][1][0].arity == 2
        assert resolved[1][1][1].symbol == "-"
        assert resolved[1][1][1].arity == 1

    @pytest.mark.parametrize(
        "token,expected_symbols",
        [
            ("*--", ["*", "+"]),
            ("*---", ["*", "-"]),
            (":--", [":", "+"]),
            (":---", [":", "-"]),
            ("~--", ["~", "+"]),
            ("~---", ["~", "-"]),
            ("+-~", ["-", "~"]),
            ("++~", ["+", "~"]),
            ("+++-+~", ["-", "~"]),
            ("++*---~++", ["+", "*", "-", "~", "+"]),
        ],
    )
    def test_collapsing_operators(self, resolver, token, expected_symbols):
        resolved = list(resolver.resolve(Token(token)))
        assert [ops[0].symbol for _, ops in resolved] == expected_symbols

    def test_pickleable(self, resolver):
        o = BytesIO()
        pickle.dump(resolver, o)
        o.seek(0)
        resolver = pickle.load(o)
        assert "operator_table" not in resolver.__dict__
        assert resolver.operator_table

    @pytest.mark.parametrize(
        "flags",
        [
            DefaultFormulaParser.FeatureFlags.ALL,
            DefaultFormulaParser.FeatureFlags.NONE,
            DefaultFormulaParser.FeatureFlags.TWOSIDED,
        ],
    )
    def test_pickleable_preserves_feature_flags(self, flags):
        resolver = DefaultOperatorResolver(feature_flags=flags)
        assert resolver.operator_table
        assert "operator_table" in resolver.__dict__

        unpickled = pickle.loads(pickle.dumps(resolver))

        assert "operator_table" not in unpickled.__dict__
        assert unpickled.feature_flags == flags
        assert unpickled.operator_table

    def test_feature_flags(self):
        resolver = DefaultOperatorResolver(feature_flags=set())
        tbl = resolver.operator_table
        new_tbl = resolver.set_feature_flags({"twosided"}).operator_table

        assert tbl is not new_tbl
        assert len([o for o in tbl["~"] if o.disabled]) > len(
            [o for o in new_tbl["~"] if o.disabled]
        )
