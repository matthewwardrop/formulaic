import pickle
import re

import pytest

from formulaic.errors import FormulaParsingError, FormulaSyntaxError
from formulaic.parser import DefaultFormulaParser, DefaultOperatorResolver
from formulaic.parser.types import Operator, OperatorResolver, Token

OPERATOR_PLUS = Operator("+", arity=2, precedence=100, fixity="infix")
OPERATOR_UNARY_MINUS = Operator("-", arity=1, precedence=100, fixity="prefix")
OPERATOR_COLON = Operator(":", arity=1, precedence=100, fixity="postfix")
OPERATOR_COLON_2 = Operator(":", arity=2, precedence=100, fixity="infix")
OPERATOR_POWER = Operator("**", arity=2, precedence=500, fixity="infix")


class DummyOperatorResolver(OperatorResolver):
    @property
    def operators(self):
        return [
            OPERATOR_PLUS,
            OPERATOR_UNARY_MINUS,
            OPERATOR_COLON,
            OPERATOR_COLON_2,
            OPERATOR_POWER,
        ]


class TestOperatorResolver:
    @pytest.fixture
    def resolver(self):
        return DummyOperatorResolver()

    def test_resolve(self, resolver):
        assert list(resolver.resolve(Token("+")))[0][1][0] is OPERATOR_PLUS
        assert list(resolver.resolve(Token("-")))[0][1][0] is OPERATOR_UNARY_MINUS

        # Greedy longest-match splitting for compound operators
        resolved = list(resolver.resolve(Token("+-")))
        assert [ops[0] for _, ops in resolved] == [OPERATOR_PLUS, OPERATOR_UNARY_MINUS]

        resolved = list(resolver.resolve(Token("**-")))
        assert [ops[0] for _, ops in resolved] == [OPERATOR_POWER, OPERATOR_UNARY_MINUS]

        with pytest.raises(FormulaSyntaxError, match=re.escape("Unknown operator '&'")):
            list(resolver.resolve(Token("&")))
        with pytest.raises(
            FormulaSyntaxError, match=re.escape("Unknown operator '&&'")
        ):
            list(resolver.resolve(Token("&&")))
        with pytest.raises(FormulaSyntaxError, match=re.escape("Unknown operator '$'")):
            list(resolver.resolve(Token("+$")))

    def test_translate_operator_symbol(self):
        class TranslatingResolver(DummyOperatorResolver):
            def _translate_symbol(self, symbol: str) -> str:
                return symbol.replace("++", "+")

        resolved = list(TranslatingResolver().resolve(Token("++-")))
        assert [ops[0] for _, ops in resolved] == [OPERATOR_PLUS, OPERATOR_UNARY_MINUS]

    def test_operator_table_ordering(self):
        op_nullary = Operator("?", fixity="nullary")
        op_prefix_low = Operator("?", arity=1, precedence=-100, fixity="prefix")
        op_prefix_high = Operator("?", arity=1, precedence=400, fixity="prefix")
        op_postfix_1 = Operator("?", arity=1, precedence=50, fixity="postfix")
        op_postfix_2 = Operator("?", arity=2, precedence=50, fixity="postfix")
        op_infix = Operator("?", arity=2, precedence=10, fixity="infix")

        class OverloadedResolver(OperatorResolver):
            @property
            def operators(self):
                return [
                    op_nullary,
                    op_prefix_low,
                    op_prefix_high,
                    op_postfix_1,
                    op_postfix_2,
                    op_infix,
                ]

        assert OverloadedResolver().operator_table["?"] == [
            op_infix,
            op_postfix_2,
            op_postfix_1,
            op_prefix_high,
            op_prefix_low,
            op_nullary,
        ]

    def test_pickleable_drops_operator_table_and_preserves_state(self, resolver):
        resolver.custom_attr = "keep-me"
        assert resolver.operator_table
        assert resolver._operator_lengths
        assert "operator_table" in resolver.__dict__
        assert "_operator_lengths" in resolver.__dict__

        unpickled = pickle.loads(pickle.dumps(resolver))

        assert "operator_table" not in unpickled.__dict__
        assert "_operator_lengths" not in unpickled.__dict__
        assert unpickled.custom_attr == "keep-me"
        assert list(unpickled.resolve(Token("+")))[0][1][0].symbol == "+"
        assert [ops[0].symbol for _, ops in unpickled.resolve(Token("**-"))] == [
            "**",
            "-",
        ]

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
        assert resolver._operator_lengths
        assert "operator_table" in resolver.__dict__
        assert "_operator_lengths" in resolver.__dict__

        unpickled = pickle.loads(pickle.dumps(resolver))

        assert "operator_table" not in unpickled.__dict__
        assert "_operator_lengths" not in unpickled.__dict__
        assert unpickled.feature_flags == flags
        assert unpickled.operator_table
