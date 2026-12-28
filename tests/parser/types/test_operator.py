import pytest

from formulaic.parser.types import Operator


class TestOperator:
    def test_attributes(self):
        op1 = Operator("~", arity=2, precedence=100)
        assert op1.associativity == Operator.Associativity.NONE
        assert op1.fixity == Operator.Fixity.INFIX

        op2 = Operator(
            "+", arity=2, precedence=100, associativity="left", fixity="infix"
        )
        assert op2.associativity == Operator.Associativity.LEFT
        assert op2.fixity == Operator.Fixity.INFIX

        op3 = Operator(".", fixity="nullary")
        assert op3.fixity == Operator.Fixity.NULLARY
        assert op3.arity == 0
        assert op3.precedence == 0

        op4 = Operator("+")
        assert op4.fixity == Operator.Fixity.INFIX
        assert op4.arity == 2
        assert op4.precedence == 0

    def test_validation(self):
        with pytest.raises(
            ValueError, match="Nullary operators must have an arity of 0"
        ):
            Operator(".", arity=1, fixity="nullary")

        for fixity in ("infix", "prefix", "postfix"):
            with pytest.raises(ValueError, match="must have a positive arity"):
                Operator(".", arity=0, precedence=100, fixity=fixity)

        with pytest.raises(ValueError, match="Infix operators must have an arity of 2"):
            Operator("+", arity=1, precedence=100, fixity="infix")

        for fixity in ("prefix", "postfix"):
            with pytest.raises(
                ValueError, match=f"`arity` must be specified for {fixity} operators"
            ):
                Operator("!", fixity=fixity)

    def test_accepts_context(self):
        from formulaic.parser.types import Token

        mul = Operator("*", arity=2, precedence=200)
        infix_tilde = Operator(
            "~",
            arity=2,
            precedence=-100,
            fixity="infix",
            accepts_context=lambda ctx: len(ctx) == 0,
        )
        prefix_tilde = Operator(
            "~",
            arity=1,
            precedence=-100,
            fixity="prefix",
            accepts_context=lambda ctx: len(ctx) == 0,
        )
        assert infix_tilde.accepts_context([mul])
        assert not infix_tilde.accepts_context([mul, Token("(")])
        assert not prefix_tilde.accepts_context([mul])

    def test_to_terms(self):
        assert Operator(
            "+", arity=2, precedence=100, to_terms=lambda *args: args
        ).to_terms("a", "b", "c") == (
            "a",
            "b",
            "c",
        )

        with pytest.raises(RuntimeError):
            Operator("+", arity=2, precedence=100).to_terms()

    def test_repr(self):
        assert repr(Operator("op", arity=2, precedence=100)) == "op"
