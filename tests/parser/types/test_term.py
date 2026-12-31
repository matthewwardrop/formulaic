import pytest

from formulaic.parser.types import Factor, Term
from formulaic.parser.types.ordered_set import OrderedSet


class TestTerm:
    @pytest.fixture
    def term1(self):
        return Term([Factor("c"), Factor("b")])

    @pytest.fixture
    def term2(self):
        return Term([Factor("c"), Factor("d")])

    @pytest.fixture
    def term3(self):
        return Term([Factor("a"), Factor("b"), Factor("c")])

    def test_mul(self, term1, term2):
        assert str(term1 * term2) == "c:b:d"

        with pytest.raises(TypeError):
            term1 * 1

    def test_hash(self, term1):
        assert hash(term1) == hash("b:c")

    def test_equality(self, term1, term2):
        assert term1 == term1
        assert term1 == Term([Factor("b"), Factor("c")])
        assert term1 == "b:c"
        assert term1 == "c:b"
        assert term1 != term2
        assert term1 != 1

    def test_equality_and_hash_with_colons(self):
        # Order-independent string equality holds for insertion and canonical
        # (sorted) order; hashing uses the canonical sorted representation.
        # Full hash equality with both "a:x" and "x:a" is mathematically impossible.
        t_interaction = Term([Factor("x"), Factor("a")])
        assert t_interaction == Term([Factor("a"), Factor("x")])
        assert t_interaction == "a:x"
        assert t_interaction == "x:a"
        assert hash(t_interaction) == hash("a:x")

        t_interaction_sorted = Term([Factor("a"), Factor("x")])
        assert t_interaction_sorted == "a:x"
        assert t_interaction_sorted != "x:a"
        assert hash(t_interaction_sorted) == hash("a:x")

        # 3-factor terms match their repr and canonical repr, not arbitrary permutations
        t_three = Term([Factor("c"), Factor("a"), Factor("b")])
        assert t_three == "c:a:b"
        assert t_three == "a:b:c"
        assert t_three != "b:c:a"
        assert hash(t_three) == hash("a:b:c")

        # Python expressions containing colons are not split
        for expr in ["x[0:3]", "{x[0:3]}", "f({'a': 1})", "f('a:b')"]:
            t = Term([Factor(expr, eval_method="python")])
            assert t == expr
            assert hash(t) == hash(expr)

        # Interaction involving a Python expression with a colon
        t_slice_inter = Term(
            [Factor("x[0:3]", eval_method="python"), Factor("a", eval_method="lookup")]
        )
        assert t_slice_inter == "a:x[0:3]"
        assert t_slice_inter == "x[0:3]:a"
        assert hash(t_slice_inter) == hash("a:x[0:3]")

        # Backticked lookup factor containing a colon
        t_bt = Term([Factor("a:b", eval_method="lookup")])
        assert t_bt == "`a:b`"
        assert t_bt != "a:b"
        assert hash(t_bt) == hash("`a:b`")
        assert t_bt != Term([Factor("a"), Factor("b")])

        t_bt_inter = Term(
            [Factor("x", eval_method="lookup"), Factor("a:b", eval_method="lookup")]
        )
        assert t_bt_inter == "`a:b`:x"
        assert t_bt_inter == "x:`a:b`"
        assert hash(t_bt_inter) == hash("`a:b`:x")

        t_bt_inter_sorted = Term(
            [Factor("a:b", eval_method="lookup"), Factor("x", eval_method="lookup")]
        )
        assert t_bt_inter_sorted == t_bt_inter
        assert t_bt_inter_sorted == "`a:b`:x"
        assert hash(t_bt_inter_sorted) == hash("`a:b`:x")

    def test_sort(self, term1, term2, term3):
        assert term1 < term2
        assert term2 < term3
        assert term1 < term3
        assert not (term3 < term1)

        with pytest.raises(TypeError):
            term1 < 1

    def test_repr(self, term1):
        assert repr(term1) == "c:b"

    def test_degree(self, term1, term3):
        assert term1.degree == 2
        assert term3.degree == 3
        assert Term([Factor("1", eval_method="literal")]).degree == 0
        assert Term([Factor("1", eval_method="literal"), Factor("x")]).degree == 1

    def test_to_terms(self, term1):
        assert term1.to_terms() == OrderedSet((term1,))
