from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

from .ordered_set import OrderedSet

if TYPE_CHECKING:
    from .factor import Factor  # pragma: no cover


class Term:
    """
    Represents a "term" of a formula.

    A "term" is a product of "factors" (represented by `Factor`) instances, and
    a formula is made up of a sum of terms.

    `Term` instances hash by their canonical (sorted-factor) string
    representation (e.g. `"a:x"` or ``"`a:b`:x"``). Equality with another
    `Term` is independent of factor order, while equality with a `str` matches
    either the term's string representation as-is or its canonical
    (sorted-factor) representation.

    Attributes:
        factors: The set of factors to be multiplied to form the term.
        origin: If this `Term` has been derived from another `Term`, for example
            in subformulae, a reference to the original term.
    """

    def __init__(self, factors: Iterable[Factor], origin: Term | None = None):
        self.factors = tuple(dict.fromkeys(factors))
        self.origin = origin
        self._repr = ":".join(repr(factor) for factor in self.factors)
        self._factor_key = tuple(repr(factor) for factor in sorted(self.factors))
        self._canonical_repr = ":".join(self._factor_key)
        self._hash = hash(self._canonical_repr)

    @property
    def degree(self) -> int:
        """
        The degree of the `Term`. Literal factors do not contribute to the degree.
        """
        return len(
            tuple(f for f in self.factors if f.eval_method != f.eval_method.LITERAL)
        )

    # Transforms and comparisons

    def __mul__(self, other: Any) -> Term:
        if isinstance(other, Term):
            return Term([*self.factors, *other.factors])
        return NotImplemented

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, Term):
            return self._factor_key == other._factor_key
        if isinstance(other, str):
            return other == self._repr or other == self._canonical_repr
        return NotImplemented

    def __lt__(self, other: Any) -> bool:
        if isinstance(other, Term):
            if self.degree == other.degree:
                return sorted(self.factors) < sorted(other.factors)
            if self.degree < other.degree:
                return True
            return False
        return NotImplemented

    def to_terms(self, *, context: Mapping[str, Any] | None = None) -> OrderedSet[Term]:
        """
        Convert this `Term` instance into set of `Term`s.
        """
        return OrderedSet((self,))

    def __repr__(self) -> str:
        return self._repr
