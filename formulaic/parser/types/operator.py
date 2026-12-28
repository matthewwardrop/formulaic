from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from enum import Enum
from typing import Any

from .token import Token


class Operator:
    """
    Specification for how an operator in a formula string should behave.

    Once instantiated, it is not expected that an operator's configuration will
    change.

    Attributes:
        symbol: The operator for which the configuration applies.
        arity: The number of arguments that this operator consumes.
        precedence: How tightly this operator binds its arguments (the higher
            the number, the more tightly it binds). Operators with higher
            precedence will be evaluated first.
        associativity: One of 'left', 'right', or 'none'; indicating how
            operators of the same precedence should be evaluated in the absence
            of explicit grouping parentheses. If left associative, groups are
            formed from the left [e.g. a % b % c -> ((a % b) % c)]; and
            similarly for right.
        fixity: One of 'prefix', 'infix', 'postfix', or 'nullary'; indicating
            how the operator is positioned relative to its arguments. If
            'prefix', the operator comes before its arguments; if 'infix', the
            operator comes between its arguments (and there must be exactly two
            of them); if 'postfix', the operator comes after its arguments; and
            if 'nullary', the operator takes no arguments (arity must be 0).
        to_terms: A callable that maps the arguments pass to the operator to
            an iterable of `Term` instances.
        accepts_context: A callable that will receive a list of Operator and
            Token instances that describe the context in which the operator
            would be applied if this callable returns `True`.
        structural: Whether this operator adds structure to the terms sets, in
            which case `Structured._merge` will not be used in the
            `ASTNode.to_terms()`, and the termsets will be directly passed to
            `Operator.to_terms()`.
        disabled: Whether this operator is disabled and should not be used. This
            is useful for restricting the set of formula that can be parsed in
            certain contexts.
    """

    class Associativity(Enum):
        LEFT = "left"
        RIGHT = "right"
        NONE = "none"

    class Fixity(Enum):
        PREFIX = "prefix"
        INFIX = "infix"
        POSTFIX = "postfix"
        NULLARY = "nullary"

    def __init__(
        self,
        symbol: str,
        *,
        arity: int | None = None,
        precedence: float = 0,
        associativity: None | str | Associativity = Associativity.NONE,
        fixity: str | Fixity = Fixity.INFIX,
        to_terms: Callable[..., Any] | None = None,
        accepts_context: Callable[[list[Token | Operator]], bool] | None = None,
        structural: bool = False,
        disabled: bool = False,
    ):
        self.symbol = symbol
        self.fixity = Operator.Fixity(fixity)
        self.precedence = precedence
        self.associativity = Operator.Associativity(associativity or "none")
        self._to_terms = to_terms
        self._accepts_context = accepts_context
        self.structural = structural
        self.disabled = disabled

        if arity is None:
            match self.fixity:
                case Operator.Fixity.NULLARY:
                    arity = 0
                case Operator.Fixity.INFIX:
                    arity = 2
            if arity is None:
                raise ValueError(
                    f"`arity` must be specified for {self.fixity.value} operators."
                )

        self._validate_arity_for_fixity(arity, self.fixity)
        self.arity = arity

    @staticmethod
    def _validate_arity_for_fixity(arity: int, fixity: Operator.Fixity) -> None:
        if fixity is Operator.Fixity.NULLARY:
            if arity != 0:
                raise ValueError(
                    f"Nullary operators must have an arity of 0 (got: {arity})."
                )
        elif arity <= 0:
            raise ValueError(
                f"{fixity.value.capitalize()} operators must have a positive arity (got: {arity})."
            )
        elif fixity is Operator.Fixity.INFIX and arity != 2:
            raise ValueError(f"Infix operators must have an arity of 2 (got: {arity}).")

    def to_terms(self, *args: Any, context: Mapping[str, Any] | None = None) -> Any:
        if self._to_terms is None:
            raise RuntimeError(f"`to_terms` is not implemented for '{self.symbol}'.")
        if inspect.signature(self._to_terms).parameters.get("context"):
            return self._to_terms(*args, context=context or {})
        return self._to_terms(*args)

    def accepts_context(self, context: list[Token | Operator]) -> bool:
        if not self._accepts_context:
            return True
        if self.fixity in (Operator.Fixity.INFIX, Operator.Fixity.POSTFIX):
            # Strip trailing operators that will be reduced before this
            # operator takes effect (stopping at any context boundary).
            effective_context = list(context)
            while (
                effective_context
                and isinstance(effective_context[-1], Operator)
                and (
                    effective_context[-1].precedence > self.precedence
                    or effective_context[-1].precedence == self.precedence
                    and self.associativity is Operator.Associativity.LEFT
                )
            ):
                effective_context.pop()
            return self._accepts_context(effective_context)
        return self._accepts_context(context)

    def __repr__(self) -> str:
        return self.symbol
