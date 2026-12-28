import abc
from collections import defaultdict
from collections.abc import Generator, Iterable
from functools import cached_property

from ..utils import exc_for_token
from .operator import Operator
from .token import Token

FIXITY_PRIORITY = {
    Operator.Fixity.INFIX: 3,
    Operator.Fixity.POSTFIX: 2,
    Operator.Fixity.PREFIX: 1,
    Operator.Fixity.NULLARY: 0,
}


class OperatorResolver(metaclass=abc.ABCMeta):
    """
    Resolves which `Operator` instance should be used for a given operator
    `Token`.

    This class should be subclassed and have `.operators` and/or `.resolve()`
    overridden in order to achieve the desired formula algebra.

    Note: most users will probably be interested in extending/subclassing
    `DefaultOperatorResolver`, which implements the default formula operator
    logic. You should subclass this class directly only if you want to start
    from scratch.

    Attributes:
        operator_table: A cache of the mapping from operator symbol to
            `Operator` instances implementing it.
    """

    @property
    @abc.abstractmethod
    def operators(self) -> list[Operator]:
        """
        The `Operator` instance pool which can be matched to tokens by
        `.resolve()`.
        """

    @cached_property
    def operator_table(self) -> dict[str, list[Operator]]:
        operator_table = defaultdict(list)
        for operator in self.operators:
            operator_table[operator.symbol].append(operator)
        for symbol in operator_table:
            operator_table[symbol] = sorted(
                operator_table[symbol],
                key=lambda op: (FIXITY_PRIORITY[op.fixity], op.precedence, op.arity),
                reverse=True,
            )
        return operator_table

    def resolve(
        self, token: Token
    ) -> Generator[tuple[Token, Iterable[Operator]], None, None]:
        """
        Generate the sets of operator candidates that may be viable for the
        given token (which may include multiple adjacent operators concatenated
        together). Each item generated must be a tuple for the token associated
        with the operator, and an iterable of `Operator` instances which should
        be considered by the AST generator. These `Operator` instances *MUST* be
        sorted first by fixity (`infix`, `postfix`, `prefix`, `nullary`), and
        then in descending order of precedence and arity.

        Args:
            token: The operator `Token` instance for which `Operator`(s) should
                be resolved.
            max_prefix_arity: The number operator unclaimed tokens preceding the
                operator in the formula string.
            context: The current list of operators into which the operator to be
                resolved will be placed. This will be a list of `Operator`
                instances or tokens (tokens are return for grouping operators).
        """
        yield self._resolve(token, token.token)

    def _resolve(
        self,
        token: Token,
        symbol: str,
    ) -> tuple[Token, Iterable[Operator]]:
        """
        The default operator resolving logic.
        """
        if symbol not in self.operator_table:
            raise exc_for_token(token, f"Unknown operator '{symbol}'.")
        return token, self.operator_table[symbol]

    # The operator table cache may not be pickleable, so let's drop it.
    def __getstate__(self) -> dict:
        return {}
