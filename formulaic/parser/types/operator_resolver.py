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
        """
        if token.token in self.operator_table:
            yield self._resolve(token, token.token)
            return

        symbol = self._translate_symbol(token.token)

        if symbol in self.operator_table:
            yield self._resolve(token, symbol)
            return

        for sym in self._split_symbol(symbol):
            yield self._resolve(token, sym)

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

    def _translate_symbol(self, symbol: str) -> str:
        """
        Translate or simplify a compound operator symbol before resolving or
        splitting it into individual operators. Subclasses can override this
        hook to collapse domain-specific operator sequences (e.g. consecutive
        `+` and `-` signs).
        """
        return symbol

    @cached_property
    def _operator_lengths(self) -> tuple[int, ...]:
        return tuple(sorted({len(op) for op in self.operator_table}, reverse=True))

    def _split_symbol(self, symbol: str) -> list[str]:
        """
        Split a compound operator symbol into individual operator symbols from
        `self.operator_table` using greedy longest-match scanning.
        """
        symbols: list[str] = []
        pos = 0
        symbol_len = len(symbol)
        operator_table = self.operator_table
        operator_lengths = self._operator_lengths
        while pos < symbol_len:
            remaining = symbol_len - pos
            for length in operator_lengths:
                if length <= remaining:
                    candidate = symbol[pos : pos + length]
                    if candidate in operator_table:
                        symbols.append(candidate)
                        pos += length
                        break
            else:
                symbols.append(symbol if pos == 0 else symbol[pos:])
                break
        return symbols

    # Cached properties derived from `operators` may not be pickleable, so let's drop them.
    def __getstate__(self) -> dict:
        return {
            k: v
            for k, v in self.__dict__.items()
            if k not in ("operator_table", "_operator_lengths")
        }
