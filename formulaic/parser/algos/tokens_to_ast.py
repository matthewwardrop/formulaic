from collections import namedtuple
from collections.abc import Iterable

from ..types import ASTNode, Operator, OperatorResolver, Token
from ..utils import exc_for_missing_operator, exc_for_token

OrderedOperator = namedtuple("OrderedOperator", ("operator", "token", "index"))
CONTEXT_OPENERS = {"(", "["}
CONTEXT_CLOSERS = {
    ")": "(",
    "]": "[",
}


def tokens_to_ast(
    tokens: Iterable[Token], operator_resolver: OperatorResolver
) -> None | Token | ASTNode:
    """
    Convert a iterable of `Token` instances into an abstract syntax tree.

    This implementation is intentionally as simple and abstract as possible, and
    makes few assumptions about the form of the operators that will be present
    in the token sequence. Instead, it relies on the `OperatorResolver` instance
    to evaluate based on the context which operator should be invoked to handle
    surrounding tokens based on their arity/etc. This means that changes to the
    formula syntax (such as the addition of new operators) should not require
    any changes to this abstract syntax tree generator.

    The algorithm employed here is a slightly enriched [Shunting Yard
    Algorithm](https://en.wikipedia.org/wiki/Shunting-yard_algorithm), where we
    have added additional support for operator arities, fixities,
    associativities, etc.

    Args:
        tokens: The tokens for which an abstract syntax tree should be
            generated.
        operator_resolver: The `OperatorResolver` instance to be used to lookup
            operators (only the `.resolve()` method is used).

    Returns:
        The generated abstract syntax tree as a nested `ASTNode` instance.
    """
    output_queue: list[Token | ASTNode] = []
    operator_stack: list[OrderedOperator] = []
    disabled_operators: set[Token] = set()

    def operator_span(ordered_operator: OrderedOperator) -> tuple[int, int]:
        """
        Compute the slice of `output_queue` that an operator would consume if
        applied.
        """
        operator, _, index = ordered_operator
        match operator.fixity:
            case Operator.Fixity.INFIX:
                return index - 1, index + 1
            case Operator.Fixity.PREFIX:
                return index, index + operator.arity
            case Operator.Fixity.POSTFIX:
                return index - operator.arity, index
            case Operator.Fixity.NULLARY:
                return index, index
            case _:  # pragma: no cover
                raise ValueError(f"Unsupported fixity: {operator.fixity!r}")

    def should_pop_operator(top: OrderedOperator, operator: Operator) -> bool:
        """
        Return whether the stacked operator `top` should be reduced before
        applying the incoming `operator` based on precedence and associativity.

        This implements the precedence and associativity rules of the Shunting
        Yard algorithm, and ensures that operator evaluation never crosses
        grouping context boundaries like `()` or `[]`.
        """
        return top.token.kind is not Token.Kind.CONTEXT and (
            top.operator.precedence > operator.precedence
            or top.operator.precedence == operator.precedence
            and operator.associativity is Operator.Associativity.LEFT
        )

    def simulate_reduction(operator: Operator) -> tuple[int, int] | None:
        """
        Simulate popping higher/equal precedence operators without mutating
        `operator_stack` or `output_queue`, returning `(operator_reduction_count,
        available_left_args)` or `None` if a stacked operator lacks enough
        arguments to be reduced.

        This simulation is done because overloaded symbols (such as `+` and `-`)
        are tried across multiple candidates (e.g., infix before prefix).
        Dry-running reductions prevents an invalid candidate (like infix `-` in
        `a * -x`, where `*` is still waiting for its right-hand operand) from
        corrupting parser state before falling through to the next candidate.
        """
        operator_reduction_count = 0
        sim_queue_len = len(output_queue)

        while operator_reduction_count < len(operator_stack):
            top = operator_stack[-1 - operator_reduction_count]
            if not should_pop_operator(top, operator):
                break
            min_index, max_index = operator_span(top)
            if min_index < 0 or max_index > sim_queue_len:
                return None
            sim_queue_len -= max_index - min_index - 1
            operator_reduction_count += 1

        remaining_index = (
            operator_stack[-1 - operator_reduction_count].index
            if operator_reduction_count < len(operator_stack)
            else 0
        )
        return operator_reduction_count, sim_queue_len - remaining_index

    def reduce_operator(ordered_operator: OrderedOperator) -> None:
        """
        Reduce `ordered_operator` in place, replacing its arguments in
        `output_queue` with a single `ASTNode`.

        Centralizes argument-bounds validation and queue mutation across all
        reduction points (precedence popping, eager postfix/nullary reduction,
        closing context markers, and end-of-input stack draining).
        """
        operator, token, _ = ordered_operator
        min_index, max_index = operator_span(ordered_operator)

        if min_index < 0 or max_index > len(output_queue):
            raise exc_for_token(
                token,
                f"Operator `{token.token}` has insufficient arguments and/or is misplaced.",
            )

        output_queue[min_index:max_index] = [
            ASTNode(operator, output_queue[min_index:max_index])
        ]

    def accept_operator(
        operator: Operator, token: Token, operator_reduction_count: int
    ) -> None:
        """
        Accept a validated operator candidate by reducing
        `operator_reduction_count` stacked operators, then either reducing
        `operator` immediately (for postfix and nullary operators) or pushing
        it onto `operator_stack`.

        Postfix and nullary operators take no right-hand arguments, so reducing
        them eagerly keeps `operator_stack` limited to context markers and
        operators waiting on right-hand arguments, and ensures subsequent
        higher-precedence operators can immediately consume their result.
        """
        for _ in range(operator_reduction_count):
            reduce_operator(operator_stack.pop())

        ordered = OrderedOperator(operator, token, len(output_queue))
        if operator.fixity in (Operator.Fixity.POSTFIX, Operator.Fixity.NULLARY):
            reduce_operator(ordered)
        else:
            operator_stack.append(ordered)

    for token in tokens:
        if token.kind is token.Kind.CONTEXT:
            if token.token in CONTEXT_OPENERS:
                operator_stack.append(OrderedOperator(token, token, len(output_queue)))
            elif token.token in CONTEXT_CLOSERS:
                starting_token = CONTEXT_CLOSERS[token.token]
                while (
                    operator_stack
                    and operator_stack[-1].token.kind is not Token.Kind.CONTEXT
                ):
                    reduce_operator(operator_stack.pop())
                if operator_stack and operator_stack[-1].token == starting_token:
                    operator_stack.pop()
                else:
                    raise exc_for_token(
                        token, "Could not find matching context marker."
                    )
            else:  # pragma: no cover
                raise exc_for_token(
                    token,
                    f"Context token `{token.token}` is unrecognized.",
                )
        elif token.kind is token.Kind.OPERATOR:
            for operator_token, operators in operator_resolver.resolve(token):
                reductions_before_missing_operator: int | None = None
                for operator in operators:
                    if not operator.accepts_context(
                        [s.operator for s in operator_stack]
                    ):
                        continue
                    if operator.disabled:
                        disabled_operators.add(operator_token)
                        continue

                    if operator.fixity in (
                        Operator.Fixity.PREFIX,
                        Operator.Fixity.NULLARY,
                    ):
                        operator_reduction_count = 0
                    else:
                        sim = simulate_reduction(operator)
                        if sim is None:
                            continue
                        operator_reduction_count, available_left_args = sim
                        if operator.fixity is Operator.Fixity.INFIX:
                            if available_left_args != 1:
                                # Remember how many pending operators to reduce
                                # if no candidate matches and we report the
                                # adjacent unjoined operands on the left.
                                if (
                                    available_left_args > 1
                                    and reductions_before_missing_operator is None
                                ):
                                    reductions_before_missing_operator = (
                                        operator_reduction_count
                                    )
                                continue
                        elif available_left_args < operator.arity:
                            continue

                    accept_operator(operator, token, operator_reduction_count)
                    break
                else:
                    if operator_token in disabled_operators:
                        raise exc_for_token(
                            token,
                            f"Operator `{operator_token}` is at least partially disabled by parser configuration, and/or is incorrectly used.",
                        )
                    if reductions_before_missing_operator is not None:
                        for _ in range(reductions_before_missing_operator):
                            reduce_operator(operator_stack.pop())
                        start = operator_stack[-1].index if operator_stack else 0
                        raise exc_for_missing_operator(
                            output_queue[start],
                            output_queue[start + 1],
                        )
                    raise exc_for_token(
                        token, f"Operator `{operator_token}` is incorrectly used."
                    )
        else:
            output_queue.append(token)

    while operator_stack:
        if operator_stack[-1].token.kind is Token.Kind.CONTEXT:
            raise exc_for_token(
                operator_stack[-1].token, "Could not find matching context marker."
            )
        reduce_operator(operator_stack.pop())

    if output_queue:
        if len(output_queue) > 1:
            raise exc_for_missing_operator(
                output_queue[0],
                output_queue[1],
                extra=(
                    "This may be due to the following operators being at least "
                    f"partially disabled by parser configuration: {disabled_operators}."
                    if disabled_operators
                    else None
                ),
            )
        return output_queue[0]

    return None
