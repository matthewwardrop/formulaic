# AST variable extraction
from __future__ import annotations

import ast
import inspect
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from enum import Enum
from typing import Any, NoReturn, cast

from formulaic.utils.code import sanitize_variable_names
from formulaic.utils.layered_mapping import LayeredMapping

_EVAL_ERRORS = (
    NameError,
    AttributeError,
    KeyError,
    ValueError,
    TypeError,
    ZeroDivisionError,
)


class _UnresolvableArgumentError(Exception):
    """Raised when a custom `get_required_variables` hook inspects an unresolvable argument."""


class _UnresolvableArgument:
    """Placeholder for arguments that cannot be resolved prior to materialization."""

    def _fail(self, *args: Any, **kwargs: Any) -> NoReturn:
        raise _UnresolvableArgumentError()

    __str__ = __repr__ = __format__ = __bool__ = __getattr__ = __getitem__ = (
        __iter__
    ) = __len__ = _fail


_UNRESOLVABLE = _UnresolvableArgument()


class Variable(str):
    class Role(str, Enum):
        VALUE = "value"
        CALLABLE = "callable"

    roles: set[Role]
    source: str | None

    def __new__(
        cls,
        name: str,
        *,
        roles: Iterable[str] | None = None,
        source: str | None = None,
    ) -> Variable:
        s = str.__new__(cls, str(name))
        s.roles = {cls.Role(role) for role in (roles or ())}
        s.source = source
        return s

    @classmethod
    def union(cls, *variable_sets: Iterable[Variable]) -> set[Variable]:
        variables: dict[Variable, Variable] = {}
        for variable_set in variable_sets:
            for variable in variable_set:
                if variable in variables:
                    variables[variable] = Variable(
                        str(variable),
                        roles=variable.roles | variables[variable].roles,
                        source=variable.source,
                    )
                else:
                    variables[variable] = variable
        return set(variables.values())

    @property
    def root(self) -> Variable:
        """
        Get a `Variable` instance corresponding to the underlying root/data
        variable (e.g. `a.fillna(0)` -> `a`).
        """
        if "." not in self:
            return self
        return Variable(
            self.split(".", 1)[0],
            roles=self.roles.difference({self.Role.CALLABLE}),
            source=self.source,
        )


def get_required_variables(
    expr: str | ast.AST,
    context: Mapping | None = None,
) -> set[Variable]:
    """
    Extract the variables that are required to evaluate the nominated Python
    expression.

    This is similar to `get_expression_variables`, but will first sanitize the
    expression as performed by `stateful_eval`, allowing it to extract variables
    from malformed expressions (e.g. those containing non-Pythonic syntax like
    `log(x)` or `x[1]`).

    Args:
        expr: The string or AST representing the python expression.
        context: The context from which variable values will be looked up.
    """
    env = LayeredMapping(context)
    aliases: dict[str, str] = {}
    if isinstance(expr, str):
        expr = sanitize_variable_names(expr, env, aliases)
    return get_expression_variables(expr, env, aliases)


def get_expression_variables(
    expr: str | ast.AST,
    context: Mapping | None = None,
    aliases: Mapping | None = None,
) -> set[Variable]:
    """
    Extract the variables that are used in the nominated Python expression.

    It is assumed that the expression is valid Python code. If this is not true,
    use `get_required_variables` instead, which will first sanitize the
    expression as performed by `stateful_eval`.

    Args:
        expr: The string or AST representing the python expression.
        context: The context from which variable values will be looked up.
        aliases: A mapping from variable name in the expression to the alias to
            assign to the variable (primarily useful when reverting a variable
            renaming performed during sanitization).
    """
    if isinstance(expr, str):
        expr = ast.parse(expr, mode="eval")
    variables = _get_ast_node_variables(expr, context or {}, aliases or {})

    if isinstance(context, LayeredMapping):
        out = set()
        for variable in variables:
            variable.source = context.get_layer_name_for_key(variable.split(".", 1)[0])
            out.add(variable)
        return out
    return set(variables)


def _get_ast_node_variables(
    node: ast.AST,
    env: Mapping,
    aliases: Mapping,
) -> list[Variable]:
    """
    Traverse an AST breadth-first to collect all referenced `Variable`
    instances (with `callable` or `value` roles).

    Delegates to custom `get_required_variables` hooks on stateful transforms
    and recurses into non-dotted call and attribute receivers (such as chained
    method calls or curried expressions).

    Args:
        node: The root AST node to inspect.
        env: The evaluation environment mapping names to values.
        aliases: Mapping from sanitized identifier names back to original names.

    Returns:
        A list of discovered `Variable` instances (possibly containing
        duplicates).
    """
    from .stateful_transforms import _get_stateful_transform

    variables: list[Variable] = []

    todo = deque([node])
    while todo:
        node = todo.popleft()
        func = _get_stateful_transform(node, env)
        if func is not None and callable(
            get_req_vars := getattr(func, "get_required_variables", None)
        ):
            # Allow stateful transforms to add further variables to the graph
            # by evaluating their `<func>.get_required_variables()` method, if
            # it exists. This allows stateful transforms that, e.g., parse
            # variables from strings to register their dependence on these
            # variables.
            variables.extend(
                _get_stateful_transform_required_variables(
                    cast(ast.Call, node), get_req_vars, env
                )
            )
        if isinstance(node, ast.Call):
            if parts := _get_dotted_name_parts(node.func):
                variables.append(
                    Variable(_resolve_dotted_name(parts, aliases), roles=["callable"])
                )
            else:
                todo.append(node.func)
            todo.extend(node.args)
            todo.extend(node.keywords)
        elif isinstance(node, (ast.Attribute, ast.Name)):
            if parts := _get_dotted_name_parts(node):
                variables.append(
                    Variable(_resolve_dotted_name(parts, aliases), roles=["value"])
                )
            elif isinstance(node, ast.Attribute):
                todo.append(node.value)
        else:
            todo.extend(ast.iter_child_nodes(node))

    return variables


def _get_stateful_transform_required_variables(
    call: ast.Call,
    get_req_vars: Callable[..., Iterable[Variable]],
    env: Mapping,
) -> list[Variable]:
    """
    Invoke a stateful transform's custom `get_required_variables` hook using
    arguments evaluated from `call`.

    Positional and keyword arguments (including `*args` and `**kwargs`
    unpacking) are evaluated via `_eval_hook_arg`. If `get_req_vars` accepts a
    `_context` parameter and none was explicitly supplied, `env` is injected.

    Args:
        call: The `ast.Call` node invoking the stateful transform.
        get_req_vars: The transform's custom `get_required_variables` callable.
        env: The evaluation environment mapping names to values.

    Returns:
        The collected `Variable` instances with any `_UNRESOLVABLE` entries
        filtered out, or an empty list if the hook inspects an unresolvable
        argument or raises an error in `_EVAL_ERRORS`.
    """
    args: list[Any] = []
    for arg in call.args:
        if isinstance(arg, ast.Starred):
            val = _eval_hook_arg(arg.value, env)
            if val is not _UNRESOLVABLE and isinstance(val, Iterable):
                args.extend(val)
        else:
            args.append(_eval_hook_arg(arg, env))

    kwargs: dict[str, Any] = {}
    for kw in call.keywords:
        val = _eval_hook_arg(kw.value, env)
        if kw.arg is None:
            if val is not _UNRESOLVABLE and isinstance(val, Mapping):
                kwargs.update(val)
        else:
            kwargs[kw.arg] = val

    if (
        "_context" in inspect.signature(get_req_vars).parameters
        and "_context" not in kwargs
    ):
        kwargs["_context"] = env

    try:
        return [v for v in get_req_vars(*args, **kwargs) if v is not _UNRESOLVABLE]
    except (_UnresolvableArgumentError, *_EVAL_ERRORS):
        return []


def _eval_hook_arg(node: ast.expr, env: Mapping) -> Any:
    """
    Evaluate an AST argument expression for a stateful transform's
    `get_required_variables` hook.

    Args:
        node: The argument expression AST node to evaluate.
        env: The evaluation environment mapping names to values.

    Returns:
        The evaluated argument value, or `_UNRESOLVABLE` if the expression
        contains any nested stateful transform calls (to avoid double
        evaluation or state mutation) or fails to evaluate with `_EVAL_ERRORS`.
    """
    from .stateful_transforms import _get_stateful_transform

    if any(_get_stateful_transform(n, env) is not None for n in ast.walk(node)):
        return _UNRESOLVABLE
    try:
        compiled = compile(ast.fix_missing_locations(ast.Expression(node)), "", "eval")
        return eval(compiled, {}, env)  # nosec
    except _EVAL_ERRORS:
        return _UNRESOLVABLE


def _resolve_dotted_name(parts: list[str], aliases: Mapping[str, str]) -> str:
    """
    Join dotted identifier parts and restore any sanitized alias.

    Checks `aliases` for the full dotted name first, then falls back to
    resolving an alias on the root identifier only.

    Args:
        parts: Ordered identifier parts produced by `_get_dotted_name_parts`.
        aliases: Mapping from sanitized identifier names back to original names.

    Returns:
        The resolved dotted variable name.
    """
    full = ".".join(parts)
    if full in aliases:
        return aliases[full]
    return ".".join([aliases.get(parts[0], parts[0]), *parts[1:]])


def _get_dotted_name_parts(node: ast.AST) -> list[str] | None:
    """
    Decompose a dotted attribute/name chain (e.g. `a.b.c`) into its identifier
    parts.

    Args:
        node: The AST node to inspect.

    Returns:
        The ordered list of identifier parts (e.g. `["a", "b", "c"]`), or
        `None` if `node` is not an `ast.Name` or `ast.Attribute` chain rooted
        at an `ast.Name`.
    """
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    parts.reverse()
    return parts
