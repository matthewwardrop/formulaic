import re
from collections.abc import Iterable
from re import Pattern
from typing import NamedTuple

from ..types import Token
from ..utils import exc_for_token

NUMERIC_LITERAL = re.compile(
    r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?P<exponent>[eE][+-]?[0-9]+)?"
)

QUOTE_STRING = "'\""
QUOTE_OPERATOR = "%"
QUOTE_NAME = "`"
QUOTE_PYTHON_CODE = "{"
QUOTE_PYTHON_AUTOUPGRADE = "(["
QUOTE_CONTEXT_CLOSERS = ")]"
QUOTE_STRIPPED_CLOSERS = "}`%"
QUOTE_PYTHON_NESTED = "([{`'\""
QUOTE_PYTHON_NESTING_ENDS = ")}]"
QUOTE_CLOSERS = {
    "(": ")",
    "[": "]",
    "{": "}",
    "`": "`",
    "'": "'",
    '"': '"',
    "%": "%",
}


class QuoteContext(NamedTuple):
    char: str
    closer: str
    opener_index: int


def tokenize(
    formula: str,
    word_chars: Pattern = re.compile(r"[\.\_\w]"),
    numeric_chars: Pattern = re.compile(r"[0-9\.]"),
    whitespace_chars: Pattern = re.compile(r"\s"),
) -> Iterable[Token]:
    """
    Convert a formula string into a generator of tokens.

    This tokenizer is intentionally very simple, and it makes no attempt to
    validate incoming tokens beyond ensuring that they are complete. The
    rationale for this is that changes like adding support for a new operator do
    not require changes to this tokenizer, and can instead be done entirely
    within the higher-level parser. This simplicity also lends itself to a direct
    functional implementation (rather than a class with methods), and so that is
    approach taken here.

    Tokens outputted will have one of five kinds:
      - context: a token used to scope terms into a given context (e.g. `(`).
      - operator: an operator to be applied to other surrounding tokens (will
            always consist of non-word characters).
      - name: a name of a feature/variable to be lifted from the model matrix
            context.
      - value: a literal value (string/number).
      - python: a code string to be evaluated.

    The basic logic of this tokenizer is to loop over each character in the
    formula string and:
      - ensure that portions quoted by one of : ', ", {}, %, and ` are correctly
        grouped into a token of the appropriate kind.
      - report mismatched closing delimiters in embedded Python code.
      - ignore unquoted whitespace
      - correctly distinguish uses of (, ), [, and ] as grouping operators vs.
        Python function calls or subscripts.
      - output each contiguous portion of the formula string that belongs to
        the same token type as a token. (e.g. sequential operators like '+-'
        will be output as a single operator token).

    Args:
        formula: The formula string to tokenize.
        word_chars: The regex pattern used to recognize "word" characters
            (basically non-operator characters).
        numeric_chars: The regex pattern used to recognize numeric characters.
        whitespace_chars: The regex pattern use to recognize (ignored)
            whitespace characters.

    Returns:
        A generator over the tokens found in the formula string.

    """
    quote_context: list[QuoteContext] = []
    take = 0

    token = Token(source=formula)

    for i, char in enumerate(formula):
        if take > 0:
            token.update(char, i)
            take -= 1
            continue
        if quote_context:
            quote_closer = quote_context[-1].closer
            quote_end_char = quote_closer[0]
            in_python_nesting = (
                token.kind is Token.Kind.PYTHON
                and quote_closer in QUOTE_PYTHON_NESTING_ENDS
            )
            if not in_python_nesting and char == "\\":
                token.update(char, i)
                take = 1
            elif char == quote_end_char and (
                len(quote_closer) == 1
                or formula[i : i + len(quote_closer)] == quote_closer
            ):
                quote_context.pop()
                if len(quote_closer) > 1:
                    take = len(quote_closer) - 1
                if quote_end_char in QUOTE_STRIPPED_CLOSERS:
                    # Delimiters of `{...}`, `...` and %...% are not part of
                    # the token text (unless nested inside another context).
                    if quote_context:
                        if token:
                            token.update(char, i)
                    else:
                        if token:
                            yield token
                        token = Token(source=formula)
                else:
                    token.update(char, i)
            else:
                if in_python_nesting:
                    if char in QUOTE_PYTHON_NESTED:
                        if char in QUOTE_STRING and formula[i : i + 3] == char * 3:
                            delim = char * 3
                            quote_context.append(QuoteContext(delim, delim, i))
                            take = 2
                        else:
                            quote_context.append(
                                QuoteContext(char, QUOTE_CLOSERS[char], i)
                            )
                    elif char in QUOTE_PYTHON_NESTING_ENDS:
                        raise exc_for_token(
                            Token(source=formula).update(char, i),
                            f"Unexpected closing delimiter {char!r}; expected {quote_closer!r}.",
                        )
                token.update(char, i)
            continue

        if char == QUOTE_OPERATOR:
            if token:
                yield token
            token = Token(source=formula, kind="operator", source_start=i)
            quote_context.append(QuoteContext(char, QUOTE_CLOSERS[char], i))
            continue
        if char == QUOTE_PYTHON_CODE:
            if token:
                yield token
            token = Token(source=formula, kind="python", source_start=i)
            quote_context.append(QuoteContext(char, QUOTE_CLOSERS[char], i))
            continue
        if char == QUOTE_NAME:
            if token:
                yield token
            token = Token(source=formula, kind="name", source_start=i)
            quote_context.append(QuoteContext(char, QUOTE_CLOSERS[char], i))
            continue
        if char in QUOTE_PYTHON_AUTOUPGRADE:
            if token.kind in (Token.Kind.NAME, Token.Kind.PYTHON):
                token.update(char, i, kind=Token.Kind.PYTHON)
                quote_context.append(QuoteContext(char, QUOTE_CLOSERS[char], i))
            else:
                if token:
                    yield token
                    token = Token(source=formula)
                yield Token(source=formula).update(char, i, kind="context")
            continue
        if char in QUOTE_CONTEXT_CLOSERS:
            if token:
                yield token
                token = Token(source=formula)
            yield Token(source=formula).update(char, i, kind="context")
            continue

        if whitespace_chars.match(char):
            if token and token.kind is not Token.Kind.OPERATOR:
                yield token
                token = Token(source=formula)
            continue

        if char in QUOTE_STRING:
            if token and token.kind is Token.Kind.OPERATOR:
                yield token
                token = Token(source=formula)
            if not token:
                token.update(char, i, kind="value")
                if formula[i : i + 3] == char * 3:  # Handle Python triple quotes
                    delim = char * 3
                    quote_context.append(QuoteContext(delim, delim, i))
                    take = 2
                else:
                    quote_context.append(QuoteContext(char, QUOTE_CLOSERS[char], i))
            else:
                raise exc_for_token(
                    Token(source=formula, source_start=i, source_end=i),
                    f"Unexpected character {repr(char)} following token `{token.token}`.",
                )
            continue  # pragma: no cover; workaround bug in coverage

        if word_chars.match(char):
            if token and token.kind in (Token.Kind.OPERATOR, Token.Kind.PYTHON):
                yield token
                token = Token(source=formula)
            if token.kind not in (
                None,
                Token.Kind.VALUE,
                Token.Kind.NAME,
            ):
                raise exc_for_token(  # pragma: no cover
                    Token(source=formula, source_start=i, source_end=i),
                    f"Unexpected token kind {token.kind} for character '{char}'.",
                )
            if (
                char in "eE"
                and token.kind is Token.Kind.VALUE
                and token.source_start is not None
                and (number := NUMERIC_LITERAL.match(formula, token.source_start))
                and number.start("exponent") == i
            ):
                end = number.end()
                if end == len(formula) or not word_chars.match(formula[end]):
                    token.update(char, i)
                    take = end - i - 1
                    continue
            if numeric_chars.match(char) and token.kind in (None, Token.Kind.VALUE):
                kind = "value"
            else:
                kind = "name"
            token.update(char, i, kind=kind)
            continue
        if token and token.kind is not Token.Kind.OPERATOR:
            yield token
            token = Token(source=formula)
        token.update(char, i, kind="operator")
    if quote_context:
        unclosed = quote_context[-1]
        raise exc_for_token(
            Token(
                unclosed.char,
                source=formula,
                source_start=unclosed.opener_index,
                source_end=unclosed.opener_index + len(unclosed.char) - 1,
            ),
            message=f"Formula ended before quote context was closed. Expected: {unclosed.closer}",
        )
    if token:
        yield token
