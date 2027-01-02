import keyword

import pytest

from formulaic.utils.code import sanitize_variable_name, sanitize_variable_names


def test_sanitize_variable_names():
    assert sanitize_variable_names("`1a`", {}, {}) == "_1a"
    assert sanitize_variable_names("`a b`", {}, {}) == "a_b"
    assert sanitize_variable_names("`z?!` + `z??`", {}, {}).startswith("z__  +  z___")


def test_sanitize_variable_names_keywords_and_empty():
    env: dict[str, object] = {"class": [1, 2, 3]}
    aliases: dict[str, str] = {}
    sanitized = sanitize_variable_names("`class`", env, aliases)
    assert sanitized.isidentifier()
    assert not keyword.iskeyword(sanitized)
    assert sanitized.startswith("class_")
    assert aliases == {sanitized: "class"}
    assert env[sanitized] == [1, 2, 3]

    env_for: dict[str, object] = {"for": 42}
    sanitized_for = sanitize_variable_name("for", env_for, reserved_names=())
    assert sanitized_for.isidentifier()
    assert not keyword.iskeyword(sanitized_for)
    assert sanitized_for.startswith("for_")
    assert env_for[sanitized_for] == 42

    with pytest.raises(ValueError, match="Variable name cannot be empty."):
        sanitize_variable_names("``", {}, {})

    with pytest.raises(ValueError, match="Variable name cannot be empty."):
        sanitize_variable_name("", {}, reserved_names=())

    env_log: dict[str, object] = {"class": 10}
    aliases_log: dict[str, str] = {}
    expr_log = sanitize_variable_names("log(`class`)", env_log, aliases_log)
    assert expr_log.startswith("log( class_")
    assert eval(expr_log, {"log": lambda v: v + 1}, env_log) == 11


def test_sanitize_variable_name_is_deterministic():
    # The same name must sanitize to the same alias on every call, since the
    # alias is part of stateful transform state keys.
    assert sanitize_variable_name("class", {"class": 1}, reserved_names=()) == "class_1"
    assert sanitize_variable_name("class", {"class": 2}, reserved_names=()) == "class_1"
    # Collisions with existing names get the next free numeric suffix.
    env = {"a_b": 1, "a-b": 2}
    assert sanitize_variable_name("a-b", env, reserved_names=()) == "a_b_1"
    env = {"a_b": 1, "a_b_1": 2, "a-b": 3}
    assert sanitize_variable_name("a-b", env, reserved_names=()) == "a_b_2"
