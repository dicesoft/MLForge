"""Safe expression evaluator for pipeline ``when`` conditions.

SECURITY: This module deliberately avoids ``eval()``, ``exec()``, and
``compile()`` built-ins.  It uses Python's ``ast`` module solely for
*parsing* the expression into a tree, then walks the AST manually to
evaluate only the allowed subset of operations.

Supported syntax
----------------
- Literals: integers, floats, strings, booleans (True/False), None
- Comparisons: ==, !=, <, >, <=, >=
- Boolean logic: and, or, not
- Variable references via dot notation: ``steps.train.exit_code``
- Parenthesised sub-expressions

Anything outside this subset (function calls, subscripts, lambda, import,
attribute assignment, etc.) raises ``ExpressionError``.
"""

from __future__ import annotations

import ast
from typing import Any

from forgeml.exceptions import PipelineError


class ExpressionError(PipelineError):
    """Raised when an expression is invalid or contains disallowed syntax."""


# AST node types that we allow.
_ALLOWED_NODES = frozenset(
    {
        ast.Expression,
        ast.BoolOp,
        ast.And,
        ast.Or,
        ast.UnaryOp,
        ast.Not,
        ast.Compare,
        ast.Eq,
        ast.NotEq,
        ast.Lt,
        ast.Gt,
        ast.LtE,
        ast.GtE,
        ast.Constant,
        ast.Name,
        ast.Attribute,
        ast.Load,  # context node inside Name/Attribute
    }
)


def _check_node(node: ast.AST) -> None:
    """Recursively verify every node is in the allowlist.

    Raises:
        ExpressionError: If a disallowed node type is encountered.
    """
    if type(node) not in _ALLOWED_NODES:
        raise ExpressionError(
            f"Disallowed expression syntax: {type(node).__name__}. "
            "Only comparisons, boolean logic, literals, and variable "
            "references are permitted."
        )
    for child in ast.iter_child_nodes(node):
        _check_node(child)


def _resolve_name(node: ast.AST, context: dict[str, Any]) -> Any:
    """Resolve a Name or Attribute node against the provided context.

    ``steps.train.exit_code`` is resolved by walking the context dict:
    ``context["steps"]["train"]["exit_code"]``
    """
    if isinstance(node, ast.Name):
        name = node.id
        if name == "True":
            return True
        if name == "False":
            return False
        if name == "None":
            return None
        if name not in context:
            raise ExpressionError(f"Undefined variable: '{name}'")
        return context[name]

    if isinstance(node, ast.Attribute):
        parent = _resolve_name(node.value, context)
        attr = node.attr
        if isinstance(parent, dict):
            if attr not in parent:
                raise ExpressionError(f"Undefined attribute: '{attr}' on {_node_repr(node.value)}")
            return parent[attr]
        raise ExpressionError(f"Cannot access attribute '{attr}' on non-dict value")

    raise ExpressionError(f"Cannot resolve: {type(node).__name__}")


def _node_repr(node: ast.AST) -> str:
    """Human-readable representation of an AST name/attribute chain."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_node_repr(node.value)}.{node.attr}"
    return "<expr>"


# Comparison operator dispatch
_CMP_OPS: dict[type, Any] = {
    ast.Eq: lambda a, b: a == b,
    ast.NotEq: lambda a, b: a != b,
    ast.Lt: lambda a, b: a < b,
    ast.Gt: lambda a, b: a > b,
    ast.LtE: lambda a, b: a <= b,
    ast.GtE: lambda a, b: a >= b,
}


def _eval_node(node: ast.AST, context: dict[str, Any]) -> Any:
    """Evaluate a single AST node against the context."""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, context)

    if isinstance(node, ast.Constant):
        return node.value

    if isinstance(node, (ast.Name, ast.Attribute)):
        return _resolve_name(node, context)

    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            return all(_eval_node(v, context) for v in node.values)
        if isinstance(node.op, ast.Or):
            return any(_eval_node(v, context) for v in node.values)

    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.Not):
            return not _eval_node(node.operand, context)

    if isinstance(node, ast.Compare):
        left = _eval_node(node.left, context)
        for op, comparator in zip(node.ops, node.comparators):
            right = _eval_node(comparator, context)
            op_fn = _CMP_OPS.get(type(op))
            if op_fn is None:
                raise ExpressionError(f"Unsupported comparison: {type(op).__name__}")
            if not op_fn(left, right):
                return False
            left = right
        return True

    raise ExpressionError(f"Unsupported expression node: {type(node).__name__}")


def evaluate(expression: str, context: dict[str, Any] | None = None) -> bool:
    """Evaluate a safe expression string and return a boolean result.

    Args:
        expression: The expression string to evaluate.
        context: Variable context dict.  Nested dicts support dot notation.

    Returns:
        Boolean result of the expression.

    Raises:
        ExpressionError: If the expression is invalid or contains
            disallowed syntax.
    """
    if context is None:
        context = {}

    expression = expression.strip()
    if not expression:
        raise ExpressionError("Empty expression.")

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ExpressionError(f"Invalid expression syntax: {exc}") from exc

    # Validate that only allowed node types are present
    _check_node(tree)

    result = _eval_node(tree, context)
    return bool(result)
