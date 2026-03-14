"""Security tests for the pipeline expression evaluator.

Verifies that the expression evaluator blocks all forms of code injection
and only allows safe comparisons, boolean logic, and variable references.
"""

from __future__ import annotations

import pytest


class TestExpressionSecurityBlocksImport:
    """Expression evaluator must block __import__ and import attempts."""

    def test_blocks_import_call(self) -> None:
        from forgeml.pipeline.expressions import ExpressionError, evaluate

        with pytest.raises(ExpressionError):
            evaluate("__import__('os').system('echo pwned')")

    def test_blocks_import_statement(self) -> None:
        from forgeml.pipeline.expressions import ExpressionError, evaluate

        with pytest.raises(ExpressionError):
            evaluate("import os")


class TestExpressionSecurityBlocksEval:
    """Expression evaluator must block eval() and exec()."""

    def test_blocks_eval(self) -> None:
        from forgeml.pipeline.expressions import ExpressionError, evaluate

        with pytest.raises(ExpressionError):
            evaluate("eval('1+1')")

    def test_blocks_exec(self) -> None:
        from forgeml.pipeline.expressions import ExpressionError, evaluate

        with pytest.raises(ExpressionError):
            evaluate("exec('import os')")

    def test_blocks_compile(self) -> None:
        from forgeml.pipeline.expressions import ExpressionError, evaluate

        with pytest.raises(ExpressionError):
            evaluate("compile('pass', '', 'exec')")


class TestExpressionSecurityBlocksOsSystem:
    """Expression evaluator must block os.system() and similar."""

    def test_blocks_os_system(self) -> None:
        from forgeml.pipeline.expressions import ExpressionError, evaluate

        with pytest.raises(ExpressionError):
            evaluate("__import__('os').system('rm -rf /')")

    def test_blocks_subprocess(self) -> None:
        from forgeml.pipeline.expressions import ExpressionError, evaluate

        with pytest.raises(ExpressionError):
            evaluate("__import__('subprocess').call(['ls'])")


class TestExpressionSecurityBlocksLambda:
    """Expression evaluator must block lambda, class, and def."""

    def test_blocks_lambda(self) -> None:
        from forgeml.pipeline.expressions import ExpressionError, evaluate

        with pytest.raises(ExpressionError):
            evaluate("(lambda: 42)()")

    def test_blocks_function_calls(self) -> None:
        from forgeml.pipeline.expressions import ExpressionError, evaluate

        with pytest.raises(ExpressionError):
            evaluate("print('hello')")

    def test_blocks_list_comprehension(self) -> None:
        from forgeml.pipeline.expressions import ExpressionError, evaluate

        with pytest.raises(ExpressionError):
            evaluate("[x for x in range(10)]")

    def test_blocks_dict_comprehension(self) -> None:
        from forgeml.pipeline.expressions import ExpressionError, evaluate

        with pytest.raises(ExpressionError):
            evaluate("{x: x for x in range(10)}")


class TestExpressionSecurityBlocksFileIO:
    """Expression evaluator must block file I/O operations."""

    def test_blocks_open(self) -> None:
        from forgeml.pipeline.expressions import ExpressionError, evaluate

        with pytest.raises(ExpressionError):
            evaluate("open('/etc/passwd').read()")

    def test_blocks_file_write(self) -> None:
        from forgeml.pipeline.expressions import ExpressionError, evaluate

        with pytest.raises(ExpressionError):
            evaluate("open('/tmp/hack', 'w').write('pwned')")


class TestExpressionSecurityBlocksNetworkAccess:
    """Expression evaluator must block network access attempts."""

    def test_blocks_urllib(self) -> None:
        from forgeml.pipeline.expressions import ExpressionError, evaluate

        with pytest.raises(ExpressionError):
            evaluate("__import__('urllib.request').urlopen('http://evil.com')")

    def test_blocks_socket(self) -> None:
        from forgeml.pipeline.expressions import ExpressionError, evaluate

        with pytest.raises(ExpressionError):
            evaluate("__import__('socket').socket()")


class TestExpressionSecurityBlocksAdvanced:
    """Expression evaluator must block advanced code injection techniques."""

    def test_blocks_getattr(self) -> None:
        from forgeml.pipeline.expressions import ExpressionError, evaluate

        with pytest.raises(ExpressionError):
            evaluate("getattr(__import__('os'), 'system')('ls')")

    def test_blocks_class_definition(self) -> None:
        from forgeml.pipeline.expressions import ExpressionError, evaluate

        with pytest.raises(ExpressionError):
            evaluate("class Evil: pass")

    def test_blocks_type_call(self) -> None:
        from forgeml.pipeline.expressions import ExpressionError, evaluate

        with pytest.raises(ExpressionError):
            evaluate("type('Evil', (), {})")

    def test_blocks_subscript(self) -> None:
        from forgeml.pipeline.expressions import ExpressionError, evaluate

        with pytest.raises(ExpressionError):
            evaluate("{}['key']")

    def test_blocks_starred(self) -> None:
        from forgeml.pipeline.expressions import ExpressionError, evaluate

        with pytest.raises(ExpressionError):
            evaluate("(*[1,2,3],)")

    def test_blocks_walrus(self) -> None:
        from forgeml.pipeline.expressions import ExpressionError, evaluate

        with pytest.raises(ExpressionError):
            evaluate("(x := 42)")

    def test_blocks_fstring(self) -> None:
        from forgeml.pipeline.expressions import ExpressionError, evaluate

        with pytest.raises(ExpressionError):
            evaluate("f'{__import__(\"os\")}'")

    def test_blocks_tuple_creation(self) -> None:
        from forgeml.pipeline.expressions import ExpressionError, evaluate

        with pytest.raises(ExpressionError):
            evaluate("(1, 2, 3)")

    def test_blocks_set_creation(self) -> None:
        from forgeml.pipeline.expressions import ExpressionError, evaluate

        with pytest.raises(ExpressionError):
            evaluate("{1, 2, 3}")

    def test_blocks_ternary_if(self) -> None:
        from forgeml.pipeline.expressions import ExpressionError, evaluate

        with pytest.raises(ExpressionError):
            evaluate("1 if True else 0")


class TestExpressionSecurityAllowsSafe:
    """Verify that safe operations still work after all the blocking."""

    def test_allows_integer_comparison(self) -> None:
        from forgeml.pipeline.expressions import evaluate

        assert evaluate("42 == 42") is True

    def test_allows_float_comparison(self) -> None:
        from forgeml.pipeline.expressions import evaluate

        assert evaluate("0.5 < 1.0") is True

    def test_allows_string_comparison(self) -> None:
        from forgeml.pipeline.expressions import evaluate

        assert evaluate("'completed' == 'completed'") is True

    def test_allows_boolean_and(self) -> None:
        from forgeml.pipeline.expressions import evaluate

        assert evaluate("True and True") is True

    def test_allows_boolean_or(self) -> None:
        from forgeml.pipeline.expressions import evaluate

        assert evaluate("False or True") is True

    def test_allows_not(self) -> None:
        from forgeml.pipeline.expressions import evaluate

        assert evaluate("not False") is True

    def test_allows_variable_dot_notation(self) -> None:
        from forgeml.pipeline.expressions import evaluate

        ctx = {"steps": {"train": {"exit_code": 0, "status": "completed"}}}
        assert evaluate("steps.train.exit_code == 0", ctx) is True
        assert evaluate("steps.train.status == 'completed'", ctx) is True

    def test_allows_combined_conditions(self) -> None:
        from forgeml.pipeline.expressions import evaluate

        ctx = {
            "steps": {
                "train": {"exit_code": 0},
                "eval": {"exit_code": 0},
            }
        }
        assert evaluate("steps.train.exit_code == 0 and steps.eval.exit_code == 0", ctx) is True

    def test_allows_none_comparison(self) -> None:
        from forgeml.pipeline.expressions import evaluate

        ctx = {"x": None}
        assert evaluate("x == None", ctx) is True

    def test_allows_parenthesized(self) -> None:
        from forgeml.pipeline.expressions import evaluate

        assert evaluate("(True and True) or False") is True
