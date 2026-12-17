"""Small literal expression language for ordered broadcast values (no eval)."""

import ast
import math
import re
from decimal import Decimal, InvalidOperation, ROUND_FLOOR

from .errors import ProviderConfigurationError

_LIMIT = 10000


def expand_broadcast_expression(expression):
    """Parse lists, range/linspace, round, and keyword zip into broadcast values."""
    def fail(message):
        raise ProviderConfigurationError(f'Invalid broadcast expression: {message}')

    def sequence(value):
        if not isinstance(value, list) or not 0 < len(value) <= _LIMIT:
            fail(f'expected a nonempty list of at most {_LIMIT} values')
        return value

    def integer(value):
        if type(value) is not int:
            fail('expected an integer')
        return value

    def number(value):
        if type(value) not in (int, float) or not math.isfinite(value):
            fail('expected a finite number')
        return value

    def parse(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return number(node.value)
        if isinstance(node, (ast.List, ast.Tuple)):
            return sequence([parse(item) for item in node.elts])
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = number(parse(node.operand))
            return -value if isinstance(node.op, ast.USub) else value
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            fail('only numeric literals, lists, range, linspace, round, and zip are supported')
        name = node.func.id
        if name == 'zip':
            if node.args or not node.keywords or any(item.arg is None for item in node.keywords):
                fail('zip requires named lists, e.g. zip(distance=[1,2], angle=[3,4])')
            columns = {}
            for item in node.keywords:
                if item.arg in columns:
                    fail(f'duplicate zip parameter {item.arg}')
                columns[item.arg] = sequence(parse(item.value))
            if len({len(column) for column in columns.values()}) != 1:
                fail('zip parameter lists must have equal lengths')
            return [dict(zip(columns, row)) for row in zip(*columns.values())]
        if node.keywords:
            fail(f'{name} accepts positional arguments only')
        args = [parse(arg) for arg in node.args]
        if name == 'range' and 1 <= len(args) <= 3:
            values = range(*(integer(arg) for arg in args))
            if not 0 < len(values) <= _LIMIT:
                fail('range must be nonempty and within the size limit')
            return list(values)
        if name == 'linspace' and len(args) == 3:
            start, stop, count = number(args[0]), number(args[1]), integer(args[2])
            if not 1 <= count <= _LIMIT:
                fail('linspace count is outside the size limit')
            if count == 1:
                return [start]
            values = [number(start + (stop-start)*i/(count-1)) for i in range(count)]
            values[-1] = stop
            return values
        if name == 'round' and len(args) == 2:
            digits = integer(args[1])
            if not -15 <= digits <= 15:
                fail('round digits must be between -15 and 15')
            return [round(number(value), digits) for value in sequence(args[0])]
        fail(f'unsupported function or arguments: {name}')

    try:
        if len(expression) > 65536:
            fail('expression is too long')
        # Match the existing numeric group-expression convention: whitespace
        # separated values and start:stop:step ranges, inclusive when reachable.
        if re.fullmatch(r"[0-9eE.+:\-\s]+", expression):
            values = []
            for token in expression.split():
                parts = [Decimal(part) for part in token.split(":")]
                if not all(part.is_finite() for part in parts):
                    fail("expected finite numeric values")
                if len(parts) == 1:
                    values.append(number(float(parts[0])))
                elif len(parts) == 3:
                    start, stop, step = parts
                    if step == 0 or (stop-start)/step < 0:
                        fail("range step must point toward its endpoint and be nonzero")
                    count = int(((stop-start)/step).to_integral_value(rounding=ROUND_FLOOR)) + 1
                    if not 0 < count <= _LIMIT - len(values):
                        fail("numeric range is outside the size limit")
                    values.extend(number(float(start + step*i)) for i in range(count))
                else:
                    fail("numeric ranges use start:stop:step")
                if len(values) > _LIMIT:
                    fail("numeric list is outside the size limit")
            return sequence(values)
        tree = ast.parse(expression, mode='eval')
        if sum(1 for _ in ast.walk(tree)) > 5000:
            fail('expression is too complex')
        return sequence(parse(tree.body))
    except ProviderConfigurationError:
        raise
    except (SyntaxError, ValueError, TypeError, OverflowError, RecursionError, InvalidOperation) as error:
        fail(str(error))
