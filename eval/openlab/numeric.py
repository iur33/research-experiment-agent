"""Bounded, one-dimensional expression interpreter. Never compiles submitted text."""

import ast

import numpy as np

OPS = {
    ast.Add: np.add,
    ast.Sub: np.subtract,
    ast.Mult: np.multiply,
    ast.Div: np.divide,
    ast.Gt: np.greater,
    ast.Lt: np.less,
    ast.GtE: np.greater_equal,
    ast.LtE: np.less_equal,
}
FN = {
    "mean": np.mean,
    "std": np.std,
    "max": np.max,
    "min": np.min,
    "sum": np.sum,
    "argmax": np.argmax,
    "argmin": np.argmin,
    "abs": np.abs,
    "median": np.median,
    "sqrt": np.sqrt,
}


def execute(code, arrays):
    if not 0 < len(code) <= 600:
        raise ValueError("length")
    tree = ast.parse(code)
    if sum(1 for _ in ast.walk(tree)) > 180:
        raise ValueError("nodes")
    env = dict(arrays)

    def val(n):
        if (
            isinstance(n, ast.Constant)
            and type(n.value) in (int, float)
            and abs(n.value) < 1e9
        ):
            return n.value
        if isinstance(n, ast.Name):
            return env[n.id]
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return np.negative(val(n.operand))
        if isinstance(n, ast.BinOp):
            return OPS[type(n.op)](val(n.left), val(n.right))
        if isinstance(n, ast.Compare) and len(n.ops) == 1:
            return OPS[type(n.ops[0])](val(n.left), val(n.comparators[0]))
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and len(n.args) == 1
            and not n.keywords
        ):
            return FN[n.func.id](val(n.args[0]))
        if isinstance(n, ast.Subscript):
            a = val(n.value)
            k = n.slice
            if isinstance(k, ast.Slice) and k.step is None:
                return a[
                    slice(
                        val(k.lower) if k.lower else None,
                        val(k.upper) if k.upper else None,
                    )
                ]
            i = val(k)
            if isinstance(i, (int, np.integer)) or (
                isinstance(i, np.ndarray) and i.dtype == bool
            ):
                return a[i]
        raise ValueError("unsupported")

    with np.errstate(all="raise"):
        for line in tree.body:
            if (
                not isinstance(line, ast.Assign)
                or len(line.targets) != 1
                or not isinstance(line.targets[0], ast.Name)
            ):
                raise ValueError("assignment")
            name = line.targets[0].id
            if name in arrays:
                raise ValueError("read only")
            if name == "out" and isinstance(line.value, (ast.List, ast.Tuple)):
                env[name] = np.array([float(val(x)) for x in line.value.elts])
            else:
                env[name] = val(line.value)
            arr = np.asarray(env[name])
            if arr.ndim > 1 or arr.size > 501 or not np.isfinite(arr).all():
                raise ValueError("range")
    out = np.atleast_1d(env["out"])
    if not 1 <= out.size <= 16:
        raise ValueError("output")
    return [round(float(v), 6) for v in out]
