"""One admission check and identity for every factor expression.

Expressions are parsed into an AST and assembled from whitelisted qlib
operators; nothing is passed to ``eval`` until the rebuilt tree proves it only
reads past and current bars.
"""

from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

FIELDS = frozenset({"open", "high", "low", "close", "vwap", "volume", "amount", "factor", "change"})
UNARY = ("Abs", "Sign", "Log", "Not")
PAIR = ("Power", "Add", "Sub", "Mul", "Div", "Greater", "Less", "And", "Or", "Gt", "Ge", "Lt", "Le", "Eq", "Ne")
ROLLING = ("Ref", "Mean", "Sum", "Std", "Var", "Skew", "Kurt", "Max", "IdxMax", "Min", "IdxMin", "Med", "Mad",
           "Rank", "Count", "Delta", "Slope", "Rsquare", "Resi", "WMA", "EMA")
PAIR_ROLLING = ("Corr", "Cov")
MAX_LEN = 1000
MAX_WINDOW = 1000
_ARITY = {**{o: 1 for o in UNARY}, **{o: 2 for o in PAIR}, **{o: 2 for o in ROLLING},
          **{o: 3 for o in PAIR_ROLLING}, "Quantile": 3, "If": 3}
_ALLOWED_CHARS = re.compile(r"^[\w\s$.,+\-*/()<>&|]+$", re.A)
_BIN = {ast.Add: "Add", ast.Sub: "Sub", ast.Mult: "Mul", ast.Div: "Div", ast.Pow: "Power",
        ast.BitAnd: "And", ast.BitOr: "Or"}
_CMP = {ast.Gt: "Gt", ast.GtE: "Ge", ast.Lt: "Lt", ast.LtE: "Le"}


class FactorRejected(ValueError):
    pass


@dataclass(frozen=True)
class FactorSpec:
    expression: str
    canonical: str
    factor_id: str
    fields: tuple[str, ...]
    lookback: int

    def to_dict(self) -> dict[str, Any]:
        return {"factor_id": self.factor_id, "canonical": self.canonical, "fields": list(self.fields),
                "lookback": self.lookback}


class _Builder:
    def __init__(self):
        from qlib.data import ops
        from qlib.data.base import Expression, Feature

        self.ops, self.Expression, self.Feature = ops, Expression, Feature
        self.fields: set[str] = set()

    def expr(self, node: ast.AST):
        v = self.node(node)
        if not isinstance(v, self.Expression):
            raise FactorRejected("invalid_expression:expected_series")
        return v

    def number(self, node: ast.AST) -> float | int:
        v = self.node(node)
        if isinstance(v, self.Expression):
            raise FactorRejected("invalid_expression:expected_number")
        return v

    def window(self, op: str, node: ast.AST) -> float | int:
        n = self.number(node)
        if op in ("Ref", "Delta") and isinstance(n, (int, float)) and n < 0:
            raise FactorRejected("lookahead_ref_negative")
        if op == "EMA" and isinstance(n, float) and 0 < n < 1:
            return n
        if not isinstance(n, int) or not 1 <= n <= MAX_WINDOW:
            raise FactorRejected(f"invalid_window:{op}")
        return n

    def node(self, node: ast.AST):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.Name) and node.id.startswith("__f_"):
            f = node.id[4:]
            self.fields.add(f)
            return self.Feature(f)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = self.number(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            return self._pair(_BIN[type(node.op)], self.node(node.left), self.node(node.right))
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _CMP:
            return self._pair(_CMP[type(node.ops[0])], self.node(node.left), self.node(node.comparators[0]))
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else "?"
            if name not in _ARITY:
                raise FactorRejected(f"unknown_operator:{name}")
            if node.keywords or len(node.args) != _ARITY[name]:
                raise FactorRejected(f"bad_arguments:{name}")
            a, cls = node.args, getattr(self.ops, name)
            if name in UNARY:
                return cls(self.expr(a[0]))
            if name in PAIR:
                return self._pair(name, self.node(a[0]), self.node(a[1]))
            if name in ROLLING:
                return cls(self.expr(a[0]), self.window(name, a[1]))
            if name in PAIR_ROLLING:
                return cls(self.expr(a[0]), self.expr(a[1]), self.window(name, a[2]))
            if name == "Quantile":
                q = self.number(a[2])
                if not 0 <= q <= 1:
                    raise FactorRejected("bad_arguments:Quantile")
                return cls(self.expr(a[0]), self.window(name, a[1]), q)
            return cls(self.expr(a[0]), self.node(a[1]), self.node(a[2]))
        raise FactorRejected(f"unsupported_syntax:{type(node).__name__}")

    def _pair(self, name: str, left, right):
        if not isinstance(left, self.Expression) and not isinstance(right, self.Expression):
            raise FactorRejected(f"invalid_expression:{name}_of_constants")
        return getattr(self.ops, name)(left, right)


@lru_cache(maxsize=2048)
def validate_factor(expression: str) -> FactorSpec:
    expr = str(expression or "").strip()
    if not expr:
        raise FactorRejected("empty")
    if len(expr) > MAX_LEN or not _ALLOWED_CHARS.match(expr):
        raise FactorRejected("unsupported_syntax:characters")
    for f in re.findall(r"\$(\w+)", expr):
        if f not in FIELDS:
            raise FactorRejected(f"unknown_field:${f}")
    src = re.sub(r"\$(\w+)", r"__f_\1", expr.replace("\n", " "))
    if "$" in src or "__f_" in expr:
        raise FactorRejected("unsupported_syntax:field")
    try:
        tree = ast.parse(src.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError) as e:
        raise FactorRejected("unsupported_syntax:parse") from e
    b = _Builder()
    try:
        root = b.expr(tree.body)
    except FactorRejected:
        raise
    except Exception as e:
        raise FactorRejected(f"invalid_expression:{type(e).__name__}") from e
    left, right = root.get_extended_window_size()
    if right:
        raise FactorRejected("lookahead_ref_negative")
    canonical = str(root)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return FactorSpec(expr, canonical, f"f1-{digest}", tuple(sorted(b.fields)), int(left))


def factor_problem(expression: str) -> str | None:
    try:
        validate_factor(expression)
    except FactorRejected as e:
        return str(e)
    return None


def base_feature_exposure(fields: list[str]) -> dict[str, int]:
    """How many Alpha158 base features read each given field."""
    from qlib.contrib.data.loader import Alpha158DL

    exprs, _ = Alpha158DL.get_feature_config(
        {"kbar": {}, "price": {"windows": [0], "feature": ["OPEN", "HIGH", "LOW", "VWAP"]}, "rolling": {}})
    out = {}
    for f in fields:
        f = str(f).lstrip("$")
        n = sum(1 for e in exprs if f in re.findall(r"\$(\w+)", e))
        if n:
            out[f] = n
    return out
