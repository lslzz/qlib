"""Studio handler variants — Alpha158 plus manually promoted extras.

Does not mutate qlib.contrib.data.handler.Alpha158.
"""

from __future__ import annotations

from typing import Any

from qlib.contrib.data.handler import Alpha158
from qlib.contrib.data.loader import Alpha158DL

from app.services.production.factor_contract import validate_factor


class Alpha158Promoted(Alpha158):
    """Alpha158 features + approved extra expressions from factor promotion."""

    # Serializable drops "_" attributes; keep extras so a restored handler can rebuild its config.
    include_attr = ["_extra_features"]

    def __init__(self, *args: Any, extra_features: list[dict[str, Any]] | None = None, **kwargs: Any):
        # Must set before super().__init__ — get_feature_config() runs there.
        extras = list(extra_features or [])
        names = [str(e.get("name") or "").strip() for e in extras]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate extra feature names: {names}")
        base = set(Alpha158DL.get_feature_config(
            {"kbar": {}, "price": {"windows": [0], "feature": ["OPEN", "HIGH", "LOW", "VWAP"]}, "rolling": {}})[1])
        for name, e in zip(names, extras):
            if not name or name in base:
                raise ValueError(f"invalid extra feature name: {name!r}")
            validate_factor(str(e.get("expression") or ""))
        object.__setattr__(self, "_extra_features", extras)
        super().__init__(*args, **kwargs)

    def get_feature_config(self):
        conf = {
            "kbar": {},
            "price": {
                "windows": [0],
                "feature": ["OPEN", "HIGH", "LOW", "VWAP"],
            },
            "rolling": {},
        }
        fields, names = Alpha158DL.get_feature_config(conf)
        fields = list(fields)
        names = list(names)
        seen = set(names)
        for item in self._extra_features:
            name = str(item.get("name") or "").strip()
            expr = str(item.get("expression") or "").strip()
            if not name or not expr or name in seen:
                raise ValueError(f"invalid or duplicate extra feature: {name!r}")
            fields.append(expr)
            names.append(name)
            seen.add(name)
        return fields, names
