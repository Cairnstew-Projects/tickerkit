"""Schema value coercion and JSON round-tripping.

Kept separate from :mod:`tickerkit.models` so the dataclass schema and the serialisation
rules each have one unit to own. Public names are re-exported from ``models`` for
compatibility.
"""

from __future__ import annotations

import math
import types
from collections.abc import Buffer, Sequence
from dataclasses import fields, is_dataclass
from datetime import UTC, datetime
from enum import Enum
from typing import (
    Any,
    SupportsFloat,
    SupportsIndex,
    Union,
    cast,
    get_args,
    get_origin,
    get_type_hints,
)


def utcnow() -> datetime:
    """Timezone-aware current UTC time."""
    return datetime.now(UTC)


def as_utc(value: datetime) -> datetime:
    """Coerce a timestamp to timezone-aware UTC.

    Naive datetimes are *assumed* UTC, which is what every provider in this project
    documents; aware datetimes are converted.
    """
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def to_iso(value: datetime | None) -> str | None:
    """ISO-8601 rendering of an optional timestamp."""
    return as_utc(value).isoformat() if value is not None else None


def finite(value: object) -> float | None:
    """Coerce to ``float`` or ``None``, rejecting NaN/inf so it never reaches JSON."""
    if value is None or isinstance(value, bool):
        return None
    if not isinstance(value, (str, Buffer, SupportsFloat, SupportsIndex)):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return out if math.isfinite(out) else None


def jsonify(value: Any) -> Any:
    """Recursively convert a schema object into JSON-serialisable primitives."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, datetime):
        return to_iso(value)
    if is_dataclass(value) and not isinstance(value, type):
        # A class may define _json_hook to shape its own output (e.g. adding a derived
        # property). Classes without one are expanded field-by-field. TickerSnapshot
        # deliberately has no hook, so jsonify(self) cannot recurse through it.
        hook = getattr(value, "_json_hook", None)
        if callable(hook):
            return hook()
        return {f.name: jsonify(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        mapping = cast("dict[object, object]", value)
        return {str(k): jsonify(v) for k, v in mapping.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = cast("Sequence[object] | set[object] | frozenset[object]", value)
        return [jsonify(v) for v in items]
    return str(value)


def from_jsonified(value: Any, hint: Any) -> Any:
    """Rebuild a schema object from :func:`jsonify` output — its exact inverse.

    Generic over the frozen dataclasses in :mod:`tickerkit.models`: datetimes parse back
    from ISO, tuples/sets from lists, ``StrEnum`` members by value, ``Optional[X]``
    unwraps to ``X``, unknown dict keys are ignored (e.g. the derived ``mid`` a
    ``_json_hook`` adds), and missing keys simply fall back to the field's dataclass
    default.

    ``hint`` must be a *resolved* type (``get_type_hints`` output), not a string.
    """
    if value is None:
        return None
    if hint is Any or hint is object:
        return value
    hint = _unwrap_optional(hint)
    if hint is Any or hint is object:
        return value
    if hint is str:
        if not isinstance(value, str):
            raise TypeError(f"expected str, got {type(value).__name__}")
        return value
    if hint is bool:
        if not isinstance(value, bool):
            raise TypeError(f"expected bool, got {type(value).__name__}")
        return value
    if hint is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"expected int, got {type(value).__name__}")
        return value
    if hint is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"expected float, got {type(value).__name__}")
        try:
            number = float(value)
        except OverflowError as exc:
            raise ValueError("expected a finite float") from exc
        if not math.isfinite(number):
            raise ValueError("expected a finite float")
        return number
    if hint is bytes:
        if isinstance(value, bytes):
            return value
        if isinstance(value, str):
            return value.encode()
        raise TypeError(f"expected bytes, got {type(value).__name__}")
    if hint is datetime:
        if isinstance(value, datetime):
            return as_utc(value)
        if not isinstance(value, str):
            raise TypeError(f"expected ISO-8601 string, got {type(value).__name__}")
        return as_utc(datetime.fromisoformat(value))
    if isinstance(hint, type) and issubclass(hint, Enum):
        # StrEnum/IntEnum: serialize as the value, revive by value.
        try:
            return hint(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid {hint.__name__} value {value!r}") from exc
    origin = get_origin(hint)
    args = get_args(hint)
    if origin in (list, tuple, set, frozenset):
        if not isinstance(value, (list, tuple, set, frozenset)):
            raise TypeError(f"expected a sequence, got {type(value).__name__}")
        element = args[0] if args and args[0] is not ... else Any
        entries = cast("Sequence[Any]", value)
        items = [from_jsonified(v, element) for v in entries]
        if origin is list:
            return items
        if origin is tuple:
            return tuple(items)
        if origin is set:
            return set(items)
        return frozenset(items)
    if origin is dict:
        if not isinstance(value, dict):
            raise TypeError(f"expected an object, got {type(value).__name__}")
        value_hint = args[1] if len(args) > 1 else Any
        entries = cast("dict[Any, Any]", value)
        return {str(k): from_jsonified(v, value_hint) for k, v in entries.items()}
    if isinstance(hint, type) and is_dataclass(hint):
        if not isinstance(value, dict):
            raise TypeError(
                f"expected an object for {hint.__name__}, got {type(value).__name__}"
            )
        hints = get_type_hints(hint)
        kwargs = {
            f.name: from_jsonified(value[f.name], hints[f.name])
            for f in fields(hint)
            if f.name in value
        }
        return hint(**kwargs)
    return value


def _unwrap_optional(hint: Any) -> Any:
    """Pull the non-``None`` branch out of ``X | None`` (or ``Optional[X]``)."""
    origin = get_origin(hint)
    if origin is not types.UnionType and origin is not Union:
        return hint
    args = [a for a in get_args(hint) if a is not type(None)]
    return args[0] if len(args) == 1 else hint


__all__ = [
    "as_utc",
    "finite",
    "from_jsonified",
    "jsonify",
    "to_iso",
    "utcnow",
]
