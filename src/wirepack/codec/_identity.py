"""Shared row-identity, key normalization, and re-hydration diagnostic context."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal

from wirepack.types import IdField, RehydrationError

Key = tuple[str, ...]


def norm_id_fields(id_field: IdField | None) -> Key | None:
    """Validate and normalize an ID field or composite ID field sequence."""
    if id_field is None:
        return None
    if isinstance(id_field, str):
        if not id_field:
            raise ValueError("id_field must not be an empty string")
        return (id_field,)
    fields: list[str] = []
    seen: set[str] = set()
    for part in id_field:
        if not isinstance(part, str) or not part:
            raise ValueError("Composite id_field entries must be non-empty strings")
        if part in seen:
            raise ValueError(f"Duplicate key in composite id_field: {part!r}")
        seen.add(part)
        fields.append(part)
    if not fields:
        raise ValueError("Composite id_field sequence must not be empty")
    return tuple(fields)


def identity_str(value: object) -> str:
    """Canonicalize scalar identity values for matching without mutating stored data."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, Decimal):
        if not value.is_finite():
            return ""
        if value == 0:
            return "0"
        return format(value.normalize(), "f")
    if isinstance(value, str):
        if value.isascii() and value.isdigit():
            return str(int(value))
        return value
    if value is None or isinstance(value, (dict, list, tuple, set)):
        return ""
    return str(value)


def row_key(row: Mapping[str, object], fields: Key) -> Key | None:
    """Compute a canonical composite key tuple for a mapping, or None if unmatchable."""
    if not isinstance(row, Mapping) or not fields:
        return None
    parts: list[str] = []
    for f in fields:
        if f not in row:
            return None
        val = row[f]
        if val is None or isinstance(val, (dict, list, tuple, set)):
            return None
        if isinstance(val, Decimal) and not val.is_finite():
            return None
        parts.append(identity_str(val))
    return tuple(parts)


def index_rows(rows: Sequence[object], fields: Key) -> tuple[dict[Key, int], set[Key]]:
    """Index rows by unique composite key without ever overwriting duplicates.

    Returns ``(unique_index, duplicate_keys)``.
    """
    unique: dict[Key, int] = {}
    duplicates: set[Key] = set()
    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            continue
        k = row_key(row, fields)
        if k is None or k in duplicates:
            continue
        if k in unique:
            del unique[k]
            duplicates.add(k)
        else:
            unique[k] = idx
    return unique, duplicates


@dataclass
class _RehydrateCtx:
    """Tracks repairs, dropped keys, and fail-open problems during re-hydration."""

    strict: bool = False
    problems: list[str] = field(default_factory=list)
    repairs: list[str] = field(default_factory=list)
    dropped_keys: list[str] = field(default_factory=list)

    def problem(self, code: str, detail: str) -> None:
        if self.strict:
            raise RehydrationError(f"[{code}] {detail}")
        self.problems.append(f"{code}: {detail}")

    def repair(self, code: str, detail: str) -> None:
        self.repairs.append(f"{code}: {detail}")

    def drop_key(self, key: str) -> None:
        if key not in self.dropped_keys:
            self.dropped_keys.append(key)
