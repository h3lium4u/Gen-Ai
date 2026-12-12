"""OData V2/V4 and compiled CAP CSN JSON helper utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from wirepack.codec.input import strip_wire_clutter
from wirepack.codec.schema import extract_fields_from_csn
from wirepack.types import PaginationInfo

_EDM_TYPE_MAP: dict[str, str] = {
    "cds.UUID": "Edm.Guid",
    "cds.String": "Edm.String",
    "cds.LargeString": "Edm.String",
    "cds.Boolean": "Edm.Boolean",
    "cds.Integer": "Edm.Int32",
    "cds.Integer64": "Edm.Int64",
    "cds.Decimal": "Edm.Decimal",
    "cds.Double": "Edm.Double",
    "cds.Date": "Edm.Date",
    "cds.Time": "Edm.TimeOfDay",
    "cds.DateTime": "Edm.DateTimeOffset",
    "cds.Timestamp": "Edm.DateTimeOffset",
}


def load_csn_file(path: str | Path) -> dict[str, Any]:
    """Load a compiled CAP CSN JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("CSN JSON root must be an object")
    return data


def inspect_csn_entity(
    csn_or_path: dict[str, Any] | str | Path,
    entity_name: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Extract fields and normalized Edm.* type hints from compiled CAP CSN JSON."""
    csn = (
        csn_or_path
        if isinstance(csn_or_path, dict)
        else load_csn_file(csn_or_path)
    )
    entities = extract_fields_from_csn(csn, entity_name=entity_name)
    enriched: dict[str, dict[str, Any]] = {}
    for ent_name, fields in entities.items():
        ent_out: dict[str, Any] = {}
        for fname, meta in fields.items():
            raw_type = str(meta.get("type", "cds.String"))
            ent_out[fname] = {
                **meta,
                "edm_type": _EDM_TYPE_MAP.get(raw_type, raw_type),
            }
        enriched[ent_name] = ent_out
    return enriched


def csn_to_focus_fields(
    csn_or_path: dict[str, Any] | str | Path,
    entity_name: str,
    *,
    include_associations: bool = False,
) -> list[str]:
    """Return sorted field names for a CAP CSN entity suitable for ``focus_fields``."""
    entities = inspect_csn_entity(csn_or_path, entity_name=entity_name)
    fields = entities.get(entity_name, {})
    selected: list[str] = []
    for fname, meta in fields.items():
        ftype = str(meta.get("type", ""))
        if not include_associations and ftype in ("cds.Association", "cds.Composition"):
            continue
        selected.append(fname)
    return sorted(selected)


def extract_odata_envelope(payload: Any) -> tuple[Any, PaginationInfo]:
    """Strip OData V2/V4 protocol wrappers and return business payload + pagination."""
    return strip_wire_clutter(payload)
