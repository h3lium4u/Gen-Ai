"""Input/output codecs and schema inspection for wirepack."""

from __future__ import annotations

from wirepack.codec.input import (
    decode_tabular,
    encode_tabular,
    parse_json,
    serialize_json,
    shape_input,
    strip_wire_clutter,
)
from wirepack.codec.output import (
    OutputKeyMap,
    RehydrateResult,
    build_key_map,
    build_output_instruction,
    compact_keys,
    expand_keys,
    rehydrate,
    rehydrate_detailed,
)
from wirepack.codec.schema import (
    ColumnSpec,
    ShapeAnalysis,
    collect_field_contracts,
    extract_fields_from_csn,
    extract_fields_from_json_schema,
    extract_fields_from_sample,
    inspect_shape,
)

__all__ = [
    "ColumnSpec",
    "OutputKeyMap",
    "RehydrateResult",
    "ShapeAnalysis",
    "build_key_map",
    "build_output_instruction",
    "collect_field_contracts",
    "compact_keys",
    "decode_tabular",
    "encode_tabular",
    "expand_keys",
    "extract_fields_from_csn",
    "extract_fields_from_json_schema",
    "extract_fields_from_sample",
    "inspect_shape",
    "parse_json",
    "rehydrate",
    "rehydrate_detailed",
    "serialize_json",
    "shape_input",
    "strip_wire_clutter",
]
