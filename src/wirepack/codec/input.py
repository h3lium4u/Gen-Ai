"""Adaptive type-safe input shaper, wire-clutter stripper, and round-trip verifier."""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

from wirepack.codec._identity import index_rows, norm_id_fields
from wirepack.codec.schema import (
    ColumnSpec,
    collect_field_contracts,
    inspect_shape,
)
from wirepack.types import (
    DEFAULT_MAX_VERIFY_BYTES,
    INT64_JS_MAX,
    FieldContract,
    IdField,
    OutputMode,
    PaginationInfo,
    ShapedPayload,
    ShapeKind,
    TriState,
)

TABLE_FORMAT_HINT = "@table: pipe rows, \\N=null, \\A=absent"
_DEFAULT_ERROR_ENVELOPE_KEYS = frozenset(
    {"return", "bapiret2", "error", "errors", "warnings", "messages"}
)

_ODATA_V2_DATE_RE = re.compile(r"^/Date\((-?\d+)([+-]\d{4})?\)/$")
_ISO_DURATION_RE = re.compile(
    r"^P(?=\d|T\d)(?:(\d+)Y)?(?:(\d+)M)?(?:(\d+)W)?(?:(\d+)D)?"
    r"(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?)?$"
)
_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=timezone.utc)

_ODATA_V2_DROP_KEYS = frozenset({"__metadata"})
_ODATA_V4_DROP_KEYS = frozenset(
    {
        "@odata.context",
        "@odata.metadataEtag",
        "@odata.type",
        "@odata.id",
        "@odata.editLink",
        "@odata.readLink",
        "@odata.associationLink",
        "@odata.navigationLink",
        "@odata.nextLink",
        "@odata.count",
    }
)
_REST_DROP_KEYS = frozenset({"_links"})


def parse_json(raw: str | bytes | bytearray) -> Any:
    """Parse JSON text/bytes using Decimal for floating-point numbers."""
    text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
    return json.loads(text, parse_float=Decimal)


def serialize_json(
    obj: Any,
    *,
    sort_keys: bool = False,
    protect_int64: bool = False,
) -> str:
    """Serialize Python structures to compact JSON preserving Decimal precision."""
    if obj is None:
        return "null"
    if isinstance(obj, bool):
        return "true" if obj else "false"
    if isinstance(obj, int):
        if protect_int64 and abs(obj) > INT64_JS_MAX:
            return json.dumps(str(obj), ensure_ascii=False)
        return str(obj)
    if isinstance(obj, Decimal):
        if not obj.is_finite():
            raise ValueError(f"Non-finite Decimal cannot be serialized to strict JSON: {obj!r}")
        return str(obj)
    if isinstance(obj, float):
        # Convert float safely via Decimal(str(obj)) if needed
        d = Decimal(str(obj))
        if not d.is_finite():
            raise ValueError(f"Non-finite float cannot be serialized to strict JSON: {obj!r}")
        return str(d)
    if isinstance(obj, str):
        return json.dumps(obj, ensure_ascii=False)
    if isinstance(obj, (list, tuple)):
        parts = [serialize_json(x, sort_keys=sort_keys, protect_int64=protect_int64) for x in obj]
        return "[" + ",".join(parts) + "]"
    if isinstance(obj, dict):
        items = list(obj.items())
        for k, _ in items:
            if not isinstance(k, str):
                raise TypeError(f"JSON object keys must be str, got {type(k).__name__}")
        if sort_keys:
            items.sort(key=lambda kv: kv[0])
        parts = [
            f"{json.dumps(k, ensure_ascii=False)}:"
            f"{serialize_json(v, sort_keys=sort_keys, protect_int64=protect_int64)}"
            for k, v in items
        ]
        return "{" + ",".join(parts) + "}"
    raise TypeError(f"Unsupported JSON type: {type(obj).__name__}")


def _parse_int_opt(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, str) and val.strip().lstrip("-").isdigit():
        return int(val.strip())
    return None


def _as_str_opt(val: Any) -> str | None:
    if isinstance(val, str) and val:
        return val
    return None


_CONVENTION_ITEMS_KEYS = frozenset(
    {"items", "results", "data", "records", "rows", "value", "entries", "content"}
)


def _compute_tristate(
    row_count: int | None,
    total: int | None,
    next_token: str | None,
    explicit_more: bool | None,
) -> TriState:
    if next_token is not None or explicit_more is True:
        return "true"
    if total is not None and row_count is not None:
        if row_count < total:
            return "true"
        if row_count == total:
            return "false"
        return "unknown"
    if explicit_more is False:
        return "false"
    return "unknown"


def _is_deferred_stub(val: Any) -> bool:
    return isinstance(val, dict) and "__deferred" in val and set(val.keys()) <= {
        "__deferred",
        "__metadata",
    }


def _strip_node(
    node: Any,
    *,
    keep_etag: bool,
    _seen: set[int] | None = None,
) -> Any:
    seen = _seen if _seen is not None else set()
    if isinstance(node, list):
        obj_id = id(node)
        if obj_id in seen:
            raise ValueError("Circular reference detected")
        seen.add(obj_id)
        try:
            return [_strip_node(item, keep_etag=keep_etag, _seen=seen) for item in node]
        finally:
            seen.remove(obj_id)
    if not isinstance(node, dict):
        return node

    obj_id = id(node)
    if obj_id in seen:
        raise ValueError("Circular reference detected")
    seen.add(obj_id)
    try:
        # Unwrap nested OData V2 expanded collection {"results": [...], ...}
        if (
            "results" in node
            and isinstance(node["results"], list)
            and set(node.keys()) <= {"results", "__count", "__next", "__metadata"}
        ):
            return _strip_node(node["results"], keep_etag=keep_etag, _seen=seen)

        cleaned: dict[str, Any] = {}
        for k, v in node.items():
            if not isinstance(k, str):
                cleaned[k] = _strip_node(v, keep_etag=keep_etag, _seen=seen)
                continue
            if k in _ODATA_V2_DROP_KEYS or k in _REST_DROP_KEYS or k in _ODATA_V4_DROP_KEYS:
                continue
            if k == "@odata.etag":
                if not keep_etag:
                    continue
            elif "@odata." in k and (
                k.endswith(
                    (
                        "@odata.navigationLink",
                        "@odata.associationLink",
                        "@odata.context",
                        "@odata.type",
                        "@odata.count",
                        "@odata.nextLink",
                    )
                )
                or (k.endswith("@odata.etag") and not keep_etag)
            ):
                continue
            if _is_deferred_stub(v):
                continue
            cleaned[k] = _strip_node(v, keep_etag=keep_etag, _seen=seen)
        return cleaned
    finally:
        seen.remove(obj_id)


def strip_wire_clutter(
    data: Any,
    *,
    keep_etag: bool = False,
    items_key: str | None = None,
) -> tuple[Any, PaginationInfo]:
    """Remove OData V2/V4 and REST HATEOAS protocol noise while extracting pagination state."""
    if not isinstance(data, dict):
        return _strip_node(data, keep_etag=keep_etag), PaginationInfo()

    # OData V2 root envelope {"d": ...}
    if "d" in data and isinstance(data["d"], dict) and set(data.keys()) <= {"d"}:
        d_obj = data["d"]
        if d_obj is data:
            raise ValueError("Circular reference detected")
        if "results" in d_obj and isinstance(d_obj["results"], list):
            total = _parse_int_opt(d_obj.get("__count"))
            next_token = _as_str_opt(d_obj.get("__next"))
            rows = d_obj["results"]
            pagination = PaginationInfo(
                truncated=_compute_tristate(len(rows), total, next_token, None),
                total=total,
                next_token=next_token,
                source_key="results",
            )
            return _strip_node(rows, keep_etag=keep_etag, _seen={id(data), id(d_obj)}), pagination
        # Single entity inside {"d": {...}}
        next_token = _as_str_opt(d_obj.get("__next"))
        total = _parse_int_opt(d_obj.get("__count"))
        pagination = PaginationInfo(
            truncated=_compute_tristate(1, total, next_token, None)
            if (total is not None or next_token is not None)
            else "unknown",
            total=total,
            next_token=next_token,
        )
        return _strip_node(d_obj, keep_etag=keep_etag, _seen={id(data)}), pagination

    # OData V4 root envelope {"value": [...], "@odata.context": ...}
    if "value" in data and isinstance(data["value"], list):
        other_keys = set(data.keys()) - {"value"}
        if other_keys and all(
            k.startswith("@odata.") or k in {"total", "count"} for k in other_keys
        ):
            rows = data["value"]
            total = _parse_int_opt(data.get("@odata.count") or data.get("total"))
            next_token = _as_str_opt(data.get("@odata.nextLink"))
            pagination = PaginationInfo(
                truncated=_compute_tristate(len(rows), total, next_token, None),
                total=total,
                next_token=next_token,
                source_key="value",
            )
            return _strip_node(rows, keep_etag=keep_etag, _seen={id(data)}), pagination

    # Generic REST pagination hints on root dict
    total = None
    for tk in ("total", "total_count", "totalCount", "count"):
        if tk in data:
            total = _parse_int_opt(data[tk])
            if total is not None:
                break
    next_token = None
    for nk in ("next", "next_page", "nextPage", "next_url", "nextToken", "next_cursor"):
        if nk in data:
            next_token = _as_str_opt(data[nk])
            if next_token is not None:
                break
    explicit_more: bool | None = None
    for mk in ("has_more", "hasMore", "truncated"):
        if mk in data and isinstance(data[mk], bool):
            explicit_more = data[mk]
            break

    row_count: int | None = None
    source_key: str | None = None
    if items_key is not None:
        if items_key in data and isinstance(data[items_key], list):
            source_key = items_key
            row_count = len(data[items_key])
    else:
        list_keys = [k for k, v in data.items() if isinstance(k, str) and isinstance(v, list)]
        if len(list_keys) == 1:
            source_key = list_keys[0]
            row_count = len(data[source_key])
        elif len(list_keys) >= 2:
            matches = [k for k in list_keys if k.casefold() in _CONVENTION_ITEMS_KEYS]
            if len(matches) == 1:
                source_key = matches[0]
                row_count = len(data[source_key])

    pagination = PaginationInfo(
        truncated=_compute_tristate(row_count, total, next_token, explicit_more),
        total=total,
        next_token=next_token,
        source_key=source_key,
    )
    return _strip_node(data, keep_etag=keep_etag), pagination


def _normalize_temporal_str(val: str, reverse_map: dict[str, str]) -> str:
    m = _ODATA_V2_DATE_RE.match(val)
    if m:
        ms = int(m.group(1))
        offset_raw = m.group(2)
        dt_utc = _EPOCH_UTC + timedelta(milliseconds=ms)
        if offset_raw is None:
            iso = dt_utc.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt_utc.microsecond // 1000:03d}Z"
        else:
            offset_mins = int(offset_raw)
            if abs(offset_mins) < 1440:
                tz = timezone(timedelta(minutes=offset_mins))
                dt_local = dt_utc.astimezone(tz)
                sign = "+" if offset_mins >= 0 else "-"
                abs_m = abs(offset_mins)
                hh, mm = divmod(abs_m, 60)
                iso = (
                    dt_local.strftime("%Y-%m-%dT%H:%M:%S.")
                    + f"{dt_local.microsecond // 1000:03d}{sign}{hh:02d}:{mm:02d}"
                )
            else:
                iso = (
                    dt_utc.strftime("%Y-%m-%dT%H:%M:%S.")
                    + f"{dt_utc.microsecond // 1000:03d}Z[off={offset_raw}]"
                )
        reverse_map[iso] = val
        return iso

    dm = _ISO_DURATION_RE.match(val)
    if dm:
        units = ["y", "mo", "w", "d", "h", "m", "s"]
        parts = [f"{g}{u}" for g, u in zip(dm.groups(), units, strict=True) if g is not None]
        if parts:
            human = "dur:" + " ".join(parts)
            reverse_map[human] = val
            return human

    return val


def _normalize_dates_tree(node: Any, reverse_map: dict[str, str]) -> Any:
    if isinstance(node, str):
        return _normalize_temporal_str(node, reverse_map)
    if isinstance(node, list):
        return [_normalize_dates_tree(item, reverse_map) for item in node]
    if isinstance(node, dict):
        return {k: _normalize_dates_tree(v, reverse_map) for k, v in node.items()}
    return node


def _escape_text(text: str, *, escape_colon: bool = False) -> str:
    out: list[str] = []
    for ch in text:
        if ch == "\\":
            out.append("\\\\")
        elif ch == "|":
            out.append("\\|")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif escape_colon and ch == ":":
            out.append("\\:")
        else:
            out.append(ch)
    return "".join(out)


def _unescape_text(text: str) -> str:
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            nxt = text[i + 1]
            if nxt == "n":
                out.append("\n")
                i += 2
                continue
            if nxt == "r":
                out.append("\r")
                i += 2
                continue
            if nxt == "t":
                out.append("\t")
                i += 2
                continue
            if nxt in ("\\", "|", ":"):
                out.append(nxt)
                i += 2
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _split_unescaped_pipes(line: str) -> list[str]:
    cells: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch == "\\" and i + 1 < n:
            buf.append(ch)
            buf.append(line[i + 1])
            i += 2
            continue
        if ch == "|":
            cells.append("".join(buf))
            buf.clear()
            i += 1
            continue
        buf.append(ch)
        i += 1
    cells.append("".join(buf))
    return cells


def _split_unescaped_colon_right(spec: str) -> tuple[str, str]:
    # Split on last unescaped ':'
    idx = -1
    i = 0
    n = len(spec)
    while i < n:
        if spec[i] == "\\" and i + 1 < n:
            i += 2
            continue
        if spec[i] == ":":
            idx = i
        i += 1
    if idx < 0:
        raise ValueError(f"Invalid tabular column spec: {spec!r}")
    return _unescape_text(spec[:idx]), spec[idx + 1 :]


def encode_tabular(rows: Sequence[dict[str, Any]], columns: Sequence[ColumnSpec]) -> str:
    """Encode a uniform list of flat dicts into a header-once lossless tabular block."""
    header = "@table " + "|".join(
        f"{_escape_text(col.name, escape_colon=True)}:{col.type_tag}" for col in columns
    )
    lines = [header]
    for row in rows:
        cells: list[str] = []
        for col in columns:
            if col.name not in row:
                cells.append("\\A")
                continue
            val = row[col.name]
            if val is None:
                cells.append("\\N")
            elif isinstance(val, bool):
                cells.append("true" if val else "false")
            elif isinstance(val, int):
                cells.append(str(val))
            elif isinstance(val, Decimal):
                if not val.is_finite():
                    raise ValueError(f"Non-finite Decimal in tabular cell: {val!r}")
                cells.append(str(val))
            elif isinstance(val, float):
                d = Decimal(str(val))
                if not d.is_finite():
                    raise ValueError(f"Non-finite float in tabular cell: {val!r}")
                cells.append(str(d))
            elif isinstance(val, str):
                cells.append(_escape_text(val))
            else:
                raise TypeError(f"Non-scalar value in tabular cell: {type(val).__name__}")
        lines.append("|".join(cells))
    return "\n".join(lines)


def decode_tabular(encoded: str) -> list[dict[str, Any]]:
    """Decode a header-once @table block back into exact typed dicts."""
    lines = encoded.split("\n")
    if not lines or not lines[0].startswith("@table "):
        raise ValueError("Not a valid @table payload")

    header_body = lines[0][len("@table ") :]
    col_tokens = _split_unescaped_pipes(header_body)
    columns = [_split_unescaped_colon_right(tok) for tok in col_tokens]

    rows: list[dict[str, Any]] = []
    for line in lines[1:]:
        raw_cells = _split_unescaped_pipes(line)
        if len(raw_cells) != len(columns):
            raise ValueError(
                f"Tabular column count mismatch: expected {len(columns)}, got {len(raw_cells)}"
            )
        row: dict[str, Any] = {}
        for (col_name, type_tag), raw_cell in zip(columns, raw_cells, strict=True):
            if raw_cell == "\\A":
                continue
            if raw_cell == "\\N":
                row[col_name] = None
                continue
            base_tag = type_tag.rstrip("?")
            if base_tag == "str":
                row[col_name] = _unescape_text(raw_cell)
            elif base_tag in ("int", "i64"):
                row[col_name] = int(raw_cell)
            elif base_tag == "dec":
                row[col_name] = Decimal(raw_cell)
            elif base_tag == "bool":
                if raw_cell == "true":
                    row[col_name] = True
                elif raw_cell == "false":
                    row[col_name] = False
                else:
                    raise ValueError(f"Invalid boolean cell: {raw_cell!r}")
            elif base_tag == "null":
                raise ValueError(f"Unexpected non-null cell {raw_cell!r} in null column")
            else:
                raise ValueError(f"Unknown tabular column type: {type_tag!r}")
        rows.append(row)
    return rows


def _partition_focus_row(
    row: dict[str, Any],
    top_focus: set[str],
    nested_focus: dict[str, set[str]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    focused: dict[str, Any] = {}
    parked: dict[str, Any] = {}
    for k, v in row.items():
        if k in top_focus:
            focused[k] = copy.deepcopy(v)
        elif k in nested_focus:
            sub_focus = nested_focus[k]
            if isinstance(v, dict):
                f_sub, p_sub = _partition_focus_row(v, sub_focus, {})
                focused[k] = f_sub
                if p_sub:
                    parked[k] = p_sub
            elif isinstance(v, list):
                f_list: list[Any] = []
                p_list: list[Any] = []
                for item in v:
                    if isinstance(item, dict):
                        f_item, p_item = _partition_focus_row(item, sub_focus, {})
                        f_list.append(f_item)
                        p_list.append(p_item)
                    else:
                        f_list.append(copy.deepcopy(item))
                        p_list.append({})
                focused[k] = f_list
                parked[k] = p_list
            else:
                focused[k] = copy.deepcopy(v)
        else:
            parked[k] = copy.deepcopy(v)
    return focused, parked


def _apply_focus(
    cleaned: Any,
    focus_fields: Sequence[str],
) -> tuple[Any, Any]:
    top_focus: set[str] = set()
    nested_focus: dict[str, set[str]] = {}
    for f in focus_fields:
        if "." in f:
            head, tail = f.split(".", 1)
            nested_focus.setdefault(head, set()).add(tail)
        else:
            top_focus.add(f)

    if isinstance(cleaned, list):
        focused_list: list[Any] = []
        parked_list: list[Any] = []
        for item in cleaned:
            if isinstance(item, dict):
                f_row, p_row = _partition_focus_row(item, top_focus, nested_focus)
                focused_list.append(f_row)
                parked_list.append(p_row)
            else:
                focused_list.append(copy.deepcopy(item))
                parked_list.append(None)
        return focused_list, parked_list

    if isinstance(cleaned, dict):
        return _partition_focus_row(cleaned, top_focus, nested_focus)

    return copy.deepcopy(cleaned), None


def _restore_protected_int64_from_contracts(
    decoded: Any,
    expected: Any,
) -> Any:
    """Restore str->int when protect_int64 converted int > 2^53 to JSON string."""
    if isinstance(expected, dict) and isinstance(decoded, dict):
        return {
            k: _restore_protected_int64_from_contracts(decoded[k], expected[k])
            if k in expected
            else decoded[k]
            for k in decoded
        }
    if isinstance(expected, list) and isinstance(decoded, list):
        return [
            _restore_protected_int64_from_contracts(d, e)
            for d, e in zip(decoded, expected, strict=False)
        ]
    if (
        isinstance(expected, int)
        and not isinstance(expected, bool)
        and abs(expected) > INT64_JS_MAX
        and isinstance(decoded, str)
        and decoded.lstrip("-").isdigit()
    ):
        return int(decoded)
    return decoded


def _deep_exact_equal(a: Any, b: Any) -> bool:
    if isinstance(a, float) and isinstance(b, Decimal):
        return Decimal(str(a)) == b
    if isinstance(a, Decimal) and isinstance(b, Decimal):
        return a == b and str(a) == str(b)
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_deep_exact_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(_deep_exact_equal(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


def _decode_compact_json_with_contracts(
    text: str,
    expected_obj: Any,
    *,
    protect_int64: bool,
) -> Any:
    decoded = json.loads(text, parse_float=Decimal)
    if protect_int64:
        decoded = _restore_protected_int64_from_contracts(decoded, expected_obj)
    return decoded


def _is_nonempty_envelope(val: Any) -> bool:
    return val is not None and val != "" and val != [] and val != {}


def shape_input(
    data: Any,
    *,
    focus_fields: Sequence[str] | None = None,
    always_include_keys: Sequence[str] | None = None,
    output_schema: Any = None,
    output_mode: OutputMode = "full",
    editable_fields: Sequence[str] | None = None,
    expected_changed_fields: int | None = None,
    expected_calls: int = 1,
    cached_read_factor: float = 1.0,
    shorten_output_keys: bool = True,
    keep_etag: bool = False,
    normalize_dates: bool = False,
    protect_int64: bool = True,
    max_table_cols: int = 15,
    min_table_rows: int = 3,
    max_verify_bytes: int = DEFAULT_MAX_VERIFY_BYTES,
    shadow: bool = False,
    id_field: IdField | None = None,
    run_id: str | None = None,
    items_key: str | None = None,
    pinned_key_map: Mapping[str, str] | None = None,
) -> ShapedPayload:
    """Inspect, clean, adaptively encode, and round-trip verify an API payload."""
    # Accept raw JSON strings/bytes or already-parsed Python objects
    parsed_input: Any
    raw_input_str: str | None = None
    if isinstance(data, (str, bytes, bytearray)):
        raw_input_str = data.decode("utf-8") if isinstance(data, (bytes, bytearray)) else data
        try:
            parsed_input = parse_json(raw_input_str)
        except Exception:
            # Non-JSON plain text passthrough
            return ShapedPayload(
                payload=data,
                raw_payload=data,
                cleaned_payload=data,
                shape="passthrough",
                raw_chars=len(raw_input_str),
                shaped_chars=len(raw_input_str),
                verified=False,
                verification_skipped=False,
                fallback_used=False,
                shadow=shadow,
                id_field=id_field,
                run_id=run_id,
            )
    else:
        parsed_input = data

    # Compute raw character count safely
    if raw_input_str is not None:
        raw_chars = len(raw_input_str)
    else:
        try:
            raw_chars = len(serialize_json(parsed_input))
        except Exception:
            raw_chars = len(str(parsed_input))

    if not isinstance(parsed_input, (dict, list)):
        return ShapedPayload(
            payload=data,
            raw_payload=data,
            cleaned_payload=parsed_input,
            shape="passthrough",
            raw_chars=raw_chars,
            shaped_chars=raw_chars,
            verified=False,
            verification_skipped=False,
            fallback_used=False,
            shadow=shadow,
            id_field=id_field,
            run_id=run_id,
        )

    id_cols = norm_id_fields(id_field)
    cleaned: Any = parsed_input
    pagination = PaginationInfo()
    contracts: dict[str, FieldContract] = {}
    payload_shape: Any = (
        "dict"
        if isinstance(parsed_input, dict)
        else ("list" if isinstance(parsed_input, list) else "other")
    )
    warnings_list: list[str] = []
    date_reverse_map: dict[str, str] = {}
    parked_fields: Any = None
    focus_tuple: tuple[str, ...] | None = None
    kept_envelopes: list[str] = []
    focused_data: Any = parsed_input
    encoded_text: str = ""
    chosen_shape: ShapeKind = "passthrough"
    format_hint: str | None = None
    fallback_used = False
    fallback_reason: str | None = None
    verified = False
    verification_skipped = False

    try:
        cleaned, pagination = strip_wire_clutter(
            parsed_input, keep_etag=keep_etag, items_key=items_key
        )
        contracts = collect_field_contracts(cleaned)
        payload_shape = (
            "dict"
            if isinstance(cleaned, dict)
            else ("list" if isinstance(cleaned, list) else "other")
        )

        if id_cols is not None and isinstance(cleaned, list) and cleaned:
            unique_idx, dup_keys = index_rows(cleaned, id_cols)
            dict_count = sum(1 for item in cleaned if isinstance(item, dict))
            if dup_keys or len(unique_idx) < dict_count:
                warnings_list.append(
                    f"ID_FIELD_NOT_UNIQUE: Base rows have duplicate or missing keys for {id_cols}"
                )

        working = (
            _normalize_dates_tree(cleaned, date_reverse_map)
            if normalize_dates
            else copy.deepcopy(cleaned)
        )

        if focus_fields is not None:
            effective_focus = list(focus_fields)
            if id_cols is not None:
                added_ids: list[str] = []
                for col in id_cols:
                    if col not in effective_focus:
                        effective_focus.append(col)
                        added_ids.append(col)
                if added_ids:
                    warnings_list.append(
                        f"AUTO_INCLUDED_ID_FIELD: Added {added_ids} to focus_fields"
                    )
            env_allow = (
                _DEFAULT_ERROR_ENVELOPE_KEYS
                if always_include_keys is None
                else {k.casefold() for k in always_include_keys}
            )
            if env_allow:
                if isinstance(working, dict):
                    for k, v in working.items():
                        if (
                            isinstance(k, str)
                            and k.casefold() in env_allow
                            and k not in effective_focus
                            and _is_nonempty_envelope(v)
                        ):
                            effective_focus.append(k)
                            kept_envelopes.append(k)
                elif isinstance(working, list):
                    for row in working:
                        if not isinstance(row, dict):
                            continue
                        for k, v in row.items():
                            if (
                                isinstance(k, str)
                                and k.casefold() in env_allow
                                and k not in effective_focus
                                and _is_nonempty_envelope(v)
                            ):
                                effective_focus.append(k)
                                kept_envelopes.append(k)
            focus_tuple = tuple(effective_focus)
            focused_data, parked_fields = _apply_focus(working, effective_focus)
        else:
            focused_data = working

        analysis = inspect_shape(
            focused_data,
            max_table_cols=max_table_cols,
            min_table_rows=min_table_rows,
        )
        chosen_shape = analysis.shape

        if chosen_shape == "tabular":
            table_text = encode_tabular(focused_data, analysis.columns)
            json_text = serialize_json(focused_data, protect_int64=protect_int64)
            if len(json_text) - len(table_text) > len(TABLE_FORMAT_HINT) + 16:
                encoded_text = table_text
                format_hint = TABLE_FORMAT_HINT
            else:
                chosen_shape = "compact_json"
                encoded_text = json_text
        elif chosen_shape == "compact_json":
            encoded_text = serialize_json(focused_data, protect_int64=protect_int64)
        else:
            encoded_text = serialize_json(focused_data, protect_int64=protect_int64)

        # CPU-capped round-trip verification
        payload_bytes = len(encoded_text.encode("utf-8"))
        if payload_bytes > max_verify_bytes:
            verification_skipped = True
        else:
            if chosen_shape == "tabular":
                decoded = decode_tabular(encoded_text)
            else:
                decoded = _decode_compact_json_with_contracts(
                    encoded_text,
                    focused_data,
                    protect_int64=protect_int64,
                )
            if not _deep_exact_equal(focused_data, decoded):
                raise ValueError("Round-trip verification mismatch")
            verified = True
    except Exception as exc:
        # Fail-open: discard transform and return raw payload untouched
        fallback_used = True
        fallback_reason = f"{type(exc).__name__}: {exc}"
        chosen_shape = "passthrough"
        format_hint = None
        if raw_input_str is not None:
            encoded_text = raw_input_str
        else:
            try:
                encoded_text = json.dumps(parsed_input, ensure_ascii=False, default=str)
            except Exception:
                encoded_text = str(parsed_input)
        parked_fields = None
        focus_tuple = None
        date_reverse_map = {}

    shaped_chars = len(encoded_text)
    final_payload: Any = data if shadow else (data if fallback_used else encoded_text)

    key_map: dict[str, str] = {}
    reverse_key_map: dict[str, str] = {}
    legend = ""
    if shorten_output_keys and output_mode != "read" and not fallback_used:
        from wirepack.codec.output import build_key_map

        source_for_keys = output_schema if output_schema is not None else focused_data
        expected_rows = len(focused_data) if isinstance(focused_data, list) else 1
        km = build_key_map(
            source_for_keys,
            expected_rows=expected_rows,
            mode=output_mode,
            editable_fields=editable_fields,
            expected_changed_fields=expected_changed_fields,
            expected_calls=expected_calls,
            cached_read_factor=cached_read_factor,
            pinned_key_map=pinned_key_map,
        )
        key_map = km.key_map
        reverse_key_map = km.reverse_key_map
        legend = km.legend

    return ShapedPayload(
        payload=final_payload,
        raw_payload=data,
        cleaned_payload=cleaned,
        shape="passthrough" if shadow else chosen_shape,
        legend=legend,
        key_map=key_map,
        reverse_key_map=reverse_key_map,
        focus_fields=focus_tuple,
        parked_fields=parked_fields,
        field_contracts=contracts,
        date_reverse_map=date_reverse_map,
        pagination=pagination,
        raw_chars=raw_chars,
        shaped_chars=shaped_chars,
        verified=verified,
        verification_skipped=verification_skipped,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        shadow=shadow,
        id_field=id_cols if id_cols is not None and len(id_cols) > 1 else id_field,
        run_id=run_id,
        payload_shape=payload_shape,
        format_hint=None if (shadow or fallback_used) else format_hint,
        kept_envelopes=tuple(sorted(kept_envelopes)),
        warnings=tuple(warnings_list),
    )
