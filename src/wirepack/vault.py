"""Smart Vault: DisclosurePolicy, Exposure Tiers, Derived Facts, @vault Manifest & Ledger."""

from __future__ import annotations

import copy
import fnmatch
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from types import MappingProxyType
from typing import Any, Literal

from wirepack.codec._identity import norm_id_fields
from wirepack.codec.input import serialize_json, strip_wire_clutter
from wirepack.codec.schema import inspect_shape
from wirepack.types import (
    DEFAULT_MAX_VERIFY_BYTES,
    IdField,
    PaginationInfo,
    ShapeKind,
    WirepackError,
)

TierKind = Literal["L0", "L1", "L2"]
IntentKind = Literal["edit", "decide", "recommend"]
RiskKind = Literal["low", "medium", "high"]

_MISSING = object()
_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=timezone.utc)
_ODATA_V2_DATE_RE = re.compile(r"^/Date\((-?\d+)([+-]\d{4})?\)/$")
_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2}):(\d{2}).*)?$")
_ERROR_ENVELOPE_KEYS = frozenset(
    {"return", "bapiret2", "error", "errors", "warnings", "messages"}
)


class DisclosureDeniedError(WirepackError):
    """Raised when strict security policy blocks access to denied paths."""


@dataclass(frozen=True)
class DisclosurePolicy:
    """Strict path-level security boundary enforced across inline, facts, scouts, and probes."""

    deny_paths: tuple[str, ...] = ()
    allow_paths: tuple[str, ...] | None = None
    max_probe_fields: int = 8
    max_probe_bytes: int = 8192


@dataclass(frozen=True)
class EvidenceItem:
    """Provenance record for every exposed, derived, scouted, or probed fact."""

    id: str
    path: str
    value: Any
    present: bool = True
    complete: bool = True
    source: str = "inline"


@dataclass(frozen=True)
class ExposureLedger:
    """Immutable audit trail of exactly what was exposed vs parked vs denied."""

    tier: TierKind
    visible: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    promoted: tuple[str, ...] = ()
    probed: tuple[str, ...] = ()
    parked: tuple[str, ...] = ()
    denied: tuple[str, ...] = ()
    facts: tuple[str, ...] = ()
    evidence: tuple[EvidenceItem, ...] = ()
    probe_rounds: int = 0
    complete: bool = True


@dataclass(frozen=True)
class DerivedFactResult:
    """Deterministic pre-computed statistics over parked collections."""

    facts: tuple[str, ...] = ()
    fact_values: dict[str, Any] = field(default_factory=dict)
    complete: bool = True
    warnings: tuple[str, ...] = ()


@dataclass
class VaultView:
    """Explicit request-scoped Smart Vault output passed into prompt & decision builders."""

    raw_payload: Any
    cleaned_payload: Any
    scrubbed_payload: Any
    tier: TierKind
    shape: ShapeKind
    inline_data: Any
    inline_text: str
    manifest_text: str
    facts_text: str
    pagination: PaginationInfo
    policy: DisclosurePolicy
    ledger: ExposureLedger
    evidence_by_id: dict[str, EvidenceItem] = field(default_factory=dict)
    evidence_by_path: dict[str, EvidenceItem] = field(default_factory=dict)
    parked_paths: dict[str, Any] = field(default_factory=dict)
    gate_short_circuit: bool = False
    gate_result: Any = None
    fallback_used: bool = False
    fallback_reason: str | None = None
    notes: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    probed_paths: list[str] = field(default_factory=list)
    probe_rounds: int = 0
    probe_bytes_used: int = 0
    schema_fingerprint: str = ""
    resolver: Callable[[str], Any] | None = None


def _match_pattern(path: str, pattern: str) -> bool:
    if fnmatch.fnmatchcase(path, pattern):
        return True
    if pattern.startswith("*.") and fnmatch.fnmatchcase(path, pattern[2:]):
        return True
    # Match subtrees under a denied parent path
    if path.startswith(pattern + "."):
        return True
    # Case-insensitive fallback on exact wildcard leaf patterns like *.password
    low_p = path.casefold()
    low_pat = pattern.casefold()
    if fnmatch.fnmatchcase(low_p, low_pat):
        return True
    return bool(low_pat.startswith("*.") and fnmatch.fnmatchcase(low_p, low_pat[2:]))


def is_path_denied(path: str, policy: DisclosurePolicy) -> bool:
    """Return True if ``path`` matches any ``deny_paths`` pattern or is outside ``allow_paths``."""
    if not path:
        return False
    for pat in policy.deny_paths:
        if _match_pattern(path, pat):
            return True
    if policy.allow_paths is not None:
        allowed = any(_match_pattern(path, ap) for ap in policy.allow_paths)
        if not allowed:
            return True
    return False


def _could_match_allow_child(container_path: str, policy: DisclosurePolicy) -> bool:
    if policy.allow_paths is None:
        return True
    if any(_match_pattern(container_path, ap) for ap in policy.allow_paths):
        return True
    prefix = container_path + "."
    low_prefix = prefix.casefold()
    return any(
        ap.startswith(prefix) or ap.casefold().startswith(low_prefix) or ap.startswith("*.")
        for ap in policy.allow_paths
    )


def scrub_payload(
    data: Any,
    policy: DisclosurePolicy,
    *,
    denied_out: list[str] | None = None,
) -> Any:
    """Return a cycle-safe deep copy with all DisclosurePolicy-denied paths removed."""
    active: set[int] = set()

    def _walk(node: Any, prefix: str) -> Any:
        if isinstance(node, dict):
            oid = id(node)
            if oid in active:
                raise ValueError("Circular reference detected")
            active.add(oid)
            try:
                out: dict[str, Any] = {}
                for k, v in node.items():
                    key_str = str(k)
                    cpath = f"{prefix}.{key_str}" if prefix else key_str
                    # Deny check first (overrides allow_paths)
                    denied_by_deny = any(_match_pattern(cpath, pat) for pat in policy.deny_paths)
                    if denied_by_deny:
                        if denied_out is not None:
                            denied_out.append(cpath)
                        continue
                    if isinstance(v, (dict, list)):
                        if not _could_match_allow_child(cpath, policy):
                            if denied_out is not None:
                                denied_out.append(cpath)
                            continue
                        cleaned_child = _walk(v, cpath)
                        if (
                            policy.allow_paths is not None
                            and isinstance(cleaned_child, dict)
                            and not cleaned_child
                            and not any(_match_pattern(cpath, ap) for ap in policy.allow_paths)
                        ):
                            continue
                        out[k] = cleaned_child
                    else:
                        if is_path_denied(cpath, policy):
                            if denied_out is not None:
                                denied_out.append(cpath)
                            continue
                        out[k] = v
                return out
            finally:
                active.remove(oid)
        if isinstance(node, list):
            oid = id(node)
            if oid in active:
                raise ValueError("Circular reference detected")
            active.add(oid)
            try:
                lst: list[Any] = []
                for idx, item in enumerate(node):
                    cpath = f"{prefix}.{idx}" if prefix else str(idx)
                    if any(_match_pattern(cpath, pat) for pat in policy.deny_paths):
                        if denied_out is not None:
                            denied_out.append(cpath)
                        continue
                    lst.append(_walk(item, cpath))
                return lst
            finally:
                active.remove(oid)
        return copy.deepcopy(node)

    return _walk(data, "")


def resolve_path(data: Any, path: str) -> Any:
    """Resolve dotted path on nested dicts/lists; returns ``_MISSING`` if absent."""
    if isinstance(data, Mapping) and path in data:
        return data[path]
    if not path:
        return data
    cur: Any = data
    for part in path.split("."):
        if isinstance(cur, Mapping):
            if part in cur:
                cur = cur[part]
            else:
                return _MISSING
        elif isinstance(cur, Sequence) and not isinstance(cur, (str, bytes, bytearray)):
            if part.isascii() and part.isdigit():
                idx = int(part)
                if 0 <= idx < len(cur):
                    cur = cur[idx]
                else:
                    return _MISSING
            else:
                return _MISSING
        else:
            return _MISSING
    return cur


def _set_nested_path(target: dict[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    cur: dict[str, Any] = target
    for p in parts[:-1]:
        nxt = cur.get(p)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[p] = nxt
        cur = nxt
    cur[parts[-1]] = copy.deepcopy(value)


def _is_leading_zero_numstr(val: str) -> bool:
    if len(val) < 2:
        return False
    s = val[1:] if val[0] in ("+", "-") else val
    if "." in s:
        whole = s.split(".", 1)[0]
        return len(whole) > 1 and whole.startswith("0") and whole.isdigit()
    return s.startswith("0") and s.isdigit()


def _to_exact_decimal(val: Any) -> Decimal | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, Decimal):
        return val if val.is_finite() else None
    if isinstance(val, int):
        return Decimal(val)
    if isinstance(val, float):
        try:
            d = Decimal(str(val))
            return d if d.is_finite() else None
        except InvalidOperation:
            return None
    if isinstance(val, str):
        s = val.strip()
        if not s or _is_leading_zero_numstr(s):
            return None
        try:
            d = Decimal(s)
            return d if d.is_finite() else None
        except InvalidOperation:
            return None
    return None


def _parse_temporal(val: Any) -> datetime | None:
    if not isinstance(val, str):
        return None
    s = val.strip()
    m_odata = _ODATA_V2_DATE_RE.match(s)
    if m_odata:
        ms = int(m_odata.group(1))
        try:
            return _EPOCH_UTC + timedelta(milliseconds=ms)
        except OverflowError:
            return None
    m_iso = _ISO_DATE_RE.match(s)
    if m_iso:
        y, mo, d = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
        hh = int(m_iso.group(4)) if m_iso.group(4) is not None else 0
        mm = int(m_iso.group(5)) if m_iso.group(5) is not None else 0
        ss = int(m_iso.group(6)) if m_iso.group(6) is not None else 0
        try:
            return datetime(y, mo, d, hh, mm, ss, tzinfo=timezone.utc)
        except ValueError:
            return None
    return None


def _summarize_list_collection(
    path: str,
    rows: list[Any],
    *,
    complete: bool,
    trunc_status: str,
    now: datetime | None,
) -> tuple[list[str], dict[str, Any]]:
    dict_rows = [r for r in rows if isinstance(r, dict)]
    suffix = "" if complete else f" [PARTIAL_PAGE: pagination={trunc_status}]"
    lines: list[str] = [f"{path}.count={len(rows)}{suffix}"]
    values: dict[str, Any] = {f"{path}.count": len(rows)}
    if not dict_rows:
        return lines, values

    all_cols = sorted({k for r in dict_rows for k in r if isinstance(k, str)})
    now_utc: datetime | None = None
    if now is not None:
        now_utc = now.astimezone(timezone.utc) if now.tzinfo else now.replace(tzinfo=timezone.utc)

    for col in all_cols:
        col_path = f"{path}.{col}"
        col_vals = [r[col] for r in dict_rows if col in r and r[col] is not None]
        if not col_vals:
            continue

        # Check numeric / Decimal column (strictly excluding booleans and leading-zero IDs)
        dec_vals: list[Decimal] = []
        numeric_ok = True
        for v in col_vals:
            dv = _to_exact_decimal(v)
            if dv is None:
                numeric_ok = False
                break
            dec_vals.append(dv)
        if numeric_ok and dec_vals:
            d_sum = sum(dec_vals, Decimal("0"))
            d_min = min(dec_vals)
            d_max = max(dec_vals)
            values[f"{col_path}.sum"] = d_sum
            values[f"{col_path}.min"] = d_min
            values[f"{col_path}.max"] = d_max
            lines.append(
                f"{col_path}: sum={format(d_sum, 'f')} min={format(d_min, 'f')} "
                f"max={format(d_max, 'f')}{suffix}"
            )
            continue

        # Check temporal column
        dt_vals: list[datetime] = []
        dt_ok = True
        for v in col_vals:
            dt = _parse_temporal(v)
            if dt is None:
                dt_ok = False
                break
            dt_vals.append(dt)
        if dt_ok and dt_vals:
            dt_min = min(dt_vals).strftime("%Y-%m-%d")
            dt_max = max(dt_vals).strftime("%Y-%m-%d")
            values[f"{col_path}.min_date"] = dt_min
            values[f"{col_path}.max_date"] = dt_max
            win_str = ""
            if now_utc is not None:
                w7 = sum(1 for d in dt_vals if 0 <= (now_utc - d).total_seconds() <= 7 * 86400)
                w30 = sum(1 for d in dt_vals if 0 <= (now_utc - d).total_seconds() <= 30 * 86400)
                w90 = sum(1 for d in dt_vals if 0 <= (now_utc - d).total_seconds() <= 90 * 86400)
                values[f"{col_path}.last_7d"] = w7
                values[f"{col_path}.last_30d"] = w30
                values[f"{col_path}.last_90d"] = w90
                win_str = f" last_7d={w7} last_30d={w30} last_90d={w90}"
            lines.append(f"{col_path}: range={dt_min}..{dt_max}{win_str}{suffix}")
            continue

        # Low-cardinality categorical counts (<= 8 distinct values, with at least one repeat)
        if all(isinstance(v, (str, bool, int)) for v in col_vals):
            counts: dict[str, int] = {}
            for v in col_vals:
                sv = "true" if v is True else ("false" if v is False else str(v))
                counts[sv] = counts.get(sv, 0) + 1
            if 1 <= len(counts) <= 8 and len(counts) < len(col_vals):
                values[f"{col_path}.counts"] = dict(sorted(counts.items()))
                pairs = ",".join(f"{k}:{cnt}" for k, cnt in sorted(counts.items()))
                lines.append(f"{col_path}: counts={{{pairs}}}{suffix}")

    return lines, values


def build_derived_facts(
    data: Any,
    *,
    parked_paths: Sequence[str] | None = None,
    pagination: PaginationInfo | None = None,
    policy: DisclosurePolicy | None = None,
    now: datetime | None = None,
    derive: Mapping[str, Callable[[Any], Any]] | None = None,
) -> DerivedFactResult:
    """Compute exact Decimal sums/ranges/counts over parked collections with completeness tags."""
    pol = policy or DisclosurePolicy()
    pag = pagination or PaginationInfo()
    is_complete = pag.truncated == "false"
    trunc_label = pag.truncated

    scrubbed = scrub_payload(data, pol)
    facts: list[str] = []
    fact_values: dict[str, Any] = {}
    warnings: list[str] = []

    target_lists: list[tuple[str, list[Any]]] = []
    if parked_paths is not None:
        for p in parked_paths:
            if is_path_denied(p, pol):
                continue
            val = resolve_path(scrubbed, p)
            if isinstance(val, list):
                target_lists.append((p, val))
    elif isinstance(scrubbed, list):
        target_lists.append(("items", scrubbed))
    elif isinstance(scrubbed, dict):
        active: set[int] = set()

        def _find_lists(node: Any, prefix: str) -> None:
            if isinstance(node, dict):
                oid = id(node)
                if oid in active:
                    return
                active.add(oid)
                try:
                    for k in sorted(node.keys(), key=str):
                        cpath = f"{prefix}.{k}" if prefix else str(k)
                        v = node[k]
                        if isinstance(v, list) and any(isinstance(x, dict) for x in v):
                            if not is_path_denied(cpath, pol):
                                target_lists.append((cpath, v))
                        elif isinstance(v, dict):
                            _find_lists(v, cpath)
                finally:
                    active.remove(oid)

        _find_lists(scrubbed, "")

    any_partial = False
    for path, rows in target_lists:
        # Root unpaginated list or known incomplete page propagates completeness
        list_complete = (
            is_complete
            if pag.source_key is None or path == pag.source_key or path == "items"
            else True
        )
        if not list_complete:
            any_partial = True
        lines, vals = _summarize_list_collection(
            path,
            rows,
            complete=list_complete,
            trunc_status=trunc_label,
            now=now,
        )
        facts.extend(lines)
        fact_values.update(vals)

    if derive:
        for d_name, fn in sorted(derive.items()):
            if is_path_denied(d_name, pol):
                continue
            try:
                res = fn(scrubbed)
                fact_values[d_name] = res
                facts.append(f"{d_name}={res}")
            except Exception as exc:
                warnings.append(f"derive_error:{d_name}:{type(exc).__name__}")

    return DerivedFactResult(
        facts=tuple(facts),
        fact_values=fact_values,
        complete=not any_partial,
        warnings=tuple(warnings),
    )


def _est_tokens(val: Any) -> int:
    if isinstance(val, str):
        return (len(val) + 3) // 4 if val else 0
    return 1


def _is_scalar_inline(val: Any, max_tokens: int) -> bool:
    if val is None or isinstance(val, (bool, int, Decimal)):
        return True
    if isinstance(val, float):
        return True
    if isinstance(val, str):
        return _est_tokens(val) <= max_tokens
    return False


def _safe_preview(val: Any, max_chars: int = 48) -> tuple[str, int, str]:
    """Return (type_label, length, escaped_single_line_preview)."""
    if isinstance(val, list):
        preview_src = f"[{len(val)} items]"
        if val and isinstance(val[0], dict):
            sample_keys = ",".join(str(k) for k in list(val[0].keys())[:4])
            preview_src = f"[{len(val)} rows: {sample_keys}]"
        return "list", len(val), preview_src[:max_chars]
    if isinstance(val, dict):
        keys_preview = ",".join(str(k) for k in list(val.keys())[:4])
        return "dict", len(val), f"{{{keys_preview}}}"[:max_chars]
    s = str(val).replace("\r", " ").replace("\n", " ").replace("|", "/")
    if len(s) > max_chars:
        s = s[: max(0, max_chars - 3)] + "..."
    return type(val).__name__, len(str(val)), s


def _build_vault_manifest(
    parked_entries: dict[str, Any],
    *,
    max_entries: int = 64,
    preview_chars: int = 48,
) -> str:
    if not parked_entries:
        return ""
    sorted_paths = sorted(parked_entries.keys())
    lines: list[str] = ["@vault: path | type | len | preview (request via @probe p1=<path>)"]
    if len(sorted_paths) <= max_entries:
        for p in sorted_paths:
            tname, length, prev = _safe_preview(parked_entries[p], max_chars=preview_chars)
            lines.append(f"{p} | {tname} | {length} | {prev}")
        return "\n".join(lines)

    # Hierarchical collapse for wide payloads (> max_entries)
    groups: dict[str, list[str]] = {}
    for p in sorted_paths:
        prefix = p.split(".", 1)[0]
        groups.setdefault(prefix, []).append(p)

    emitted = 0
    hidden = 0
    for prefix in sorted(groups.keys()):
        gpaths = groups[prefix]
        if len(gpaths) > 1 and emitted < max_entries:
            lines.append(
                f"{prefix}.* | subtree | {len(gpaths)} | "
                f"{len(gpaths)} fields parked (probe p={prefix}.*)"
            )
            emitted += 1
        elif emitted < max_entries:
            p = gpaths[0]
            tname, length, prev = _safe_preview(parked_entries[p], max_chars=preview_chars)
            lines.append(f"{p} | {tname} | {length} | {prev}")
            emitted += 1
        else:
            hidden += len(gpaths)

    if hidden > 0:
        lines.append(f"+{hidden} more parked (probe p=<prefix>.* to expand)")
    return "\n".join(lines)


def _flatten_leaf_paths(data: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(data, dict):
        if not data and prefix:
            out[prefix] = {}
            return out
        for k in sorted(data.keys(), key=str):
            cpath = f"{prefix}.{k}" if prefix else str(k)
            v = data[k]
            if isinstance(v, dict):
                out.update(_flatten_leaf_paths(v, cpath))
            else:
                out[cpath] = v
    elif prefix:
        out[prefix] = data
    return out


def _select_tier(
    intent: IntentKind,
    risk: RiskKind,
    tier: TierKind | None,
) -> TierKind:
    if tier is not None:
        return tier
    if intent in ("decide", "recommend") and risk == "high":
        return "L0"
    if intent == "edit" or risk == "low":
        return "L2"
    return "L1"


def _should_inline_l1_scalar(
    val: Any,
    scalar_inline_max_tokens: int,
    min_park_str_len: int,
) -> bool:
    if _is_scalar_inline(val, scalar_inline_max_tokens):
        return True
    return isinstance(val, str) and len(val) <= min_park_str_len


def _encode_inline_view(inline_obj: Any) -> tuple[str, ShapeKind]:
    analysis = inspect_shape(inline_obj)
    chosen_shape: ShapeKind = analysis.shape
    if chosen_shape == "tabular":
        from wirepack.codec.input import encode_tabular

        return encode_tabular(inline_obj, analysis.columns), chosen_shape
    if isinstance(inline_obj, dict):
        from wirepack.codec.input import encode_tabular

        subtables: list[tuple[str, str]] = []
        remainder: dict[str, Any] = {}
        for k, v in inline_obj.items():
            if isinstance(k, str) and isinstance(v, list):
                sub_analysis = inspect_shape(v)
                if sub_analysis.shape == "tabular":
                    tbl = encode_tabular(v, sub_analysis.columns)
                    raw_sub = serialize_json(v)
                    if len(tbl) + len(k) + 16 < len(raw_sub):
                        subtables.append((k, tbl))
                        continue
            remainder[k] = v
        if subtables:
            parts: list[str] = []
            if remainder:
                parts.append(serialize_json(remainder))
            for sk, stbl in subtables:
                parts.append(f"@subtable {sk}:\n{stbl}")
            return "\n".join(parts), chosen_shape
        return serialize_json(inline_obj), chosen_shape
    if isinstance(inline_obj, list):
        return serialize_json(inline_obj), chosen_shape
    return str(inline_obj), chosen_shape


def plan_exposure(
    data: Any,
    *,
    intent: IntentKind = "decide",
    risk: RiskKind = "medium",
    tier: TierKind | None = None,
    focus_fields: Sequence[str] = (),
    must_see: Sequence[str] = (),
    promoted_paths: Sequence[str] = (),
    policy: DisclosurePolicy | None = None,
    scalar_inline_max_tokens: int = 8,
    max_manifest_entries: int = 64,
    preview_chars: int = 48,
    now: datetime | None = None,
    derive: Mapping[str, Callable[[Any], Any]] | None = None,
    gate: Callable[[Any], Any] | None = None,
    keep_etag: bool = False,
    items_key: str | None = None,
    id_field: IdField | None = None,
    max_verify_bytes: int = DEFAULT_MAX_VERIFY_BYTES,
    resolver: Callable[[str], Any] | None = None,
    schema_fingerprint: str = "",
) -> VaultView:
    """Partition an arbitrary payload into inline evidence, derived facts, and a @vault manifest."""
    pol = policy or DisclosurePolicy()
    eff_tier = _select_tier(intent, risk, tier)
    id_cols = norm_id_fields(id_field)

    cleaned: Any = data
    pagination = PaginationInfo()
    scrubbed: Any = data
    denied_paths: list[str] = []
    fallback_used = False
    fallback_reason: str | None = None
    notes: list[str] = []
    warnings: list[str] = []

    try:
        cleaned, pagination = strip_wire_clutter(data, keep_etag=keep_etag, items_key=items_key)
        scrubbed = scrub_payload(cleaned, pol, denied_out=denied_paths)
    except Exception as exc:
        fallback_used = True
        fallback_reason = f"{type(exc).__name__}: {exc}"
        return VaultView(
            raw_payload=data,
            cleaned_payload=data,
            scrubbed_payload={},
            tier=eff_tier,
            shape="passthrough",
            inline_data={},
            inline_text=str(data) if isinstance(data, str) else "{}",
            manifest_text="",
            facts_text="",
            pagination=PaginationInfo(),
            policy=pol,
            ledger=ExposureLedger(
                tier=eff_tier,
                denied=tuple(sorted(set(denied_paths))),
                complete=False,
            ),
            fallback_used=True,
            fallback_reason=fallback_reason,
            warnings=(fallback_reason,),
            schema_fingerprint=schema_fingerprint,
            resolver=resolver,
        )

    # Optional deterministic Python rule gate ($0 short-circuit)
    if gate is not None:
        try:
            gate_val = gate(scrubbed)
            if gate_val is not None:
                return VaultView(
                    raw_payload=data,
                    cleaned_payload=cleaned,
                    scrubbed_payload=scrubbed,
                    tier=eff_tier,
                    shape="passthrough",
                    inline_data={},
                    inline_text="",
                    manifest_text="",
                    facts_text="",
                    pagination=pagination,
                    policy=pol,
                    ledger=ExposureLedger(
                        tier=eff_tier,
                        denied=tuple(sorted(set(denied_paths))),
                        complete=(pagination.truncated == "false"),
                    ),
                    gate_short_circuit=True,
                    gate_result=gate_val,
                    schema_fingerprint=schema_fingerprint,
                    resolver=resolver,
                )
        except Exception as exc:
            notes.append(f"gate_error:{type(exc).__name__}")

    # Non-JSON / non-container fallback
    if not isinstance(scrubbed, (dict, list)):
        inline_txt = scrubbed if isinstance(scrubbed, str) else str(scrubbed)
        ev = EvidenceItem(
            id="E1",
            path="$",
            value=scrubbed,
            present=True,
            complete=True,
            source="inline",
        )
        ledger = ExposureLedger(
            tier=eff_tier,
            visible=MappingProxyType({"$": "passthrough"}),
            evidence=(ev,),
            denied=tuple(sorted(set(denied_paths))),
            complete=True,
        )
        return VaultView(
            raw_payload=data,
            cleaned_payload=cleaned,
            scrubbed_payload=scrubbed,
            tier=eff_tier,
            shape="passthrough",
            inline_data=scrubbed,
            inline_text=inline_txt,
            manifest_text="",
            facts_text="",
            pagination=pagination,
            policy=pol,
            ledger=ledger,
            evidence_by_id={"E1": ev},
            evidence_by_path={"$": ev},
            notes=tuple(notes),
            schema_fingerprint=schema_fingerprint,
            resolver=resolver,
        )

    must_set = set(must_see)
    focus_set = set(focus_fields)
    if id_cols is not None:
        focus_set.update(id_cols)
    promoted_set = set(promoted_paths)

    visible_reasons: dict[str, str] = {}
    parked_entries: dict[str, Any] = {}
    inline_obj: Any

    if eff_tier == "L0":
        inline_obj = copy.deepcopy(scrubbed)
        if isinstance(scrubbed, dict):
            for p in _flatten_leaf_paths(scrubbed):
                visible_reasons[p] = "tier_L0"
        else:
            visible_reasons["$"] = "tier_L0"
    elif isinstance(scrubbed, list):
        # Root list payload
        if eff_tier == "L2":
            inline_obj = []
            parked_entries["items"] = scrubbed
            for p in sorted(must_set | promoted_set):
                if not is_path_denied(p, pol):
                    val = resolve_path(scrubbed, p)
                    if val is not _MISSING:
                        visible_reasons[p] = "must_see" if p in must_set else "promoted"
        else:
            # L1 on root list: keep small lists inline, park heavy lists as derived facts + manifest
            if len(scrubbed) <= 3:
                inline_obj = copy.deepcopy(scrubbed)
                visible_reasons["items"] = "scalar_inline_small_list"
            else:
                inline_obj = {}
                parked_entries["items"] = scrubbed
    else:
        # Dict payload under L1 or L2
        inline_dict: dict[str, Any] = {}
        flat_leaves = _flatten_leaf_paths(scrubbed)

        # Preserve top-level list paths intact in parked_entries if parked
        for k in sorted(scrubbed.keys(), key=str):
            v = scrubbed[k]
            if not isinstance(k, str):
                continue
            if is_path_denied(k, pol):
                continue

            # Error envelopes stay visible when non-empty
            if k.casefold() in _ERROR_ENVELOPE_KEYS and v not in (None, "", [], {}):
                inline_dict[k] = copy.deepcopy(v)
                visible_reasons[k] = "error_envelope"
                continue

            if isinstance(v, list):
                if k in must_set or k in promoted_set or (eff_tier == "L2" and k in focus_set):
                    inline_dict[k] = copy.deepcopy(v)
                    visible_reasons[k] = (
                        "must_see"
                        if k in must_set
                        else ("focus" if k in focus_set else "promoted")
                    )
                else:
                    parked_entries[k] = v
                continue

            if isinstance(v, dict):
                sub_leaves = _flatten_leaf_paths(v, k)
                min_park_str_len = max(preview_chars + 16, 64)
                small_dict_inline = (
                    eff_tier == "L1"
                    and len(v) <= 8
                    and all(
                        not isinstance(sv, (dict, list))
                        and _should_inline_l1_scalar(
                            sv, scalar_inline_max_tokens, min_park_str_len
                        )
                        for sv in v.values()
                    )
                )
                for spath, sval in sub_leaves.items():
                    if is_path_denied(spath, pol):
                        continue
                    top_or_sub_focus = spath in focus_set or k in focus_set
                    if spath in must_set or k in must_set:
                        _set_nested_path(inline_dict, spath, sval)
                        visible_reasons[spath] = "must_see"
                    elif spath in promoted_set or k in promoted_set:
                        _set_nested_path(inline_dict, spath, sval)
                        visible_reasons[spath] = "promoted"
                    elif eff_tier == "L2":
                        if top_or_sub_focus:
                            _set_nested_path(inline_dict, spath, sval)
                            visible_reasons[spath] = "focus"
                        else:
                            parked_entries[spath] = sval
                    elif small_dict_inline:
                        _set_nested_path(inline_dict, spath, sval)
                        visible_reasons[spath] = "scalar_inline"
                    else:
                        parked_entries[spath] = sval
                continue

            # Top-level scalar
            min_park_str_len = max(preview_chars + 16, 64)
            if k in must_set:
                inline_dict[k] = v
                visible_reasons[k] = "must_see"
            elif k in promoted_set:
                inline_dict[k] = v
                visible_reasons[k] = "promoted"
            elif eff_tier == "L2":
                if k in focus_set:
                    inline_dict[k] = v
                    visible_reasons[k] = "focus"
                else:
                    parked_entries[k] = v
            else:
                # L1 scalar-inline policy (plus per-field manifest break-even)
                if _should_inline_l1_scalar(
                    v, scalar_inline_max_tokens, min_park_str_len
                ) or (id_cols is not None and k in id_cols):
                    inline_dict[k] = v
                    visible_reasons[k] = "scalar_inline"
                else:
                    parked_entries[k] = v

        # Handle promoted/must_see dotted paths explicitly on nested lists/dicts if not yet set
        for extra_p in sorted(must_set | promoted_set | (focus_set if eff_tier == "L2" else set())):
            if extra_p in visible_reasons or is_path_denied(extra_p, pol):
                continue
            val = resolve_path(scrubbed, extra_p)
            if val is not _MISSING:
                _set_nested_path(inline_dict, extra_p, val)
                visible_reasons[extra_p] = (
                    "must_see"
                    if extra_p in must_set
                    else ("focus" if extra_p in focus_set else "promoted")
                )
                parked_entries.pop(extra_p, None)

        inline_obj = inline_dict
        _ = flat_leaves  # keep linter happy if needed

    manifest_text = _build_vault_manifest(
        parked_entries,
        max_entries=max_manifest_entries,
        preview_chars=preview_chars,
    )

    # Whole-manifest rollback guard (L1): un-park non-denied candidates when @vault > content
    if eff_tier == "L1" and parked_entries and manifest_text:
        total_parked_chars = 0
        for pv in parked_entries.values():
            if isinstance(pv, (dict, list)):
                try:
                    total_parked_chars += len(serialize_json(pv))
                except Exception:
                    total_parked_chars += len(str(pv))
            else:
                total_parked_chars += len(str(pv))
        if total_parked_chars <= len(manifest_text) + 32:
            for p_key in list(parked_entries.keys()):
                if is_path_denied(p_key, pol):
                    continue
                p_val = parked_entries.pop(p_key)
                if p_key == "items" and isinstance(scrubbed, list):
                    inline_obj = copy.deepcopy(p_val)
                    visible_reasons["$"] = "breakeven_inline"
                elif isinstance(inline_obj, dict):
                    _set_nested_path(inline_obj, p_key, copy.deepcopy(p_val))
                    visible_reasons[p_key] = "breakeven_inline"
            if not parked_entries:
                manifest_text = ""

    # Derived facts over parked list-of-dicts paths (or custom derive funcs)
    parked_list_paths = [p for p, pv in parked_entries.items() if isinstance(pv, list)]
    derived = build_derived_facts(
        scrubbed,
        parked_paths=parked_list_paths,
        pagination=pagination,
        policy=pol,
        now=now,
        derive=derive,
    )
    warnings.extend(derived.warnings)

    inline_text, chosen_shape = _encode_inline_view(inline_obj)
    if len(inline_text.encode("utf-8")) > max_verify_bytes:
        notes.append("verification_skipped")

    facts_text = ""
    if derived.facts:
        facts_text = "@facts:\n" + "\n".join(derived.facts)

    # Assign deterministic E1..En Evidence IDs
    evidence_list: list[EvidenceItem] = []
    evidence_by_id: dict[str, EvidenceItem] = {}
    evidence_by_path: dict[str, EvidenceItem] = {}
    next_idx = 1

    for path in sorted(visible_reasons.keys()):
        eid = f"E{next_idx}"
        next_idx += 1
        val = inline_obj if path == "$" else resolve_path(scrubbed, path)
        ev = EvidenceItem(
            id=eid,
            path=path,
            value=val,
            present=(val is not _MISSING),
            complete=True,
            source=visible_reasons[path],
        )
        evidence_list.append(ev)
        evidence_by_id[eid] = ev
        evidence_by_path[path] = ev

    for fkey in sorted(derived.fact_values.keys()):
        eid = f"E{next_idx}"
        next_idx += 1
        f_val = derived.fact_values[fkey]
        ev = EvidenceItem(
            id=eid,
            path=fkey,
            value=f_val,
            present=True,
            complete=derived.complete,
            source="derived",
        )
        evidence_list.append(ev)
        evidence_by_id[eid] = ev
        evidence_by_path[fkey] = ev

    promoted_actual = tuple(
        sorted(p for p, rsn in visible_reasons.items() if rsn == "promoted")
    )
    ledger = ExposureLedger(
        tier=eff_tier,
        visible=MappingProxyType(dict(sorted(visible_reasons.items()))),
        promoted=promoted_actual,
        probed=(),
        parked=tuple(sorted(parked_entries.keys())),
        denied=tuple(sorted(set(denied_paths))),
        facts=derived.facts,
        evidence=tuple(evidence_list),
        probe_rounds=0,
        complete=derived.complete,
    )

    return VaultView(
        raw_payload=data,
        cleaned_payload=cleaned,
        scrubbed_payload=scrubbed,
        tier=eff_tier,
        shape=chosen_shape,
        inline_data=inline_obj,
        inline_text=inline_text,
        manifest_text=manifest_text,
        facts_text=facts_text,
        pagination=pagination,
        policy=pol,
        ledger=ledger,
        evidence_by_id=evidence_by_id,
        evidence_by_path=evidence_by_path,
        parked_paths=parked_entries,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        notes=tuple(notes),
        warnings=tuple(warnings),
        schema_fingerprint=schema_fingerprint,
        resolver=resolver,
    )
