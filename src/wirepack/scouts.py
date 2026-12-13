"""Schema-agnostic deterministic Scouts & caller-owned AffinityStore (zero globals)."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from wirepack.vault import (
    _MISSING,
    DisclosurePolicy,
    _to_exact_decimal,
    is_path_denied,
    resolve_path,
    scrub_payload,
)

_ERROR_KEYS = frozenset({"return", "bapiret2", "error", "errors", "warnings", "messages"})
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_CAMEL_SPLIT_RE = re.compile(r"([a-z0-9])([A-Z])")


@dataclass(frozen=True)
class ScoutReport:
    """Result of running deterministic anomaly, policy-link, and custom scouts."""

    promoted_paths: tuple[str, ...] = ()
    reasons: dict[str, str] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()


def _tokenize_text(text: str) -> list[str]:
    expanded = _CAMEL_SPLIT_RE.sub(r"\1 \2", text.replace("_", " ").replace(".", " "))
    return [tok.casefold() for tok in _TOKEN_RE.findall(expanded) if tok]


def _collect_paths_for_fingerprint(data: Any) -> list[str]:
    paths: set[str] = set()
    active: set[int] = set()

    def _walk(node: Any, prefix: str) -> None:
        if isinstance(node, dict):
            oid = id(node)
            if oid in active:
                return
            active.add(oid)
            try:
                for k, v in node.items():
                    if not isinstance(k, str):
                        continue
                    cpath = f"{prefix}.{k}" if prefix else k
                    paths.add(cpath)
                    _walk(v, cpath)
            finally:
                active.remove(oid)
        elif isinstance(node, list):
            oid = id(node)
            if oid in active:
                return
            active.add(oid)
            try:
                for item in node[:10]:
                    if isinstance(item, dict):
                        _walk(item, prefix)
            finally:
                active.remove(oid)

    _walk(data, "")
    return sorted(paths)


def schema_fingerprint(data_or_paths: Any) -> str:
    """Compute a deterministic SHA-256 fingerprint from schema paths or a sample payload."""
    if isinstance(data_or_paths, (dict, list)):
        paths = _collect_paths_for_fingerprint(data_or_paths)
    elif isinstance(data_or_paths, Iterable) and not isinstance(data_or_paths, (str, bytes)):
        paths = sorted(str(p) for p in data_or_paths)
    else:
        paths = [str(data_or_paths)]
    joined = "\n".join(paths)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def _compare_numeric(actual: Decimal, threshold: Decimal, op: str) -> bool:
    if op == "gt":
        return actual > threshold
    if op == "gte":
        return actual >= threshold
    if op == "lt":
        return actual < threshold
    if op == "lte":
        return actual <= threshold
    if op == "eq":
        return actual == threshold
    if op == "ne":
        return actual != threshold
    raise ValueError(f"Unsupported comparison operator: {op!r}")


class CrossFieldRatioScout:
    """Callable scout comparing ``numerator_path / denominator_path`` against a Decimal bound."""

    def __init__(
        self,
        numerator_path: str,
        denominator_path: str,
        threshold: Decimal | int | str,
        *,
        op: str = "gt",
    ) -> None:
        self.numerator_path = numerator_path
        self.denominator_path = denominator_path
        thresh = _to_exact_decimal(threshold)
        if thresh is None:
            raise ValueError(f"Invalid numeric threshold: {threshold!r}")
        self.threshold = thresh
        self.op = op

    def __call__(self, data: Any) -> bool:
        num = _to_exact_decimal(resolve_path(data, self.numerator_path))
        den = _to_exact_decimal(resolve_path(data, self.denominator_path))
        if num is None or den is None or den == 0:
            return False
        return _compare_numeric(num / den, self.threshold, self.op)


class ThresholdScout:
    """Callable scout comparing a scalar path value against a Decimal threshold."""

    def __init__(
        self,
        path: str,
        threshold: Decimal | int | str,
        *,
        op: str = "gt",
    ) -> None:
        self.path = path
        thresh = _to_exact_decimal(threshold)
        if thresh is None:
            raise ValueError(f"Invalid numeric threshold: {threshold!r}")
        self.threshold = thresh
        self.op = op

    def __call__(self, data: Any) -> bool:
        val = _to_exact_decimal(resolve_path(data, self.path))
        if val is None:
            return False
        return _compare_numeric(val, self.threshold, self.op)


class SequenceScout:
    """Callable scout detecting repeated consecutive values in a nested list field."""

    def __init__(
        self,
        list_path: str,
        field_name: str,
        pattern_or_consecutive: int | Any = 3,
        *,
        consecutive: int = 3,
    ) -> None:
        self.list_path = list_path
        self.field_name = field_name
        if isinstance(pattern_or_consecutive, int) and not isinstance(pattern_or_consecutive, bool):
            self.target_value: Any = None
            self.consecutive = max(1, pattern_or_consecutive)
        else:
            self.target_value = pattern_or_consecutive
            self.consecutive = max(1, consecutive)

    def __call__(self, data: Any) -> bool:
        rows = resolve_path(data, self.list_path)
        if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
            return False
        streak = 0
        prev_val: Any = _MISSING
        for item in rows:
            if not isinstance(item, Mapping):
                streak = 0
                prev_val = _MISSING
                continue
            val = resolve_path(item, self.field_name)
            if val is _MISSING or val is None:
                streak = 0
                prev_val = _MISSING
                continue
            if self.target_value is not None:
                if val == self.target_value:
                    streak += 1
                    if streak >= self.consecutive:
                        return True
                else:
                    streak = 0
            else:
                if prev_val is not _MISSING and val == prev_val:
                    streak += 1
                else:
                    streak = 1
                    prev_val = val
                if streak >= self.consecutive:
                    return True
        return False


def _decimal_median(sorted_vals: list[Decimal]) -> Decimal:
    n = len(sorted_vals)
    mid = n // 2
    if n % 2 == 1:
        return sorted_vals[mid]
    return (sorted_vals[mid - 1] + sorted_vals[mid]) / Decimal("2")


def _extract_list_collections(data: Any) -> list[tuple[str, list[dict[str, Any]]]]:
    out: list[tuple[str, list[dict[str, Any]]]] = []
    if isinstance(data, list):
        dict_rows = [r for r in data if isinstance(r, dict)]
        if dict_rows:
            out.append(("items", dict_rows))
        return out
    if isinstance(data, dict):
        active: set[int] = set()

        def _walk(node: Any, prefix: str) -> None:
            if isinstance(node, dict):
                oid = id(node)
                if oid in active:
                    return
                active.add(oid)
                try:
                    for k in sorted(node.keys(), key=str):
                        cpath = f"{prefix}.{k}" if prefix else str(k)
                        v = node[k]
                        if isinstance(v, list):
                            dict_rows = [r for r in v if isinstance(r, dict)]
                            if dict_rows:
                                out.append((cpath, dict_rows))
                        elif isinstance(v, dict):
                            _walk(v, cpath)
                finally:
                    active.remove(oid)

        _walk(data, "")
    return out


def _bm25_scores(
    query_tokens: list[str],
    docs: dict[str, list[str]],
) -> dict[str, float]:
    if not query_tokens or not docs:
        return {}
    n_docs = len(docs)
    avg_dl = sum(len(t) for t in docs.values()) / max(1, n_docs)
    if avg_dl <= 0.0:
        return {}
    k1 = 1.2
    b = 0.75

    df: dict[str, int] = {}
    unique_q = set(query_tokens)
    for tok in unique_q:
        df[tok] = sum(1 for doc_toks in docs.values() if tok in doc_toks)

    scores: dict[str, float] = {}
    for path, doc_toks in docs.items():
        dl = len(doc_toks)
        if dl == 0:
            continue
        tf_counts: dict[str, int] = {}
        for t in doc_toks:
            tf_counts[t] = tf_counts.get(t, 0) + 1
        score = 0.0
        for qtok in unique_q:
            tf = tf_counts.get(qtok, 0)
            if tf == 0:
                continue
            idf = math.log((n_docs - df[qtok] + 0.5) / (df[qtok] + 0.5) + 1.0)
            denom = tf + k1 * (1.0 - b + b * (dl / avg_dl))
            score += idf * ((tf * (k1 + 1.0)) / max(1e-9, denom))
        if score > 0.0:
            scores[path] = score
    return scores


def run_scouts(
    data: Any,
    *,
    parked_paths: Sequence[str] | None = None,
    policy: DisclosurePolicy | None = None,
    baseline: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    policy_text: str = "",
    user_message: str = "",
    field_docs: Mapping[str, str] | None = None,
    reveal_when: Mapping[str, Callable[[Any], bool]] | None = None,
    max_promoted_flags: int = 5,
) -> ScoutReport:
    """Run zero-cost schema-agnostic anomaly, policy-link, and custom scouts."""
    if max_promoted_flags <= 0:
        return ScoutReport()

    pol = policy or DisclosurePolicy()
    scrubbed = scrub_payload(data, pol)
    candidates: list[tuple[str, str]] = []
    warnings: list[str] = []
    seen_paths: set[str] = set()

    def _add(path: str, reason: str) -> None:
        if path in seen_paths or is_path_denied(path, pol):
            return
        seen_paths.add(path)
        candidates.append((path, reason))

    # 1. Error envelope scout
    if isinstance(scrubbed, dict):
        for k in sorted(scrubbed.keys(), key=str):
            if k.casefold() in _ERROR_KEYS and scrubbed[k] not in (None, "", [], {}):
                _add(k, "error_envelope")

    # 2. Custom caller scouts (reveal_when)
    if reveal_when:
        for path, pred in sorted(reveal_when.items()):
            if is_path_denied(path, pol):
                continue
            try:
                if pred(scrubbed):
                    _add(path, "custom_rule")
            except Exception as exc:
                warnings.append(f"scout_rule_error:{path}:{type(exc).__name__}")

    # 3. Baseline comparison (single-record or summary diff)
    if isinstance(baseline, Mapping) and isinstance(scrubbed, dict):
        for k in sorted(baseline.keys(), key=str):
            if not isinstance(k, str) or is_path_denied(k, pol):
                continue
            b_val = baseline[k]
            cur_val = scrubbed.get(k, _MISSING)
            if b_val is not None and (cur_val is _MISSING or cur_val is None):
                _add(k, "missing_vs_baseline")
            elif isinstance(b_val, bool) and isinstance(cur_val, bool) and b_val != cur_val:
                _add(k, "flag_diff_baseline")

    # 4. List scouts: Minority Flag, Median/MAD Outlier, Null-Density / Missing-Key
    collections = _extract_list_collections(scrubbed)
    for col_prefix, rows in collections:
        n_rows = len(rows)
        if n_rows < 4:
            continue
        all_cols = sorted({k for r in rows for k in r if isinstance(k, str)})
        for col in all_cols:
            fpath = (
                col
                if col_prefix == "items" and isinstance(scrubbed, list)
                else f"{col_prefix}.{col}"
            )
            if is_path_denied(fpath, pol):
                continue

            present_vals = [r[col] for r in rows if col in r and r[col] is not None]
            n_present = len(present_vals)

            # Null-density / missing-key check (>= 70% populated normally, but some missing/None)
            if 0 < n_present < n_rows and (n_present / n_rows) >= 0.70:
                _add(fpath, "null_or_missing_density")

            if not present_vals:
                continue

            # Minority flag check (booleans or low-cardinality enums)
            if all(isinstance(v, (bool, str)) for v in present_vals):
                val_counts: dict[str, int] = {}
                for v in present_vals:
                    sv = "true" if v is True else ("false" if v is False else str(v))
                    val_counts[sv] = val_counts.get(sv, 0) + 1
                if 2 <= len(val_counts) <= 6:
                    min_cnt = min(val_counts.values())
                    if (min_cnt / len(present_vals)) <= 0.15:
                        _add(fpath, "minority_flag")

            # Median / MAD robust numeric outlier check (excluding booleans & non-finite)
            dec_vals = [d for v in present_vals if (d := _to_exact_decimal(v)) is not None]
            if len(dec_vals) >= 4:
                sorted_dec = sorted(dec_vals)
                med = _decimal_median(sorted_dec)
                abs_devs = sorted(abs(x - med) for x in sorted_dec)
                mad = _decimal_median(abs_devs)
                if mad > 0:
                    scale = Decimal("1.4826") * mad
                    if any((abs(x - med) / scale) >= Decimal("3.5") for x in sorted_dec):
                        _add(fpath, "mad_outlier")

    # 5. Lexical policy-link BM25 scout over parked fields
    query_tokens = _tokenize_text(f"{policy_text} {user_message}".strip())
    candidate_parked = (
        [p for p in parked_paths if not is_path_denied(p, pol)]
        if parked_paths is not None
        else [p for p in _collect_paths_for_fingerprint(scrubbed) if not is_path_denied(p, pol)]
    )
    if query_tokens and candidate_parked:
        docs: dict[str, list[str]] = {}
        fdocs = field_docs or {}
        for p in candidate_parked:
            doc_str = f"{p} {fdocs.get(p, '')}"
            docs[p] = _tokenize_text(doc_str)
        bm25 = _bm25_scores(query_tokens, docs)
        ranked = sorted(bm25.items(), key=lambda kv: (-kv[1], kv[0]))
        for p, score in ranked:
            if score > 0.0:
                _add(p, "policy_bm25")

    capped = candidates[:max_promoted_flags]
    return ScoutReport(
        promoted_paths=tuple(p for p, _ in capped),
        reasons={p: r for p, r in capped},
        warnings=tuple(warnings),
    )


@dataclass
class AffinityStore:
    """Explicit caller-owned EMA promotion store keyed by schema fingerprint."""

    scores: dict[str, dict[str, float]] = field(default_factory=dict)
    load_warnings: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> AffinityStore:
        """Load an AffinityStore JSON sidecar; fails open to empty store on missing/corrupt."""
        p = Path(path)
        if not p.exists():
            return cls()
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            return cls(load_warnings=[f"corrupt_affinity_store:{type(exc).__name__}"])
        if not isinstance(raw, dict):
            return cls(load_warnings=["invalid_affinity_store_root"])
        raw_scores = raw.get("scores")
        if not isinstance(raw_scores, dict):
            return cls(load_warnings=["invalid_affinity_store_scores"])
        clean: dict[str, dict[str, float]] = {}
        for fp, field_map in raw_scores.items():
            if not isinstance(fp, str) or not isinstance(field_map, dict):
                continue
            inner: dict[str, float] = {}
            for k, v in field_map.items():
                if (
                    isinstance(k, str)
                    and isinstance(v, (int, float))
                    and not isinstance(v, bool)
                    and math.isfinite(float(v))
                ):
                    inner[k] = float(v)
            if inner:
                clean[fp] = inner
        return cls(scores=clean)

    def save(self, path: str | Path) -> None:
        """Persist AffinityStore to JSON cleanly."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "scores": self.scores}
        p.write_text(json.dumps(payload, sort_keys=True, indent=2), encoding="utf-8")

    def record_outcome(
        self,
        fingerprint: str,
        cited_or_probed_paths: Iterable[str],
        *,
        all_paths: Iterable[str] = (),
        policy: DisclosurePolicy | None = None,
    ) -> None:
        """Update per-field EMA (0.95 * ema + 0.05 * hit) for one verified decision."""
        pol = policy or DisclosurePolicy()
        hits = {str(p) for p in cited_or_probed_paths if not is_path_denied(str(p), pol)}
        universe = hits | {str(p) for p in all_paths if not is_path_denied(str(p), pol)}
        if not universe:
            return
        fp_map = self.scores.setdefault(fingerprint, {})
        for field_path in universe:
            cur = fp_map.get(field_path, 0.0)
            hit = 1.0 if field_path in hits else 0.0
            fp_map[field_path] = 0.95 * cur + 0.05 * hit

    def get_promoted(
        self,
        fingerprint: str,
        *,
        min_ema: float = 0.35,
        limit: int = 5,
        policy: DisclosurePolicy | None = None,
        deny_paths: Sequence[str] = (),
    ) -> tuple[str, ...]:
        """Return up to ``limit`` fields above ``min_ema``, strictly filtered by policy."""
        if limit <= 0:
            return ()
        fp_map = self.scores.get(fingerprint)
        if not fp_map:
            return ()
        base_deny = policy.deny_paths if policy is not None else ()
        eff_pol = DisclosurePolicy(
            deny_paths=tuple(base_deny) + tuple(deny_paths),
            allow_paths=policy.allow_paths if policy is not None else None,
        )
        eligible = [
            (path, score)
            for path, score in fp_map.items()
            if score >= min_ema and not is_path_denied(path, eff_pol)
        ]
        eligible.sort(key=lambda kv: (-kv[1], kv[0]))
        return tuple(p for p, _ in eligible[:limit])
