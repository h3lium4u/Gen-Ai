"""Explicit-scope Run & AsyncRun orchestrators with zero ambient global state."""

from __future__ import annotations

import copy
import functools
import inspect
import json
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from datetime import datetime
from typing import Any, Literal, TypeVar, cast

from wirepack.cache.prefix import assemble_prompt
from wirepack.codec.input import serialize_json
from wirepack.codec.input import shape_input as _codec_shape_input
from wirepack.codec.output import (
    MissingParkedPolicy,
    UnknownDeltaPolicy,
    UnknownKeyPolicy,
)
from wirepack.codec.output import rehydrate_detailed as _codec_rehydrate_detailed
from wirepack.decision import (
    DecisionResult,
    DecisionSpec,
    ProbeResult,
)
from wirepack.decision import build_decision_prompt as _dec_build_prompt
from wirepack.decision import build_explanation_prompt as _dec_build_explanation
from wirepack.decision import fulfill_probe as _dec_fulfill_probe
from wirepack.decision import parse_decision as _dec_parse
from wirepack.metrics import (
    DedupSummary,
    EstimatedSavings,
    LatencyBreakdown,
    ProviderUsageSummary,
    RunReport,
)
from wirepack.scouts import AffinityStore, run_scouts, schema_fingerprint
from wirepack.types import (
    DEFAULT_MAX_VERIFY_BYTES,
    BudgetExceededError,
    CacheLintWarning,
    DefaultCharTokenizer,
    IdField,
    OutputMode,
    PromptResult,
    ProviderKind,
    ShapedPayload,
    Tokenizer,
    UsageRecord,
)
from wirepack.vault import (
    DisclosurePolicy,
    IntentKind,
    RiskKind,
    TierKind,
    VaultView,
    plan_exposure,
)

F = TypeVar("F", bound=Callable[..., Any])


def _canonical_call_key(tool_name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
    try:
        args_str = serialize_json(list(args), sort_keys=True)
        kwargs_str = serialize_json(kwargs, sort_keys=True)
    except Exception:
        args_str = repr(args)
        kwargs_str = repr(sorted(kwargs.items(), key=lambda kv: str(kv[0])))
    return f"{tool_name}|{args_str}|{kwargs_str}"


def _get_field(obj: Any, key: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key)
    return getattr(obj, key, None)


def _as_int_nonbool(val: Any) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
        return val
    return None


def _first_int_field(obj: Any, keys: tuple[str, ...]) -> tuple[int | None, str | None]:
    for key in keys:
        val = _as_int_nonbool(_get_field(obj, key))
        if val is not None:
            return val, key
    return None, None


def _unwrap_usage_node(usage: Any) -> Any:
    cur = usage
    for _ in range(2):
        if cur is None or isinstance(cur, UsageRecord):
            return cur
        for wrapper_key in ("usageMetadata", "usage_metadata", "usage"):
            inner = _get_field(cur, wrapper_key)
            if inner is not None and (isinstance(inner, Mapping) or hasattr(inner, "__dict__")):
                cur = inner
                break
        else:
            break
    return cur


def _extract_cached_tokens(usage: Any) -> int | None:
    top_cached = _as_int_nonbool(_get_field(usage, "cached_tokens"))
    if top_cached is not None:
        return top_cached
    for details_key in ("prompt_tokens_details", "input_tokens_details"):
        details = _get_field(usage, details_key)
        if details is not None:
            nested = _as_int_nonbool(_get_field(details, "cached_tokens"))
            if nested is not None:
                return nested
    anthropic_cached = _as_int_nonbool(_get_field(usage, "cache_read_input_tokens"))
    if anthropic_cached is not None:
        return anthropic_cached
    gemini_cached, _ = _first_int_field(
        usage, ("cachedContentTokenCount", "cached_content_token_count")
    )
    if gemini_cached is not None:
        return gemini_cached
    return None


def _coerce_usage_with_status(usage: Any) -> tuple[UsageRecord, bool]:
    if isinstance(usage, UsageRecord):
        if (
            usage.prompt_tokens < 0
            or usage.completion_tokens < 0
            or usage.total_tokens < 0
            or (usage.cached_tokens is not None and usage.cached_tokens < 0)
        ):
            return UsageRecord(prompt_tokens=0, completion_tokens=0, total_tokens=0), False
        return usage, True
    node = _unwrap_usage_node(usage)
    if node is None:
        return UsageRecord(prompt_tokens=0, completion_tokens=0, total_tokens=0), False

    prompt_val, prompt_key = _first_int_field(
        node,
        ("prompt_tokens", "input_tokens", "promptTokenCount", "prompt_token_count"),
    )
    comp_val, comp_key = _first_int_field(
        node,
        ("completion_tokens", "output_tokens", "candidatesTokenCount", "candidates_token_count"),
    )
    total_val, total_key = _first_int_field(
        node,
        ("total_tokens", "totalTokenCount", "total_token_count"),
    )
    cached_val = _extract_cached_tokens(node)

    recognized = any(
        x is not None for x in (prompt_val, comp_val, total_val, cached_val)
    )
    if not recognized:
        return UsageRecord(prompt_tokens=0, completion_tokens=0, total_tokens=0), False

    prompt_tokens = prompt_val or 0
    completion_tokens = comp_val or 0
    if comp_key in ("candidatesTokenCount", "candidates_token_count", None):
        thoughts_val, _ = _first_int_field(
            node, ("thoughtsTokenCount", "thoughts_token_count")
        )
        if thoughts_val is not None:
            completion_tokens += thoughts_val

    total_tokens = total_val if total_val is not None else (prompt_tokens + completion_tokens)
    return (
        UsageRecord(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cached_tokens=cached_val,
        ),
        True,
    )


def _coerce_usage(usage: Any) -> UsageRecord:
    rec, _ = _coerce_usage_with_status(usage)
    return rec


class _RunState:
    """Strictly run-scoped state guarded by an instance RLock."""

    def __init__(
        self,
        *,
        session_id: str | None = None,
        shadow: bool = False,
        max_turns: int | None = None,
        max_tool_calls: int | None = None,
        max_tokens: int | None = None,
        max_verify_bytes: int = DEFAULT_MAX_VERIFY_BYTES,
        tokenizer: Tokenizer | None = None,
    ) -> None:
        self.run_id = uuid.uuid4().hex
        self.session_id = session_id
        self.shadow = shadow
        self.max_turns = max_turns
        self.max_tool_calls = max_tool_calls
        self.max_tokens = max_tokens
        self.max_verify_bytes = max_verify_bytes
        self.tokenizer: Tokenizer = tokenizer or DefaultCharTokenizer()

        self._lock = threading.RLock()
        self._closed = False
        self._read_cache: dict[str, Any] = {}
        self._shadow_seen_reads: set[str] = set()
        self._parked_shapes: list[ShapedPayload] = []
        self._parked_views: list[VaultView] = []

        self._turns = 0
        self._tool_calls = 0

        self._raw_in_tok = 0
        self._shaped_in_tok = 0
        self._raw_out_tok = 0
        self._shaped_out_tok = 0

        self._provider_prompt_tok = 0
        self._provider_completion_tok = 0
        self._provider_total_tok = 0
        self._provider_cached_tok: int | None = None
        self._usage_events = 0

        self._api_ms = 0.0
        self._llm_ms = 0.0
        self._codec_ms = 0.0

        self._read_calls = 0
        self._dedup_hits = 0
        self._dedup_misses = 0
        self._shadow_duplicate_reads = 0
        self._cache_invalidations = 0

        self._fallback_count = 0
        self._verification_skipped_count = 0
        self._unrecognized_usage_calls = 0
        self._prefix_hash: str | None = None
        self._static_prefix_ratio: float | None = None
        self._cache_warnings: list[CacheLintWarning] = []

    def close(self) -> None:
        with self._lock:
            self._read_cache.clear()
            self._shadow_seen_reads.clear()
            for sp in self._parked_shapes:
                sp.parked_fields = None
            self._parked_shapes.clear()
            for vw in self._parked_views:
                vw.parked_paths.clear()
            self._parked_views.clear()
            self._closed = True

    def _check_tool_cap_locked(self) -> None:
        next_calls = self._tool_calls + 1
        if self.max_tool_calls is not None and next_calls > self.max_tool_calls:
            raise BudgetExceededError("max_tool_calls", self.max_tool_calls, next_calls)
        self._tool_calls = next_calls

    def _check_turn_cap_locked(self) -> None:
        next_turns = self._turns + 1
        if self.max_turns is not None and next_turns > self.max_turns:
            raise BudgetExceededError("max_turns", self.max_turns, next_turns)
        self._turns = next_turns

    def shape_input(
        self,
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
        max_verify_bytes: int | None = None,
        id_field: IdField | None = None,
        items_key: str | None = None,
        pinned_key_map: Mapping[str, str] | None = None,
    ) -> ShapedPayload:
        t0 = time.perf_counter()
        cap_bytes = max_verify_bytes if max_verify_bytes is not None else self.max_verify_bytes
        shaped = _codec_shape_input(
            data,
            focus_fields=focus_fields,
            always_include_keys=always_include_keys,
            output_schema=output_schema,
            output_mode=output_mode,
            editable_fields=editable_fields,
            expected_changed_fields=expected_changed_fields,
            expected_calls=expected_calls,
            cached_read_factor=cached_read_factor,
            shorten_output_keys=shorten_output_keys,
            keep_etag=keep_etag,
            normalize_dates=normalize_dates,
            protect_int64=protect_int64,
            max_table_cols=max_table_cols,
            min_table_rows=min_table_rows,
            max_verify_bytes=cap_bytes,
            shadow=self.shadow,
            id_field=id_field,
            run_id=self.run_id,
            items_key=items_key,
            pinned_key_map=pinned_key_map,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Estimate raw vs shaped input tokens
        try:
            raw_text = (
                data
                if isinstance(data, str)
                else serialize_json(data)
            )
        except Exception:
            raw_text = str(data)
        raw_tok = self.tokenizer.count_tokens(raw_text)
        # Note: in shadow mode, shaped_chars holds the hypothetical compacted length
        if self.shadow:
            shaped_tok = max(0, (shaped.shaped_chars + 3) // 4) if shaped.shaped_chars else 0
        else:
            shaped_text = (
                shaped.payload
                if isinstance(shaped.payload, str)
                else serialize_json(shaped.payload)
                if isinstance(shaped.payload, (dict, list))
                else str(shaped.payload)
            )
            shaped_tok = self.tokenizer.count_tokens(shaped_text)

        with self._lock:
            self._codec_ms += elapsed_ms
            self._raw_in_tok += raw_tok
            self._shaped_in_tok += shaped_tok
            if shaped.fallback_used:
                self._fallback_count += 1
            if shaped.verification_skipped:
                self._verification_skipped_count += 1
            if shaped.parked_fields is not None:
                self._parked_shapes.append(shaped)
        return shaped

    def build_prompt(
        self,
        *,
        static_blocks: Sequence[Any] = (),
        dynamic_blocks: Sequence[Any] = (),
        provider: ProviderKind = "generic",
        lint: bool = True,
        lint_ignore: Collection[str] | None = None,
        allow_patterns: Sequence[str] = (),
        shaped: ShapedPayload | None = None,
        format_hint: str | None = None,
        hint_placement: Literal["dynamic", "static"] = "dynamic",
    ) -> PromptResult:
        t0 = time.perf_counter()
        result = assemble_prompt(
            static_blocks=static_blocks,
            dynamic_blocks=dynamic_blocks,
            provider=provider,
            tokenizer=self.tokenizer,
            lint=lint,
            lint_ignore=lint_ignore,
            allow_patterns=allow_patterns,
            shaped=shaped,
            format_hint=format_hint,
            hint_placement=hint_placement,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self._codec_ms += elapsed_ms
            self._prefix_hash = result.prefix_hash
            self._static_prefix_ratio = result.static_prefix_ratio
            self._cache_warnings.extend(result.warnings)
        return result

    def rehydrate(
        self,
        llm_output: Any,
        shaped: ShapedPayload | None = None,
        *,
        reverse_key_map: dict[str, str] | None = None,
        mode: OutputMode = "full",
        id_field: IdField | None = None,
        strict: bool = False,
        unknown_keys: UnknownKeyPolicy = "aliases",
        recover_contracts: bool = True,
        missing_parked: MissingParkedPolicy = "reinsert",
        unknown_delta: UnknownDeltaPolicy = "drop",
        nested_id_fields: Mapping[str, IdField] | None = None,
    ) -> Any:
        t0 = time.perf_counter()
        if self.shadow and shaped is not None and shaped.shadow:
            # In shadow mode LLM saw raw payload; parse JSON cleanly if string without key-expansion
            res = _codec_rehydrate_detailed(
                llm_output,
                None,
                reverse_key_map={},
                mode="full",
                strict=strict,
                unknown_keys=unknown_keys,
                recover_contracts=recover_contracts,
            )
        else:
            res = _codec_rehydrate_detailed(
                llm_output,
                shaped,
                reverse_key_map=reverse_key_map,
                mode=mode,
                id_field=id_field,
                strict=strict,
                unknown_keys=unknown_keys,
                recover_contracts=recover_contracts,
                missing_parked=missing_parked,
                unknown_delta=unknown_delta,
                nested_id_fields=nested_id_fields,
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Estimate shaped output vs restored full output tokens
        shaped_out_text = (
            llm_output
            if isinstance(llm_output, str)
            else json.dumps(llm_output, ensure_ascii=False, default=str)
        )
        shaped_out_tok = self.tokenizer.count_tokens(shaped_out_text)
        try:
            full_out_text = (
                res.value
                if isinstance(res.value, str)
                else serialize_json(res.value)
            )
        except Exception:
            full_out_text = str(res.value)
        full_out_tok = self.tokenizer.count_tokens(full_out_text)

        with self._lock:
            self._codec_ms += elapsed_ms
            if res.fallback_used:
                self._fallback_count += 1
            else:
                self._shaped_out_tok += shaped_out_tok
                self._raw_out_tok += max(full_out_tok, shaped_out_tok)
        return res.value

    def record_turn(self) -> int:
        with self._lock:
            self._check_turn_cap_locked()
            return self._turns

    def record_usage(self, usage: Any, *, llm_ms: float | None = None) -> UsageRecord:
        rec, recognized = _coerce_usage_with_status(usage)
        with self._lock:
            self._check_turn_cap_locked()
            if not recognized:
                self._unrecognized_usage_calls += 1
                if self.max_tokens is not None:
                    raise BudgetExceededError(
                        "max_tokens", self.max_tokens, self._provider_total_tok
                    )
                if llm_ms is not None:
                    self._llm_ms += llm_ms
                return rec
            next_total = self._provider_total_tok + rec.total_tokens
            if self.max_tokens is not None and next_total > self.max_tokens:
                raise BudgetExceededError("max_tokens", self.max_tokens, next_total)
            self._provider_prompt_tok += rec.prompt_tokens
            self._provider_completion_tok += rec.completion_tokens
            self._provider_total_tok = next_total
            if rec.cached_tokens is not None:
                self._provider_cached_tok = (self._provider_cached_tok or 0) + rec.cached_tokens
            self._usage_events += 1
            if llm_ms is not None:
                self._llm_ms += llm_ms
        return rec

    def mark_write(self) -> None:
        with self._lock:
            self._read_cache.clear()
            self._shadow_seen_reads.clear()
            self._cache_invalidations += 1

    def wrap_read(
        self,
        fn: F,
        *,
        name: str | None = None,
        volatile: bool = False,
    ) -> F:
        tool_name: str = name if name is not None else str(getattr(fn, "__name__", "read_tool"))

        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def _async_read(*args: Any, **kwargs: Any) -> Any:
                key = _canonical_call_key(tool_name, args, kwargs)
                with self._lock:
                    self._check_tool_cap_locked()
                    self._read_calls += 1
                    if not volatile and not self.shadow and key in self._read_cache:
                        self._dedup_hits += 1
                        return copy.deepcopy(self._read_cache[key])
                    if not volatile and self.shadow:
                        if key in self._shadow_seen_reads:
                            self._shadow_duplicate_reads += 1
                        else:
                            self._shadow_seen_reads.add(key)
                    self._dedup_misses += 1

                t0 = time.perf_counter()
                result = await fn(*args, **kwargs)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                with self._lock:
                    self._api_ms += elapsed_ms
                    if not volatile and not self.shadow:
                        self._read_cache[key] = copy.deepcopy(result)
                return result

            return cast(F, _async_read)

        @functools.wraps(fn)
        def _sync_read(*args: Any, **kwargs: Any) -> Any:
            key = _canonical_call_key(tool_name, args, kwargs)
            with self._lock:
                self._check_tool_cap_locked()
                self._read_calls += 1
                if not volatile and not self.shadow and key in self._read_cache:
                    self._dedup_hits += 1
                    return copy.deepcopy(self._read_cache[key])
                if not volatile and self.shadow:
                    if key in self._shadow_seen_reads:
                        self._shadow_duplicate_reads += 1
                    else:
                        self._shadow_seen_reads.add(key)
                self._dedup_misses += 1

            t0 = time.perf_counter()
            result = fn(*args, **kwargs)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self._api_ms += elapsed_ms
                if not volatile and not self.shadow:
                    self._read_cache[key] = copy.deepcopy(result)
            return result

        return cast(F, _sync_read)

    def wrap_write(self, fn: F, *, name: str | None = None) -> F:
        del name

        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def _async_write(*args: Any, **kwargs: Any) -> Any:
                with self._lock:
                    self._check_tool_cap_locked()
                t0 = time.perf_counter()
                try:
                    return await fn(*args, **kwargs)
                finally:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    with self._lock:
                        self._api_ms += elapsed_ms
                        self.mark_write()

            return cast(F, _async_write)

        @functools.wraps(fn)
        def _sync_write(*args: Any, **kwargs: Any) -> Any:
            with self._lock:
                self._check_tool_cap_locked()
            t0 = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                with self._lock:
                    self._api_ms += elapsed_ms
                    self.mark_write()

        return cast(F, _sync_write)

    def expose(
        self,
        data: Any,
        *,
        intent: IntentKind = "decide",
        risk: RiskKind = "medium",
        tier: TierKind | None = None,
        focus_fields: Sequence[str] = (),
        must_see: Sequence[str] = (),
        policy: DisclosurePolicy | None = None,
        scalar_inline_max_tokens: int = 8,
        max_manifest_entries: int = 64,
        preview_chars: int = 48,
        now: datetime | None = None,
        derive: Mapping[str, Callable[[Any], Any]] | None = None,
        gate: Callable[[Any], Any] | None = None,
        baseline: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
        policy_text: str = "",
        user_message: str = "",
        field_docs: Mapping[str, str] | None = None,
        reveal_when: Mapping[str, Callable[[Any], bool]] | None = None,
        max_promoted_flags: int = 5,
        affinity_store: AffinityStore | None = None,
        keep_etag: bool = False,
        items_key: str | None = None,
        id_field: IdField | None = None,
        max_verify_bytes: int | None = None,
        resolver: Callable[[str], Any] | None = None,
    ) -> VaultView:
        t0 = time.perf_counter()
        pol = policy or DisclosurePolicy()
        cap_bytes = max_verify_bytes if max_verify_bytes is not None else self.max_verify_bytes

        fp = ""
        promoted_all: list[str] = []
        seen_promo: set[str] = set()
        scout_notes: list[str] = []
        if isinstance(data, (dict, list)):
            try:
                fp = schema_fingerprint(data)
                scout_rep = run_scouts(
                    data,
                    policy=pol,
                    baseline=baseline,
                    policy_text=policy_text,
                    user_message=user_message,
                    field_docs=field_docs,
                    reveal_when=reveal_when,
                    max_promoted_flags=max_promoted_flags,
                )
                scout_notes.extend(scout_rep.warnings)
                for p in scout_rep.promoted_paths:
                    if p not in seen_promo:
                        seen_promo.add(p)
                        promoted_all.append(p)
                if affinity_store is not None:
                    aff_paths = affinity_store.get_promoted(
                        fp,
                        limit=max_promoted_flags,
                        policy=pol,
                    )
                    for p in aff_paths:
                        if p not in seen_promo:
                            seen_promo.add(p)
                            promoted_all.append(p)
            except Exception:
                # Cycle or uninspectable container will be handled fail-open by plan_exposure
                fp = ""

        view = plan_exposure(
            data,
            intent=intent,
            risk=risk,
            tier=tier,
            focus_fields=focus_fields,
            must_see=must_see,
            promoted_paths=promoted_all,
            policy=pol,
            scalar_inline_max_tokens=scalar_inline_max_tokens,
            max_manifest_entries=max_manifest_entries,
            preview_chars=preview_chars,
            now=now,
            derive=derive,
            gate=gate,
            keep_etag=keep_etag,
            items_key=items_key,
            id_field=id_field,
            max_verify_bytes=cap_bytes,
            resolver=resolver,
            schema_fingerprint=fp,
        )
        if scout_notes:
            view.warnings = tuple(list(view.warnings) + scout_notes)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        try:
            raw_text = data if isinstance(data, str) else serialize_json(data)
        except Exception:
            raw_text = str(data)
        raw_tok = self.tokenizer.count_tokens(raw_text)
        exposed_text = "\n".join(
            part for part in (view.inline_text, view.facts_text, view.manifest_text) if part
        )
        shaped_tok = self.tokenizer.count_tokens(exposed_text)

        with self._lock:
            self._codec_ms += elapsed_ms
            self._raw_in_tok += raw_tok
            self._shaped_in_tok += shaped_tok
            if view.fallback_used:
                self._fallback_count += 1
            if "verification_skipped" in view.notes:
                self._verification_skipped_count += 1
            if view.parked_paths:
                self._parked_views.append(view)
        return view

    def build_decision_prompt(
        self,
        view: VaultView,
        spec: DecisionSpec,
        *,
        static_blocks: Sequence[Any] = (),
        dynamic_blocks: Sequence[Any] = (),
        provider: ProviderKind = "generic",
        lint: bool = True,
        lint_ignore: Collection[str] | None = None,
        allow_patterns: Sequence[str] = (),
        policy_text: str = "",
        user_message: str = "",
        include_probe_hint: bool | None = None,
    ) -> PromptResult:
        t0 = time.perf_counter()
        result = _dec_build_prompt(
            view,
            spec,
            static_blocks=static_blocks,
            dynamic_blocks=dynamic_blocks,
            provider=provider,
            tokenizer=self.tokenizer,
            lint=lint,
            lint_ignore=lint_ignore,
            allow_patterns=allow_patterns,
            policy_text=policy_text,
            user_message=user_message,
            include_probe_hint=include_probe_hint,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self._codec_ms += elapsed_ms
            self._prefix_hash = result.prefix_hash
            self._static_prefix_ratio = result.static_prefix_ratio
            self._cache_warnings.extend(result.warnings)
        return result

    def build_explanation_prompt(
        self,
        view: VaultView,
        decision: DecisionResult,
        *,
        static_blocks: Sequence[Any] = (),
        spec: DecisionSpec | None = None,
        policy_text: str = "",
        provider: ProviderKind = "generic",
        lint: bool = True,
        lint_ignore: Collection[str] | None = None,
        allow_patterns: Sequence[str] = (),
        user_message: str = "Explain this decision concisely citing the verified evidence IDs.",
        include_probe_hint: bool | None = None,
    ) -> PromptResult:
        t0 = time.perf_counter()
        result = _dec_build_explanation(
            view,
            decision,
            static_blocks=static_blocks,
            spec=spec,
            policy_text=policy_text,
            provider=provider,
            tokenizer=self.tokenizer,
            lint=lint,
            lint_ignore=lint_ignore,
            allow_patterns=allow_patterns,
            user_message=user_message,
            include_probe_hint=include_probe_hint,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self._codec_ms += elapsed_ms
            self._prefix_hash = result.prefix_hash
            self._static_prefix_ratio = result.static_prefix_ratio
            self._cache_warnings.extend(result.warnings)
        return result

    def fulfill_probe(
        self,
        view: VaultView,
        probe_requests: Any,
        *,
        policy: DisclosurePolicy | None = None,
        resolver: Callable[[str], Any] | None = None,
        max_probe_rounds: int = 1,
        strict: bool = False,
    ) -> ProbeResult:
        t0 = time.perf_counter()
        res = _dec_fulfill_probe(
            view,
            probe_requests,
            policy=policy,
            resolver=resolver,
            max_probe_rounds=max_probe_rounds,
            strict=strict,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self._codec_ms += elapsed_ms
            if res.fallback_used:
                self._fallback_count += 1
        return res

    def parse_decision(
        self,
        llm_output: Any,
        view: VaultView,
        spec: DecisionSpec,
        *,
        strict: bool = False,
        affinity_store: AffinityStore | None = None,
    ) -> DecisionResult:
        t0 = time.perf_counter()
        res = _dec_parse(llm_output, view, spec, strict=strict)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        raw_out_str = (
            llm_output
            if isinstance(llm_output, str)
            else serialize_json(llm_output)
            if isinstance(llm_output, (dict, list))
            else str(llm_output)
        )
        shaped_out_tok = self.tokenizer.count_tokens(raw_out_str)
        rendered_tok = self.tokenizer.count_tokens(res.text or raw_out_str)

        with self._lock:
            self._codec_ms += elapsed_ms
            if res.fallback_used:
                self._fallback_count += 1
            else:
                self._shaped_out_tok += shaped_out_tok
                self._raw_out_tok += max(rendered_tok, shaped_out_tok)

        if (
            affinity_store is not None
            and view.schema_fingerprint
            and res.status == "READY"
            and res.evidence_verified
        ):
            cited_paths = [
                view.evidence_by_id[eid].path
                for eid in res.ev
                if eid in view.evidence_by_id
            ]
            cited_paths.extend(view.probed_paths)
            affinity_store.record_outcome(
                view.schema_fingerprint,
                cited_paths,
                all_paths=list(view.ledger.visible.keys()) + list(view.ledger.parked),
                policy=view.policy,
            )
        return res

    def report(self) -> RunReport:
        with self._lock:
            return RunReport(
                session_id=self.session_id,
                run_id=self.run_id,
                shadow=self.shadow,
                turns=self._turns,
                tool_calls=self._tool_calls,
                estimated=EstimatedSavings(
                    tokenizer=self.tokenizer.name,
                    raw_input_tokens=self._raw_in_tok,
                    shaped_input_tokens=self._shaped_in_tok,
                    input_tokens_saved=max(0, self._raw_in_tok - self._shaped_in_tok),
                    raw_output_tokens=self._raw_out_tok,
                    shaped_output_tokens=self._shaped_out_tok,
                    output_tokens_saved=max(0, self._raw_out_tok - self._shaped_out_tok),
                ),
                provider_usage=ProviderUsageSummary(
                    prompt_tokens=self._provider_prompt_tok,
                    completion_tokens=self._provider_completion_tok,
                    total_tokens=self._provider_total_tok,
                    cached_tokens=self._provider_cached_tok,
                    usage_events=self._usage_events,
                ),
                latency_ms=LatencyBreakdown(
                    api_ms=round(self._api_ms, 3),
                    llm_ms=round(self._llm_ms, 3),
                    codec_ms=round(self._codec_ms, 3),
                ),
                dedup=DedupSummary(
                    read_calls=self._read_calls,
                    dedup_hits=self._dedup_hits,
                    dedup_misses=self._dedup_misses,
                    shadow_duplicate_reads=self._shadow_duplicate_reads,
                    cache_invalidations=self._cache_invalidations,
                ),
                fallback_count=self._fallback_count,
                verification_skipped_count=self._verification_skipped_count,
                prefix_hash=self._prefix_hash,
                static_prefix_ratio=self._static_prefix_ratio,
                cache_warnings=list(self._cache_warnings),
                unrecognized_usage_calls=self._unrecognized_usage_calls,
            )


class _BaseRun:
    """Shared public methods for Run and AsyncRun."""

    def __init__(
        self,
        *,
        session_id: str | None = None,
        shadow: bool = False,
        max_turns: int | None = None,
        max_tool_calls: int | None = None,
        max_tokens: int | None = None,
        max_verify_bytes: int = DEFAULT_MAX_VERIFY_BYTES,
        tokenizer: Tokenizer | None = None,
    ) -> None:
        self._state = _RunState(
            session_id=session_id,
            shadow=shadow,
            max_turns=max_turns,
            max_tool_calls=max_tool_calls,
            max_tokens=max_tokens,
            max_verify_bytes=max_verify_bytes,
            tokenizer=tokenizer,
        )

    @property
    def run_id(self) -> str:
        return self._state.run_id

    @property
    def session_id(self) -> str | None:
        return self._state.session_id

    @property
    def shadow(self) -> bool:
        return self._state.shadow

    def shape_input(
        self,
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
        max_verify_bytes: int | None = None,
        id_field: IdField | None = None,
        items_key: str | None = None,
        pinned_key_map: Mapping[str, str] | None = None,
    ) -> ShapedPayload:
        return self._state.shape_input(
            data,
            focus_fields=focus_fields,
            always_include_keys=always_include_keys,
            output_schema=output_schema,
            output_mode=output_mode,
            editable_fields=editable_fields,
            expected_changed_fields=expected_changed_fields,
            expected_calls=expected_calls,
            cached_read_factor=cached_read_factor,
            shorten_output_keys=shorten_output_keys,
            keep_etag=keep_etag,
            normalize_dates=normalize_dates,
            protect_int64=protect_int64,
            max_table_cols=max_table_cols,
            min_table_rows=min_table_rows,
            max_verify_bytes=max_verify_bytes,
            id_field=id_field,
            items_key=items_key,
            pinned_key_map=pinned_key_map,
        )

    def build_prompt(
        self,
        *,
        static_blocks: Sequence[Any] = (),
        dynamic_blocks: Sequence[Any] = (),
        provider: ProviderKind = "generic",
        lint: bool = True,
        lint_ignore: Collection[str] | None = None,
        allow_patterns: Sequence[str] = (),
        shaped: ShapedPayload | None = None,
        format_hint: str | None = None,
        hint_placement: Literal["dynamic", "static"] = "dynamic",
    ) -> PromptResult:
        return self._state.build_prompt(
            static_blocks=static_blocks,
            dynamic_blocks=dynamic_blocks,
            provider=provider,
            lint=lint,
            lint_ignore=lint_ignore,
            allow_patterns=allow_patterns,
            shaped=shaped,
            format_hint=format_hint,
            hint_placement=hint_placement,
        )

    def rehydrate(
        self,
        llm_output: Any,
        shaped: ShapedPayload | None = None,
        *,
        reverse_key_map: dict[str, str] | None = None,
        mode: OutputMode = "full",
        id_field: IdField | None = None,
        strict: bool = False,
        unknown_keys: UnknownKeyPolicy = "aliases",
        recover_contracts: bool = True,
        missing_parked: MissingParkedPolicy = "reinsert",
        unknown_delta: UnknownDeltaPolicy = "drop",
        nested_id_fields: Mapping[str, IdField] | None = None,
    ) -> Any:
        return self._state.rehydrate(
            llm_output,
            shaped,
            reverse_key_map=reverse_key_map,
            mode=mode,
            id_field=id_field,
            strict=strict,
            unknown_keys=unknown_keys,
            recover_contracts=recover_contracts,
            missing_parked=missing_parked,
            unknown_delta=unknown_delta,
            nested_id_fields=nested_id_fields,
        )

    def record_turn(self) -> int:
        return self._state.record_turn()

    def record_usage(self, usage: Any, *, llm_ms: float | None = None) -> UsageRecord:
        return self._state.record_usage(usage, llm_ms=llm_ms)

    def mark_write(self) -> None:
        self._state.mark_write()

    def wrap_read(
        self,
        fn: F,
        *,
        name: str | None = None,
        volatile: bool = False,
    ) -> F:
        return self._state.wrap_read(fn, name=name, volatile=volatile)

    def wrap_write(self, fn: F, *, name: str | None = None) -> F:
        return self._state.wrap_write(fn, name=name)

    def expose(
        self,
        data: Any,
        *,
        intent: IntentKind = "decide",
        risk: RiskKind = "medium",
        tier: TierKind | None = None,
        focus_fields: Sequence[str] = (),
        must_see: Sequence[str] = (),
        policy: DisclosurePolicy | None = None,
        scalar_inline_max_tokens: int = 8,
        max_manifest_entries: int = 64,
        preview_chars: int = 48,
        now: datetime | None = None,
        derive: Mapping[str, Callable[[Any], Any]] | None = None,
        gate: Callable[[Any], Any] | None = None,
        baseline: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
        policy_text: str = "",
        user_message: str = "",
        field_docs: Mapping[str, str] | None = None,
        reveal_when: Mapping[str, Callable[[Any], bool]] | None = None,
        max_promoted_flags: int = 5,
        affinity_store: AffinityStore | None = None,
        keep_etag: bool = False,
        items_key: str | None = None,
        id_field: IdField | None = None,
        max_verify_bytes: int | None = None,
        resolver: Callable[[str], Any] | None = None,
    ) -> VaultView:
        return self._state.expose(
            data,
            intent=intent,
            risk=risk,
            tier=tier,
            focus_fields=focus_fields,
            must_see=must_see,
            policy=policy,
            scalar_inline_max_tokens=scalar_inline_max_tokens,
            max_manifest_entries=max_manifest_entries,
            preview_chars=preview_chars,
            now=now,
            derive=derive,
            gate=gate,
            baseline=baseline,
            policy_text=policy_text,
            user_message=user_message,
            field_docs=field_docs,
            reveal_when=reveal_when,
            max_promoted_flags=max_promoted_flags,
            affinity_store=affinity_store,
            keep_etag=keep_etag,
            items_key=items_key,
            id_field=id_field,
            max_verify_bytes=max_verify_bytes,
            resolver=resolver,
        )

    def build_decision_prompt(
        self,
        view: VaultView,
        spec: DecisionSpec,
        *,
        static_blocks: Sequence[Any] = (),
        dynamic_blocks: Sequence[Any] = (),
        provider: ProviderKind = "generic",
        lint: bool = True,
        lint_ignore: Collection[str] | None = None,
        allow_patterns: Sequence[str] = (),
        policy_text: str = "",
        user_message: str = "",
        include_probe_hint: bool | None = None,
    ) -> PromptResult:
        return self._state.build_decision_prompt(
            view,
            spec,
            static_blocks=static_blocks,
            dynamic_blocks=dynamic_blocks,
            provider=provider,
            lint=lint,
            lint_ignore=lint_ignore,
            allow_patterns=allow_patterns,
            policy_text=policy_text,
            user_message=user_message,
            include_probe_hint=include_probe_hint,
        )

    def build_explanation_prompt(
        self,
        view: VaultView,
        decision: DecisionResult,
        *,
        static_blocks: Sequence[Any] = (),
        spec: DecisionSpec | None = None,
        policy_text: str = "",
        provider: ProviderKind = "generic",
        lint: bool = True,
        lint_ignore: Collection[str] | None = None,
        allow_patterns: Sequence[str] = (),
        user_message: str = "Explain this decision concisely citing the verified evidence IDs.",
        include_probe_hint: bool | None = None,
    ) -> PromptResult:
        return self._state.build_explanation_prompt(
            view,
            decision,
            static_blocks=static_blocks,
            spec=spec,
            policy_text=policy_text,
            provider=provider,
            lint=lint,
            lint_ignore=lint_ignore,
            allow_patterns=allow_patterns,
            user_message=user_message,
            include_probe_hint=include_probe_hint,
        )

    def fulfill_probe(
        self,
        view: VaultView,
        probe_requests: Any,
        *,
        policy: DisclosurePolicy | None = None,
        resolver: Callable[[str], Any] | None = None,
        max_probe_rounds: int = 1,
        strict: bool = False,
    ) -> ProbeResult:
        return self._state.fulfill_probe(
            view,
            probe_requests,
            policy=policy,
            resolver=resolver,
            max_probe_rounds=max_probe_rounds,
            strict=strict,
        )

    def parse_decision(
        self,
        llm_output: Any,
        view: VaultView,
        spec: DecisionSpec,
        *,
        strict: bool = False,
        affinity_store: AffinityStore | None = None,
    ) -> DecisionResult:
        return self._state.parse_decision(
            llm_output,
            view,
            spec,
            strict=strict,
            affinity_store=affinity_store,
        )

    def report(self) -> RunReport:
        return self._state.report()

    def close(self) -> None:
        self._state.close()


class Run(_BaseRun):
    """Synchronous explicit-scope Run context manager."""

    def __enter__(self) -> Run:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def decide_loop(
        self,
        view: VaultView,
        spec: DecisionSpec,
        call_llm: Callable[[PromptResult], Any],
        *,
        static_blocks: Sequence[Any] = (),
        policy_text: str = "",
        user_message: str = "",
        provider: ProviderKind = "generic",
        lint: bool = True,
        lint_ignore: Collection[str] | None = None,
        allow_patterns: Sequence[str] = (),
        resolver: Callable[[str], Any] | None = None,
        strict: bool = False,
        affinity_store: AffinityStore | None = None,
        include_probe_hint: bool | None = None,
    ) -> DecisionResult:
        """Execute bounded 1-round @probe -> @decision loop synchronously inside this Run."""
        if view.gate_short_circuit:
            return self.parse_decision("", view, spec, strict=strict, affinity_store=affinity_store)

        dyn_extra: list[Any] = []
        max_attempts = max(1, spec.max_probe_rounds + 1)
        for _ in range(max_attempts):
            self.record_turn()
            prompt = self.build_decision_prompt(
                view,
                spec,
                static_blocks=static_blocks,
                dynamic_blocks=dyn_extra,
                provider=provider,
                lint=lint,
                lint_ignore=lint_ignore,
                allow_patterns=allow_patterns,
                policy_text=policy_text,
                user_message=user_message,
                include_probe_hint=include_probe_hint,
            )
            raw_resp = call_llm(prompt)
            result = self.parse_decision(
                raw_resp, view, spec, strict=strict, affinity_store=affinity_store
            )
            if result.status != "NEEDS_CONTEXT":
                return result
            if result.widen_all:
                return result
            probe_res = self.fulfill_probe(
                view,
                result.probe_requests,
                policy=view.policy,
                resolver=resolver,
                max_probe_rounds=spec.max_probe_rounds,
                strict=strict,
            )
            if probe_res.dynamic_block:
                dyn_extra.append(probe_res.dynamic_block)
            elif probe_res.fallback_reason == "max_probe_rounds_exceeded":
                return DecisionResult(
                    status="ABSTAIN",
                    probe_requests=result.probe_requests,
                    abstain_reasons=("max_probe_rounds_exceeded",),
                )
        return DecisionResult(
            status="ABSTAIN",
            abstain_reasons=("max_probe_rounds_exceeded",),
        )


class AsyncRun(_BaseRun):
    """Asynchronous explicit-scope Run context manager with full sync/async parity."""

    async def __aenter__(self) -> AsyncRun:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    async def decide_loop(
        self,
        view: VaultView,
        spec: DecisionSpec,
        call_llm: Callable[[PromptResult], Awaitable[Any] | Any],
        *,
        static_blocks: Sequence[Any] = (),
        policy_text: str = "",
        user_message: str = "",
        provider: ProviderKind = "generic",
        lint: bool = True,
        lint_ignore: Collection[str] | None = None,
        allow_patterns: Sequence[str] = (),
        resolver: Callable[[str], Any] | None = None,
        strict: bool = False,
        affinity_store: AffinityStore | None = None,
        include_probe_hint: bool | None = None,
    ) -> DecisionResult:
        """Execute bounded 1-round @probe -> @decision loop asynchronously inside this AsyncRun."""
        if view.gate_short_circuit:
            return self.parse_decision("", view, spec, strict=strict, affinity_store=affinity_store)

        dyn_extra: list[Any] = []
        max_attempts = max(1, spec.max_probe_rounds + 1)
        for _ in range(max_attempts):
            self.record_turn()
            prompt = self.build_decision_prompt(
                view,
                spec,
                static_blocks=static_blocks,
                dynamic_blocks=dyn_extra,
                provider=provider,
                lint=lint,
                lint_ignore=lint_ignore,
                allow_patterns=allow_patterns,
                policy_text=policy_text,
                user_message=user_message,
                include_probe_hint=include_probe_hint,
            )
            maybe_awaitable = call_llm(prompt)
            raw_resp = (
                await maybe_awaitable
                if inspect.isawaitable(maybe_awaitable)
                else maybe_awaitable
            )
            result = self.parse_decision(
                raw_resp, view, spec, strict=strict, affinity_store=affinity_store
            )
            if result.status != "NEEDS_CONTEXT":
                return result
            if result.widen_all:
                return result
            probe_res = self.fulfill_probe(
                view,
                result.probe_requests,
                policy=view.policy,
                resolver=resolver,
                max_probe_rounds=spec.max_probe_rounds,
                strict=strict,
            )
            if probe_res.dynamic_block:
                dyn_extra.append(probe_res.dynamic_block)
            elif probe_res.fallback_reason == "max_probe_rounds_exceeded":
                return DecisionResult(
                    status="ABSTAIN",
                    probe_requests=result.probe_requests,
                    abstain_reasons=("max_probe_rounds_exceeded",),
                )
        return DecisionResult(
            status="ABSTAIN",
            abstain_reasons=("max_probe_rounds_exceeded",),
        )
