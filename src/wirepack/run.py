"""Explicit-scope Run & AsyncRun orchestrators with zero ambient global state."""

from __future__ import annotations

import copy
import functools
import inspect
import json
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from typing import Any, TypeVar, cast

from wirepack.cache.prefix import assemble_prompt
from wirepack.codec.input import serialize_json
from wirepack.codec.input import shape_input as _codec_shape_input
from wirepack.codec.output import rehydrate_detailed as _codec_rehydrate_detailed
from wirepack.metrics import (
    DedupSummary,
    EstimatedSavings,
    LatencyBreakdown,
    ProviderUsageSummary,
    RunReport,
)
from wirepack.types import (
    DEFAULT_MAX_VERIFY_BYTES,
    BudgetExceededError,
    CacheLintWarning,
    DefaultCharTokenizer,
    OutputMode,
    PromptResult,
    ProviderKind,
    ShapedPayload,
    Tokenizer,
    UsageRecord,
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
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _extract_cached_tokens(usage: Any) -> int | None:
    top_cached = _get_field(usage, "cached_tokens")
    if top_cached is not None:
        return int(top_cached)
    for details_key in ("prompt_tokens_details", "input_tokens_details"):
        details = _get_field(usage, details_key)
        if details is not None:
            nested = _get_field(details, "cached_tokens")
            if nested is not None:
                return int(nested)
    anthropic_cached = _get_field(usage, "cache_read_input_tokens")
    if anthropic_cached is not None:
        return int(anthropic_cached)
    return None


def _coerce_usage(usage: Any) -> UsageRecord:
    if isinstance(usage, UsageRecord):
        return usage
    prompt_tokens = int(
        _get_field(usage, "prompt_tokens") or _get_field(usage, "input_tokens") or 0
    )
    completion_tokens = int(
        _get_field(usage, "completion_tokens") or _get_field(usage, "output_tokens") or 0
    )
    total_raw = _get_field(usage, "total_tokens")
    total_tokens = int(total_raw) if total_raw is not None else (prompt_tokens + completion_tokens)
    return UsageRecord(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cached_tokens=_extract_cached_tokens(usage),
    )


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
        output_schema: Any = None,
        shorten_output_keys: bool = True,
        keep_etag: bool = False,
        normalize_dates: bool = False,
        protect_int64: bool = True,
        max_table_cols: int = 15,
        min_table_rows: int = 3,
        max_verify_bytes: int | None = None,
        id_field: str | None = None,
    ) -> ShapedPayload:
        t0 = time.perf_counter()
        cap_bytes = max_verify_bytes if max_verify_bytes is not None else self.max_verify_bytes
        shaped = _codec_shape_input(
            data,
            focus_fields=focus_fields,
            output_schema=output_schema,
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
    ) -> PromptResult:
        t0 = time.perf_counter()
        result = assemble_prompt(
            static_blocks=static_blocks,
            dynamic_blocks=dynamic_blocks,
            provider=provider,
            tokenizer=self.tokenizer,
            lint=lint,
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
        id_field: str | None = None,
        strict: bool = False,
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
            )
        else:
            res = _codec_rehydrate_detailed(
                llm_output,
                shaped,
                reverse_key_map=reverse_key_map,
                mode=mode,
                id_field=id_field,
                strict=strict,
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
        rec = _coerce_usage(usage)
        with self._lock:
            self._check_turn_cap_locked()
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
        output_schema: Any = None,
        shorten_output_keys: bool = True,
        keep_etag: bool = False,
        normalize_dates: bool = False,
        protect_int64: bool = True,
        max_table_cols: int = 15,
        min_table_rows: int = 3,
        max_verify_bytes: int | None = None,
        id_field: str | None = None,
    ) -> ShapedPayload:
        return self._state.shape_input(
            data,
            focus_fields=focus_fields,
            output_schema=output_schema,
            shorten_output_keys=shorten_output_keys,
            keep_etag=keep_etag,
            normalize_dates=normalize_dates,
            protect_int64=protect_int64,
            max_table_cols=max_table_cols,
            min_table_rows=min_table_rows,
            max_verify_bytes=max_verify_bytes,
            id_field=id_field,
        )

    def build_prompt(
        self,
        *,
        static_blocks: Sequence[Any] = (),
        dynamic_blocks: Sequence[Any] = (),
        provider: ProviderKind = "generic",
        lint: bool = True,
    ) -> PromptResult:
        return self._state.build_prompt(
            static_blocks=static_blocks,
            dynamic_blocks=dynamic_blocks,
            provider=provider,
            lint=lint,
        )

    def rehydrate(
        self,
        llm_output: Any,
        shaped: ShapedPayload | None = None,
        *,
        reverse_key_map: dict[str, str] | None = None,
        mode: OutputMode = "full",
        id_field: str | None = None,
        strict: bool = False,
    ) -> Any:
        return self._state.rehydrate(
            llm_output,
            shaped,
            reverse_key_map=reverse_key_map,
            mode=mode,
            id_field=id_field,
            strict=strict,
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


class AsyncRun(_BaseRun):
    """Asynchronous explicit-scope Run context manager with full sync/async parity."""

    async def __aenter__(self) -> AsyncRun:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
