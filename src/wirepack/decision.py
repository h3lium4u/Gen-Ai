"""Decision Compiler, @probe Protocol, Evidence Verification, Renderer & Wilson Audit."""

from __future__ import annotations

import copy
import math
import re
import string
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Literal

from wirepack.cache.prefix import assemble_prompt
from wirepack.codec._identity import _RehydrateCtx
from wirepack.codec.input import serialize_json
from wirepack.codec.output import _parse_llm_json
from wirepack.types import (
    BudgetExceededError,
    PromptResult,
    ProviderKind,
    RehydrationError,
    Tokenizer,
    WirepackError,
)
from wirepack.vault import (
    _MISSING,
    DisclosureDeniedError,
    DisclosurePolicy,
    EvidenceItem,
    ExposureLedger,
    VaultView,
    _flatten_leaf_paths,
    _set_nested_path,
    _to_exact_decimal,
    is_path_denied,
    resolve_path,
    scrub_payload,
)

DecisionStatus = Literal["READY", "NEEDS_CONTEXT", "ABSTAIN"]
OnUnresolvedPolicy = Literal["abstain", "widen_all", "error"]
ReasoningMode = Literal["none", "draft"]

_KEY_VAL_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_.\-]*)\s*=\s*(.*)$")
_DOLLAR_PLACEHOLDER_RE = re.compile(r"\$\{([A-Za-z0-9_.\-]+)(?::([^}]+))?\}")
_EVIDENCE_ID_RE = re.compile(r"^E\d+$")
_SIMPLE_FIELD_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")


class TemplateRenderError(WirepackError):
    """Raised fail-closed when a caller template has invalid syntax or unresolvable slots."""


@dataclass(frozen=True)
class NumRange:
    """Inclusive Decimal bounds (and optional scale) for numeric decision slots."""

    min_val: Decimal | int | str | None = None
    max_val: Decimal | int | str | None = None
    scale: int | None = None

    def min_decimal(self) -> Decimal | None:
        if self.min_val is None:
            return None
        d = _to_exact_decimal(self.min_val)
        if d is None:
            raise ValueError(f"Invalid NumRange min_val: {self.min_val!r}")
        return d

    def max_decimal(self) -> Decimal | None:
        if self.max_val is None:
            return None
        d = _to_exact_decimal(self.max_val)
        if d is None:
            raise ValueError(f"Invalid NumRange max_val: {self.max_val!r}")
        return d


@dataclass(frozen=True)
class DecisionSpec:
    """Deterministic verdict contract for structured GenAI decisions."""

    actions: tuple[str, ...]
    numbers: Mapping[str, NumRange] = field(default_factory=dict)
    reasons: Mapping[str, str] = field(default_factory=dict)
    required_evidence: tuple[str, ...] = ()
    allow_other_chars: int = 0
    reasoning: ReasoningMode = "none"
    max_probe_rounds: int = 1
    on_unresolved: OnUnresolvedPolicy = "abstain"


@dataclass(frozen=True)
class ProbeResult:
    """Result of executing a @probe round against parked RAM and/or caller resolver."""

    disclosed: dict[str, Any] = field(default_factory=dict)
    blocked: tuple[str, ...] = ()
    denied: tuple[str, ...] = ()
    new_evidence: tuple[EvidenceItem, ...] = ()
    dynamic_block: str = ""
    fallback_used: bool = False
    fallback_reason: str | None = None
    bytes_used: int = 0


@dataclass(frozen=True)
class DecisionResult:
    """Validated, evidence-grounded decision with deterministic rendered rationale."""

    status: DecisionStatus
    action: str | None = None
    reasons: tuple[str, ...] = ()
    numbers: dict[str, Decimal] = field(default_factory=dict)
    ev: tuple[str, ...] = ()
    other: str = ""
    text: str = ""
    evidence_verified: bool = True
    dropped_evidence_refs: tuple[str, ...] = ()
    abstain_reasons: tuple[str, ...] = ()
    probe_requests: tuple[str, ...] = ()
    widen_all: bool = False
    fallback_used: bool = False
    fallback_reason: str | None = None
    notes: tuple[str, ...] = ()


def build_decision_instruction(
    spec: DecisionSpec,
    *,
    include_probe_hint: bool = True,
) -> str:
    """Build deterministic static instructions for @decision and optional @probe output."""
    lines: list[str] = [
        "Decision Output Contract:",
        f"- Allowed actions: {', '.join(spec.actions)}",
    ]
    if spec.numbers:
        bounds: list[str] = []
        for k in sorted(spec.numbers.keys()):
            rng = spec.numbers[k]
            lo = rng.min_val if rng.min_val is not None else "-inf"
            hi = rng.max_val if rng.max_val is not None else "+inf"
            bounds.append(f"{k}[{lo}..{hi}]")
        lines.append(f"- Numeric slots: {', '.join(bounds)}")
    if spec.reasons:
        lines.append(f"- Allowed reason codes: {', '.join(sorted(spec.reasons.keys()))}")
    if spec.required_evidence:
        lines.append(f"- Required evidence paths: {', '.join(spec.required_evidence)}")
    if spec.allow_other_chars > 0:
        lines.append(f"- Optional 'other' note max {spec.allow_other_chars} chars.")
    if spec.reasoning == "draft":
        lines.append(
            "- First write <=3 ultra-brief Chain-of-Draft bullet thoughts (<=8 words each), "
            "then emit the final @decision or @probe block."
        )
    if include_probe_hint:
        lines.extend(
            [
                "Reply with either a @decision block or a @probe block (not both):",
                "@decision",
                "action=<ACTION>",
                "reasons=<CODE1,CODE2>",
                "ev=<E1,E2>",
                "Or if pivotal parked/external context is missing:",
                "@probe",
                "p1=<path_or_prefix.*_or_r:external_path>",
            ]
        )
    else:
        lines.extend(
            [
                "Reply with a @decision block:",
                "@decision",
                "action=<ACTION>",
                "reasons=<CODE1,CODE2>",
                "ev=<E1,E2>",
            ]
        )
    return "\n".join(lines)


def _strip_quotes(val: str) -> str:
    s = val.strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        return s[1:-1]
    return s


def _split_csv(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if isinstance(val, str):
        return [part.strip() for part in val.split(",") if part.strip()]
    return []


def _extract_protocol_blocks(raw_text: str) -> tuple[dict[str, str] | None, list[str] | None]:
    """Extract the final @decision kv dict and/or @probe request list from model text."""
    text = raw_text.lstrip("\ufeff")
    lines = text.splitlines()
    last_decision_kv: dict[str, str] | None = None
    last_probe_reqs: list[str] | None = None

    mode: Literal["none", "decision", "probe"] = "none"
    cur_dec: dict[str, str] = {}
    cur_probe: list[str] = []

    def _flush() -> None:
        nonlocal last_decision_kv, last_probe_reqs, cur_dec, cur_probe
        if mode == "decision" and cur_dec:
            last_decision_kv = cur_dec
        elif mode == "probe" and cur_probe:
            last_probe_reqs = cur_probe
        cur_dec = {}
        cur_probe = []

    for line in lines:
        s = line.strip()
        if not s or s.startswith("```"):
            continue
        low = s.casefold()
        if low == "@decision" or low.startswith("@decision "):
            _flush()
            mode = "decision"
            rest = s[len("@decision") :].strip()
            if rest and (m := _KEY_VAL_RE.match(rest)):
                cur_dec[m.group(1)] = _strip_quotes(m.group(2))
            continue
        if low == "@probe" or low.startswith("@probe "):
            _flush()
            mode = "probe"
            rest = s[len("@probe") :].strip()
            if rest:
                if m := _KEY_VAL_RE.match(rest):
                    cur_probe.extend(_split_csv(_strip_quotes(m.group(2))))
                else:
                    cur_probe.extend(_split_csv(rest))
            continue

        if mode == "decision":
            if m := _KEY_VAL_RE.match(s):
                cur_dec[m.group(1)] = _strip_quotes(m.group(2))
        elif mode == "probe":
            if m := _KEY_VAL_RE.match(s):
                cur_probe.extend(_split_csv(_strip_quotes(m.group(2))))
            else:
                cur_probe.extend(_split_csv(s))
        elif m := _KEY_VAL_RE.match(s):
            k = m.group(1)
            if k in ("action", "a", "reasons", "r", "ev", "evidence", "other"):
                if last_decision_kv is None:
                    last_decision_kv = {}
                last_decision_kv[k] = _strip_quotes(m.group(2))
            elif k == "probe" or (k.startswith("p") and k[1:].isdigit()):
                if last_probe_reqs is None:
                    last_probe_reqs = []
                last_probe_reqs.extend(_split_csv(_strip_quotes(m.group(2))))

    _flush()
    return last_decision_kv, last_probe_reqs


def _parse_probe_requests(llm_output: Any) -> list[str]:
    if isinstance(llm_output, dict):
        if "probe" in llm_output:
            return _split_csv(llm_output["probe"])
        reqs: list[str] = []
        for k in sorted(llm_output.keys(), key=str):
            if str(k) == "probe" or (str(k).startswith("p") and str(k)[1:].isdigit()):
                reqs.extend(_split_csv(llm_output[k]))
        return reqs
    if not isinstance(llm_output, str):
        return []
    dec_kv, probe_reqs = _extract_protocol_blocks(llm_output)
    if probe_reqs:
        return probe_reqs
    if dec_kv:
        return []
    try:
        parsed = _parse_llm_json(llm_output, _RehydrateCtx(strict=False))
        if isinstance(parsed, dict) and "action" not in parsed and "a" not in parsed:
            return _parse_probe_requests(parsed)
    except Exception:
        pass
    return []


def _format_placeholder(val: Any, spec_str: str | None) -> str:
    if not spec_str:
        if isinstance(val, Decimal):
            return format(val, "f")
        return str(val)
    return format(val, spec_str)


def render_decision_text(
    spec: DecisionSpec,
    view: VaultView,
    *,
    action: str | None,
    reasons: Sequence[str],
    numbers: Mapping[str, Decimal],
    other: str = "",
) -> str:
    """Deterministically render human rationale from source data + validated slots (fail-closed)."""
    if not reasons:
        return ""
    fmt = string.Formatter()
    rendered_parts: list[str] = []
    builtins_map: dict[str, Any] = {
        "action": action or "",
        "other": other,
        **numbers,
    }

    for code in reasons:
        if code not in spec.reasons:
            raise TemplateRenderError(f"Unknown reason code for rendering: {code!r}")
        raw_tmpl = spec.reasons[code]
        # Normalize ${path} syntax into standard formatter tokens carefully
        normalized_tmpl = _DOLLAR_PLACEHOLDER_RE.sub(
            lambda m: "{" + m.group(1) + (f":{m.group(2)}" if m.group(2) else "") + "}",
            raw_tmpl,
        )
        try:
            tokens = list(fmt.parse(normalized_tmpl))
        except ValueError as exc:
            raise TemplateRenderError(f"Malformed template for reason {code!r}: {exc}") from exc

        buf: list[str] = []
        for literal_text, field_name, format_spec, conversion in tokens:
            buf.append(literal_text)
            if field_name is None:
                continue
            if conversion:
                raise TemplateRenderError(
                    f"Unsupported template conversion !{conversion} in reason {code!r}"
                )
            if not _SIMPLE_FIELD_RE.fullmatch(field_name):
                raise TemplateRenderError(
                    f"Invalid template placeholder {field_name!r} in reason {code!r}"
                )
            if is_path_denied(field_name, view.policy):
                raise TemplateRenderError(
                    f"Template placeholder {field_name!r} is denied by DisclosurePolicy"
                )
            val: Any = builtins_map.get(field_name, _MISSING)
            if val is _MISSING:
                val = resolve_path(view.scrubbed_payload, field_name)
            if val is _MISSING and field_name in view.evidence_by_path:
                val = view.evidence_by_path[field_name].value
            if val is _MISSING:
                raise TemplateRenderError(
                    f"Unresolvable template slot {field_name!r} in reason {code!r}"
                )
            try:
                buf.append(_format_placeholder(val, format_spec))
            except Exception as exc:
                raise TemplateRenderError(
                    f"Failed formatting slot {field_name!r} in reason {code!r}: {exc}"
                ) from exc
        rendered_parts.append("".join(buf))
    return "; ".join(rendered_parts)


def fulfill_probe(
    view: VaultView,
    probe_requests: Any,
    *,
    policy: DisclosurePolicy | None = None,
    resolver: Callable[[str], Any] | None = None,
    max_probe_rounds: int = 1,
    strict: bool = False,
) -> ProbeResult:
    """Fulfill @probe requests from parked Vault RAM and/or caller resolver under hard caps."""
    pol = policy or view.policy
    res_fn = resolver if resolver is not None else view.resolver

    reqs = (
        _parse_probe_requests(probe_requests)
        if isinstance(probe_requests, (str, dict))
        else [str(x).strip() for x in probe_requests if str(x).strip()]
    )

    if view.probe_rounds >= max_probe_rounds:
        if strict:
            raise BudgetExceededError(
                "max_probe_rounds", max_probe_rounds, view.probe_rounds + 1
            )
        return ProbeResult(
            blocked=tuple(reqs),
            fallback_used=True,
            fallback_reason="max_probe_rounds_exceeded",
        )

    view.probe_rounds += 1
    disclosed: dict[str, Any] = {}
    blocked: list[str] = []
    denied: list[str] = []
    new_evidence: list[EvidenceItem] = []
    fallback_used = False
    fallback_reasons: list[str] = []
    bytes_used_round = 0

    if len(reqs) > pol.max_probe_fields:
        msg = f"max_probe_fields exceeded: requested {len(reqs)} > limit {pol.max_probe_fields}"
        if strict:
            raise BudgetExceededError("max_probe_fields", pol.max_probe_fields, len(reqs))
        fallback_used = True
        fallback_reasons.append(msg)
        blocked.extend(reqs[pol.max_probe_fields :])
        reqs = reqs[: pol.max_probe_fields]

    next_eid = len(view.ledger.evidence) + 1
    fields_disclosed_count = 0

    def _try_admit(path: str, val: Any, source: str, complete: bool = True) -> bool:
        nonlocal next_eid, fields_disclosed_count, bytes_used_round, fallback_used
        if is_path_denied(path, pol):
            denied.append(path)
            if strict:
                raise DisclosureDeniedError(f"Probe denied by DisclosurePolicy: {path!r}")
            return False
        if fields_disclosed_count >= pol.max_probe_fields:
            blocked.append(path)
            if strict:
                raise BudgetExceededError(
                    "max_probe_fields", pol.max_probe_fields, fields_disclosed_count + 1
                )
            fallback_used = True
            return False

        try:
            encoded = serialize_json(val) if isinstance(val, (dict, list)) else str(val)
        except Exception:
            encoded = str(val)
        val_bytes = len(encoded.encode("utf-8"))
        if bytes_used_round + val_bytes > pol.max_probe_bytes:
            blocked.append(path)
            if strict:
                raise BudgetExceededError(
                    "max_probe_bytes", pol.max_probe_bytes, bytes_used_round + val_bytes
                )
            fallback_used = True
            fallback_reasons.append(f"max_probe_bytes_exceeded:{path}")
            return False

        bytes_used_round += val_bytes
        fields_disclosed_count += 1
        disclosed[path] = copy.deepcopy(val)

        if path not in view.probed_paths:
            view.probed_paths.append(path)
        if isinstance(view.inline_data, dict):
            _set_nested_path(view.inline_data, path, val)

        eid = f"E{next_eid}"
        next_eid += 1
        ev = EvidenceItem(
            id=eid,
            path=path,
            value=copy.deepcopy(val),
            present=True,
            complete=complete,
            source=source,
        )
        new_evidence.append(ev)
        view.evidence_by_id[eid] = ev
        view.evidence_by_path[path] = ev
        view.parked_paths.pop(path, None)
        return True

    for raw_req in reqs:
        is_external = raw_req.startswith("r:")
        clean_req = raw_req[2:] if is_external else raw_req
        if not clean_req:
            continue

        if is_path_denied(clean_req, pol):
            denied.append(clean_req)
            if strict:
                raise DisclosureDeniedError(f"Probe denied by DisclosurePolicy: {clean_req!r}")
            continue

        if is_external:
            if res_fn is None:
                blocked.append(raw_req)
                fallback_used = True
                fallback_reasons.append(f"missing_resolver:{clean_req}")
                continue
            try:
                ext_val = res_fn(clean_req)
                ext_scrubbed = scrub_payload(ext_val, pol, denied_out=denied)
                if isinstance(ext_scrubbed, (dict, list)):
                    # Reject NaN/Infinity cleanly via serialize check
                    serialize_json(ext_scrubbed)
                elif isinstance(ext_scrubbed, float) and not math.isfinite(ext_scrubbed):
                    raise ValueError("Non-finite float from resolver")
                elif isinstance(ext_scrubbed, Decimal) and not ext_scrubbed.is_finite():
                    raise ValueError("Non-finite Decimal from resolver")
            except DisclosureDeniedError:
                raise
            except Exception as exc:
                if strict:
                    raise RehydrationError(
                        f"Resolver failed for {clean_req!r}: {exc}"
                    ) from exc
                blocked.append(raw_req)
                fallback_used = True
                fallback_reasons.append(f"resolver_error:{clean_req}:{type(exc).__name__}")
                continue
            _try_admit(clean_req, ext_scrubbed, "resolver")
            continue

        # Subtree expansion p=prefix.*
        if clean_req.endswith(".*"):
            prefix = clean_req[:-2]
            prefix_dot = prefix + "."
            matched = [
                p
                for p in sorted(view.parked_paths.keys())
                if p == prefix or p.startswith(prefix_dot)
            ]
            if not matched:
                sub_val = resolve_path(view.scrubbed_payload, prefix)
                if sub_val is not _MISSING and isinstance(sub_val, dict):
                    leaves = _flatten_leaf_paths(sub_val, prefix)
                    for sp, sv in sorted(leaves.items()):
                        _try_admit(sp, sv, "probe_subtree")
                else:
                    blocked.append(raw_req)
            else:
                for p in matched:
                    _try_admit(p, view.parked_paths[p], "probe_subtree")
            continue

        # Direct parked or scrubbed path lookup
        if clean_req in view.parked_paths:
            _try_admit(clean_req, view.parked_paths[clean_req], "probe_ram")
        else:
            val = resolve_path(view.scrubbed_payload, clean_req)
            if val is not _MISSING:
                _try_admit(clean_req, val, "probe_ram")
            else:
                blocked.append(clean_req)
                fallback_used = True
                fallback_reasons.append(f"probe_not_found:{clean_req}")

    # Rebuild frozen ExposureLedger cleanly
    new_visible = dict(view.ledger.visible)
    for ev in new_evidence:
        new_visible[ev.path] = ev.source
    combined_denied = tuple(sorted(set(view.ledger.denied) | set(denied)))
    view.ledger = ExposureLedger(
        tier=view.ledger.tier,
        visible=new_visible,
        promoted=view.ledger.promoted,
        probed=tuple(view.probed_paths),
        parked=tuple(sorted(view.parked_paths.keys())),
        denied=combined_denied,
        facts=view.ledger.facts,
        evidence=tuple(list(view.ledger.evidence) + new_evidence),
        probe_rounds=view.probe_rounds,
        complete=view.ledger.complete,
    )
    view.probe_bytes_used += bytes_used_round

    dyn_lines: list[str] = []
    if new_evidence:
        dyn_lines.append("@probe_result:")
        for ev in new_evidence:
            val_repr = (
                serialize_json(ev.value)
                if isinstance(ev.value, (dict, list))
                else str(ev.value)
            )
            dyn_lines.append(f"{ev.id} {ev.path}={val_repr}")
    if denied:
        dyn_lines.append(f"@probe_denied: {', '.join(sorted(set(denied)))}")

    return ProbeResult(
        disclosed=disclosed,
        blocked=tuple(blocked),
        denied=tuple(sorted(set(denied))),
        new_evidence=tuple(new_evidence),
        dynamic_block="\n".join(dyn_lines),
        fallback_used=fallback_used,
        fallback_reason="; ".join(fallback_reasons) if fallback_reasons else None,
        bytes_used=bytes_used_round,
    )


def _resolve_probe_hint(
    view: VaultView,
    spec: DecisionSpec,
    include_probe_hint: bool | None,
) -> bool:
    if include_probe_hint is not None:
        return include_probe_hint
    return spec.max_probe_rounds > 0 and (
        view.ledger.tier != "L0" or view.resolver is not None
    )


def build_decision_prompt(
    view: VaultView,
    spec: DecisionSpec,
    *,
    static_blocks: Sequence[Any] = (),
    dynamic_blocks: Sequence[Any] = (),
    provider: ProviderKind = "generic",
    tokenizer: Tokenizer | None = None,
    lint: bool = True,
    lint_ignore: Collection[str] | None = None,
    allow_patterns: Sequence[str] = (),
    policy_text: str = "",
    user_message: str = "",
    include_probe_hint: bool | None = None,
) -> PromptResult:
    """Assemble a prefix-cache-stable decision prompt keeping manifests/facts in dynamic suffix."""
    eff_probe_hint = _resolve_probe_hint(view, spec, include_probe_hint)
    eff_static = list(static_blocks)
    eff_static.append(build_decision_instruction(spec, include_probe_hint=eff_probe_hint))
    if policy_text:
        eff_static.append(policy_text)

    eff_dynamic: list[Any] = []
    if user_message:
        eff_dynamic.append(user_message)
    if view.inline_text:
        eff_dynamic.append(f"@data:\n{view.inline_text}")
    if view.facts_text:
        eff_dynamic.append(view.facts_text)
    if view.manifest_text:
        eff_dynamic.append(view.manifest_text)
    eff_dynamic.extend(dynamic_blocks)

    return assemble_prompt(
        static_blocks=eff_static,
        dynamic_blocks=eff_dynamic,
        provider=provider,
        tokenizer=tokenizer,
        lint=lint,
        lint_ignore=lint_ignore,
        allow_patterns=allow_patterns,
    )


def build_explanation_prompt(
    view: VaultView,
    decision: DecisionResult,
    *,
    static_blocks: Sequence[Any] = (),
    spec: DecisionSpec | None = None,
    policy_text: str = "",
    provider: ProviderKind = "generic",
    tokenizer: Tokenizer | None = None,
    lint: bool = True,
    lint_ignore: Collection[str] | None = None,
    allow_patterns: Sequence[str] = (),
    user_message: str = "Explain this decision concisely citing the verified evidence IDs.",
    include_probe_hint: bool | None = None,
) -> PromptResult:
    """Build an on-demand lazy prose prompt sharing the exact static prefix of Decision calls."""
    eff_static = list(static_blocks)
    if spec is not None:
        eff_probe_hint = _resolve_probe_hint(view, spec, include_probe_hint)
        eff_static.append(build_decision_instruction(spec, include_probe_hint=eff_probe_hint))
    if policy_text:
        eff_static.append(policy_text)

    cited_items: list[str] = []
    for eid in decision.ev:
        ev = view.evidence_by_id.get(eid)
        if ev is not None:
            cited_items.append(f"{ev.id} {ev.path}={ev.value}")

    eff_dynamic: list[Any] = [
        user_message,
        {
            "status": decision.status,
            "action": decision.action,
            "reasons": list(decision.reasons),
            "numbers": {k: format(v, "f") for k, v in decision.numbers.items()},
            "deterministic_summary": decision.text,
            "cited_evidence": cited_items,
        },
    ]
    return assemble_prompt(
        static_blocks=eff_static,
        dynamic_blocks=eff_dynamic,
        provider=provider,
        tokenizer=tokenizer,
        lint=lint,
        lint_ignore=lint_ignore,
        allow_patterns=allow_patterns,
    )


def _check_required_evidence(
    view: VaultView,
    required_evidence: tuple[str, ...],
) -> list[str]:
    issues: list[str] = []
    for req_path in required_evidence:
        if is_path_denied(req_path, view.policy):
            issues.append(f"denied_required_evidence:{req_path}")
            continue
        ev = view.evidence_by_path.get(req_path)
        if ev is None:
            # Also allow matching child evidence under a prefix if exact path absent
            children = [e for p, e in view.evidence_by_path.items() if p.startswith(req_path + ".")]
            if not children:
                issues.append(f"missing_required_evidence:{req_path}")
                continue
            if any(not e.present for e in children):
                issues.append(f"missing_required_evidence:{req_path}")
            if any(not e.complete for e in children):
                issues.append(f"incomplete_required_evidence:{req_path}")
            continue
        if not ev.present:
            issues.append(f"missing_required_evidence:{req_path}")
        elif not ev.complete:
            issues.append(f"incomplete_required_evidence:{req_path}")
    return issues


def parse_decision(
    llm_output: Any,
    view: VaultView,
    spec: DecisionSpec,
    *,
    strict: bool = False,
) -> DecisionResult:
    """Parse, range-check, evidence-verify, and deterministically render an LLM decision."""
    if view.gate_short_circuit:
        act = (
            view.gate_result
            if isinstance(view.gate_result, str) and view.gate_result in spec.actions
            else None
        )
        return DecisionResult(
            status="READY" if act else "ABSTAIN",
            action=act,
            notes=("gate_short_circuit",),
        )

    notes: list[str] = []
    abstain_reasons: list[str] = []

    raw_dict: dict[str, Any] | None = None
    probe_reqs: list[str] = []

    if isinstance(llm_output, dict):
        if "action" in llm_output or "a" in llm_output:
            raw_dict = llm_output
        else:
            probe_reqs = _parse_probe_requests(llm_output)
    elif isinstance(llm_output, str):
        stripped = llm_output.lstrip("\ufeff").strip()
        if len(stripped) != len(llm_output.strip()):
            notes.append("bom_stripped")
        if not stripped:
            if strict:
                raise RehydrationError("Empty LLM decision output")
            return DecisionResult(
                status="ABSTAIN",
                abstain_reasons=("empty_output",),
                fallback_used=True,
                fallback_reason="empty_output",
                notes=tuple(notes),
            )
        dec_kv, parsed_probes = _extract_protocol_blocks(stripped)
        if dec_kv:
            raw_dict = dict(dec_kv)
        elif parsed_probes:
            probe_reqs = parsed_probes
        else:
            # JSON fallback with v0.1.1 hardened parser
            ctx = _RehydrateCtx(strict=strict)
            try:
                parsed_json = _parse_llm_json(stripped, ctx)
            except Exception as exc:
                if strict:
                    raise RehydrationError(f"Failed to parse decision output: {exc}") from exc
                return DecisionResult(
                    status="ABSTAIN",
                    abstain_reasons=("parse_error",),
                    fallback_used=True,
                    fallback_reason=f"parse_error: {exc}",
                    notes=tuple(notes + ctx.repairs),
                )
            notes.extend(ctx.repairs)
            if not isinstance(parsed_json, dict):
                if strict:
                    raise RehydrationError(
                        f"Expected decision dict, got {type(parsed_json).__name__}"
                    )
                return DecisionResult(
                    status="ABSTAIN",
                    abstain_reasons=("root_type_mismatch",),
                    fallback_used=True,
                    fallback_reason=f"root_type_mismatch: {type(parsed_json).__name__}",
                    notes=tuple(notes),
                )
            if "action" in parsed_json or "a" in parsed_json:
                raw_dict = parsed_json
            else:
                probe_reqs = _parse_probe_requests(parsed_json)
    else:
        if strict:
            raise RehydrationError(f"Unsupported LLM decision type: {type(llm_output).__name__}")
        return DecisionResult(
            status="ABSTAIN",
            abstain_reasons=("unsupported_output_type",),
            fallback_used=True,
            fallback_reason="unsupported_output_type",
        )

    # Handle @probe request response
    if raw_dict is None and probe_reqs:
        if view.probe_rounds >= spec.max_probe_rounds:
            if spec.on_unresolved == "error":
                raise BudgetExceededError(
                    "max_probe_rounds", spec.max_probe_rounds, view.probe_rounds + 1
                )
            if spec.on_unresolved == "widen_all":
                return DecisionResult(
                    status="NEEDS_CONTEXT",
                    probe_requests=tuple(probe_reqs),
                    widen_all=True,
                    abstain_reasons=("max_probe_rounds_exceeded_widen",),
                    notes=tuple(notes),
                )
            return DecisionResult(
                status="ABSTAIN",
                probe_requests=tuple(probe_reqs),
                abstain_reasons=("max_probe_rounds_exceeded",),
                notes=tuple(notes),
            )
        return DecisionResult(
            status="NEEDS_CONTEXT",
            probe_requests=tuple(probe_reqs),
            notes=tuple(notes),
        )

    if raw_dict is None:
        if strict:
            raise RehydrationError("Decision output missing action or probe")
        return DecisionResult(
            status="ABSTAIN",
            abstain_reasons=("missing_decision",),
            fallback_used=True,
            fallback_reason="missing_decision",
            notes=tuple(notes),
        )

    # Extract & validate action enum
    action_raw = raw_dict.get("action", raw_dict.get("a"))
    action = str(action_raw).strip() if action_raw is not None else ""
    if action not in spec.actions:
        if strict:
            raise RehydrationError(f"Invalid decision action {action!r}; allowed={spec.actions}")
        return DecisionResult(
            status="ABSTAIN",
            action=None,
            abstain_reasons=(f"invalid_action:{action}",),
            fallback_used=True,
            fallback_reason=f"invalid_action:{action}",
            notes=tuple(notes),
        )

    # Extract & validate numeric slots cleanly with Decimal
    parsed_numbers: dict[str, Decimal] = {}
    for num_key, rng in spec.numbers.items():
        if num_key not in raw_dict:
            continue
        raw_num = raw_dict[num_key]
        dec_val = _to_exact_decimal(raw_num)
        if dec_val is None:
            if strict:
                raise RehydrationError(f"Invalid Decimal value for {num_key!r}: {raw_num!r}")
            return DecisionResult(
                status="ABSTAIN",
                action=None,
                abstain_reasons=(f"invalid_number:{num_key}",),
                fallback_used=True,
                fallback_reason=f"invalid_number:{num_key}",
                notes=tuple(notes),
            )
        lo = rng.min_decimal()
        hi = rng.max_decimal()
        if (lo is not None and dec_val < lo) or (hi is not None and dec_val > hi):
            if strict:
                raise RehydrationError(
                    f"Numeric slot {num_key!r}={dec_val} out of bounds [{lo}, {hi}]"
                )
            return DecisionResult(
                status="ABSTAIN",
                action=None,
                abstain_reasons=(f"out_of_range:{num_key}",),
                fallback_used=True,
                fallback_reason=f"out_of_range:{num_key}",
                notes=tuple(notes),
            )
        if rng.scale is not None and rng.scale >= 0:
            q = Decimal(10) ** -rng.scale
            dec_val = dec_val.quantize(q)
        parsed_numbers[num_key] = dec_val

    # Validate reasons
    raw_reasons = raw_dict.get("reasons", raw_dict.get("r"))
    reasons_list = _split_csv(raw_reasons)
    if spec.reasons:
        unknown_r = [r for r in reasons_list if r not in spec.reasons]
        if unknown_r:
            if strict:
                raise RehydrationError(f"Unknown reason code(s): {unknown_r}")
            return DecisionResult(
                status="ABSTAIN",
                action=None,
                abstain_reasons=(f"unknown_reason:{unknown_r[0]}",),
                fallback_used=True,
                fallback_reason=f"unknown_reason:{unknown_r[0]}",
                notes=tuple(notes),
            )

    # Validate 'other' free-text escape hatch
    other_raw = raw_dict.get("other")
    other_text = str(other_raw) if other_raw is not None else ""
    if spec.allow_other_chars <= 0 and other_text:
        if strict:
            raise RehydrationError("'other' text not permitted when allow_other_chars=0")
        other_text = ""
        notes.append("dropped_disallowed_other")
    elif spec.allow_other_chars > 0 and len(other_text) > spec.allow_other_chars:
        if strict:
            raise RehydrationError(
                f"'other' text length {len(other_text)} > limit {spec.allow_other_chars}"
            )
        other_text = other_text[: spec.allow_other_chars]
        notes.append("truncated_other")

    # Verify cited evidence IDs strictly against ExposureLedger
    raw_ev = raw_dict.get("ev", raw_dict.get("evidence"))
    cited_ids = _split_csv(raw_ev)
    kept_ev: list[str] = []
    dropped_ev: list[str] = []
    evidence_verified = True

    for eid in cited_ids:
        if not _EVIDENCE_ID_RE.fullmatch(eid) or eid not in view.evidence_by_id:
            dropped_ev.append(eid)
            evidence_verified = False
            continue
        ev_item = view.evidence_by_id[eid]
        if not ev_item.present or is_path_denied(ev_item.path, view.policy):
            dropped_ev.append(eid)
            evidence_verified = False
            continue
        if not ev_item.complete:
            evidence_verified = False
            abstain_reasons.append(f"incomplete_cited_evidence:{eid}")
        kept_ev.append(eid)

    if dropped_ev and strict:
        raise RehydrationError(f"Hallucinated or invalid evidence references: {dropped_ev}")

    # Required evidence completeness gate
    req_issues = _check_required_evidence(view, spec.required_evidence)
    if req_issues:
        abstain_reasons.extend(req_issues)

    # Render rationale (always fail-closed with TemplateRenderError on broken template)
    rendered_text = ""
    if reasons_list and spec.reasons:
        rendered_text = render_decision_text(
            spec,
            view,
            action=action,
            reasons=reasons_list,
            numbers=parsed_numbers,
            other=other_text,
        )

    if abstain_reasons:
        return DecisionResult(
            status="ABSTAIN",
            action=None,
            reasons=tuple(reasons_list),
            numbers=parsed_numbers,
            ev=tuple(kept_ev),
            other=other_text,
            text=rendered_text,
            evidence_verified=evidence_verified,
            dropped_evidence_refs=tuple(dropped_ev),
            abstain_reasons=tuple(abstain_reasons),
            notes=tuple(notes),
        )

    return DecisionResult(
        status="READY",
        action=action,
        reasons=tuple(reasons_list),
        numbers=parsed_numbers,
        ev=tuple(kept_ev),
        other=other_text,
        text=rendered_text,
        evidence_verified=evidence_verified,
        dropped_evidence_refs=tuple(dropped_ev),
        notes=tuple(notes),
    )


def decide_loop(
    view: VaultView,
    spec: DecisionSpec,
    call_llm: Callable[[PromptResult], Any],
    *,
    static_blocks: Sequence[Any] = (),
    policy_text: str = "",
    user_message: str = "",
    provider: ProviderKind = "generic",
    tokenizer: Tokenizer | None = None,
    lint: bool = True,
    resolver: Callable[[str], Any] | None = None,
    strict: bool = False,
    include_probe_hint: bool | None = None,
) -> DecisionResult:
    """Execute bounded 1-round @probe -> @decision loop synchronously with caller's LLM SDK."""
    if view.gate_short_circuit:
        return parse_decision("", view, spec, strict=strict)

    dyn_extra: list[Any] = []
    max_attempts = max(1, spec.max_probe_rounds + 1)

    for _ in range(max_attempts):
        prompt = build_decision_prompt(
            view,
            spec,
            static_blocks=static_blocks,
            dynamic_blocks=dyn_extra,
            provider=provider,
            tokenizer=tokenizer,
            lint=lint,
            policy_text=policy_text,
            user_message=user_message,
            include_probe_hint=include_probe_hint,
        )
        raw_resp = call_llm(prompt)
        result = parse_decision(raw_resp, view, spec, strict=strict)
        if result.status != "NEEDS_CONTEXT":
            return result
        if result.widen_all:
            return result
        probe_res = fulfill_probe(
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


async def decide_loop_async(
    view: VaultView,
    spec: DecisionSpec,
    call_llm: Callable[[PromptResult], Awaitable[Any]],
    *,
    static_blocks: Sequence[Any] = (),
    policy_text: str = "",
    user_message: str = "",
    provider: ProviderKind = "generic",
    tokenizer: Tokenizer | None = None,
    lint: bool = True,
    resolver: Callable[[str], Any] | None = None,
    strict: bool = False,
    include_probe_hint: bool | None = None,
) -> DecisionResult:
    """Async counterpart to ``decide_loop`` with identical probe and cache semantics."""
    if view.gate_short_circuit:
        return parse_decision("", view, spec, strict=strict)

    dyn_extra: list[Any] = []
    max_attempts = max(1, spec.max_probe_rounds + 1)

    for _ in range(max_attempts):
        prompt = build_decision_prompt(
            view,
            spec,
            static_blocks=static_blocks,
            dynamic_blocks=dyn_extra,
            provider=provider,
            tokenizer=tokenizer,
            lint=lint,
            policy_text=policy_text,
            user_message=user_message,
            include_probe_hint=include_probe_hint,
        )
        raw_resp = await call_llm(prompt)
        result = parse_decision(raw_resp, view, spec, strict=strict)
        if result.status != "NEEDS_CONTEXT":
            return result
        if result.widen_all:
            return result
        probe_res = fulfill_probe(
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


@dataclass
class ShadowAuditTracker:
    """Pure-stdlib L1 vs L0 disagreement tracker using 95% Wilson score confidence interval."""

    total: int = 0
    disagreements: int = 0

    def record(self, l1_action: str | None, l0_action: str | None) -> None:
        self.total += 1
        if l1_action != l0_action:
            self.disagreements += 1

    @property
    def rate(self) -> float:
        return (self.disagreements / self.total) if self.total > 0 else 0.0

    def wilson_ci(self, z: float = 1.96) -> tuple[float, float]:
        """Return (lower, upper) Wilson score confidence interval."""
        n = self.total
        if n <= 0:
            return (0.0, 1.0)
        p = self.disagreements / n
        z2 = z * z
        denom = 1.0 + z2 / n
        center = (p + z2 / (2.0 * n)) / denom
        margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
        return (max(0.0, center - margin), min(1.0, center + margin))

    def exceeds_threshold(self, threshold: float = 0.05, z: float = 1.96) -> bool:
        _, upper = self.wilson_ci(z=z)
        return upper > threshold
