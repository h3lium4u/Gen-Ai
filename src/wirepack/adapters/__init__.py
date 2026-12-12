"""Optional thin adapters for OpenAI-compatible APIs, SAP AI Core, and OData/CAP CSN."""

from __future__ import annotations

from wirepack.adapters.gemini import (
    extract_text as extract_gemini_text,
)
from wirepack.adapters.gemini import (
    extract_usage as extract_gemini_usage,
)
from wirepack.adapters.odata import (
    csn_to_focus_fields,
    extract_odata_envelope,
    inspect_csn_entity,
    load_csn_file,
)
from wirepack.adapters.openai_compat import build_chat_kwargs
from wirepack.adapters.openai_compat import extract_text as extract_openai_text
from wirepack.adapters.openai_compat import extract_usage as extract_openai_usage
from wirepack.adapters.sap_ai_core import extract_text as extract_sap_text
from wirepack.adapters.sap_ai_core import extract_usage as extract_sap_usage
from wirepack.adapters.sap_ai_core import to_sap_messages

__all__ = [
    "build_chat_kwargs",
    "csn_to_focus_fields",
    "extract_gemini_text",
    "extract_gemini_usage",
    "extract_odata_envelope",
    "extract_openai_text",
    "extract_openai_usage",
    "extract_sap_text",
    "extract_sap_usage",
    "inspect_csn_entity",
    "load_csn_file",
    "to_sap_messages",
]
