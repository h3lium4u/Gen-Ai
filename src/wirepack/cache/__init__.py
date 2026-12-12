"""Prompt-cache architecture and prefix stability diagnostics."""

from __future__ import annotations

from wirepack.cache.prefix import PromptBuilder, assemble_prompt, lint_static_blocks

__all__ = [
    "PromptBuilder",
    "assemble_prompt",
    "lint_static_blocks",
]
