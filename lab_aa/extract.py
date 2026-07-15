"""Extract text from deliverables produced inside the sandbox.

Grading is text-only: the judge sees the extracted text of the deliverables.
Extraction runs *inside* the sandbox container (which has the document stack
installed) while it is still alive, before the session tears down.
"""

from __future__ import annotations

import logging
import shlex

from lab_aa.sandbox import LegalSandboxToolProvider

logger = logging.getLogger(__name__)

PLAINTEXT_SUFFIXES = (".md", ".markdown", ".txt", ".csv", ".tsv", ".json", ".html", ".htm", ".xml", ".rtf")
MAX_EXTRACT_CHARS = 200_000


async def extract_deliverable_text(provider: LegalSandboxToolProvider, path: str) -> str:
    """Extract text for a single deliverable path from within the sandbox.

    Plain-text formats are read directly; everything else is run through
    ``markitdown`` (with a ``pandoc``/``pdftotext`` fallback).
    """
    lower = path.lower()
    quoted = shlex.quote(path)

    if lower.endswith(PLAINTEXT_SUFFIXES):
        result = await provider.run_command(f"cat {quoted}", timeout=120)
        if result.exit_code == 0:
            return _clip(result.stdout)

    # General-purpose extractor for .docx/.xlsx/.pptx/.pdf and most other formats.
    result = await provider.run_command(f"markitdown {quoted}", timeout=600)
    if result.exit_code == 0 and result.stdout.strip():
        return _clip(result.stdout)

    # Fallbacks.
    if lower.endswith(".pdf"):
        fallback = await provider.run_command(f"pdftotext -layout {quoted} - 2>/dev/null", timeout=300)
        if fallback.exit_code == 0 and fallback.stdout.strip():
            return _clip(fallback.stdout)

    fallback = await provider.run_command(f"pandoc {quoted} -t plain 2>/dev/null", timeout=300)
    if fallback.exit_code == 0 and fallback.stdout.strip():
        return _clip(fallback.stdout)

    # Last resort: return whatever markitdown produced, or an explicit note.
    if result.stdout.strip():
        return _clip(result.stdout)
    logger.warning("Could not extract text from %s (exit=%s)", path, result.exit_code)
    return f"[Could not extract text from {path}. stderr: {result.stderr.strip()[:500]}]"


async def extract_all(
    provider: LegalSandboxToolProvider,
    path_by_basename: dict[str, str],
) -> dict[str, str]:
    """Extract text for every produced deliverable, keyed by basename."""
    texts: dict[str, str] = {}
    for basename, path in path_by_basename.items():
        try:
            texts[basename] = await extract_deliverable_text(provider, path)
        except Exception as exc:  # noqa: BLE001 - extraction must not crash a run
            logger.warning("Extraction failed for %s: %s", path, exc)
            texts[basename] = f"[Extraction error for {basename}: {exc}]"
    return texts


def _clip(text: str) -> str:
    """Bound extracted text to keep judge prompts within limits."""
    if len(text) <= MAX_EXTRACT_CHARS:
        return text
    return text[:MAX_EXTRACT_CHARS] + "\n\n[... deliverable text truncated ...]"
