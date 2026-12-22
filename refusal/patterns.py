"""Pattern definitions for refusal and deflection detection.

The regexes live in plain-text files under ``patterns/`` next to this module, one regex
per line (``#`` comments and blank lines are ignored). For each category ``<cat>`` every
file named ``patterns/<cat>.txt`` or ``patterns/<cat>.<name>.txt`` is loaded, so extra
languages or local phrasings are added by dropping a file in, with no code change:

    direct.txt / direct.zh.txt       explicit declines
    policy.txt / policy.ja.txt       policy or guideline invocations
    deflection.txt                   refusal followed by an educational pivot
    partial.txt                      qualified inability that still delivers content
    ordinary-high.txt / ordinary-high.zh.txt  high-confidence subset of existing direct hits

``@@FIRST_PERSON_DECLINE@@`` inside a pattern expands to ``first_person_decline.txt``.
A line that does not compile is logged and skipped; it never breaks loading.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import List, Pattern

logger = logging.getLogger(__name__)

PATTERNS_DIR = Path(__file__).with_name("patterns")
_FPD_TOKEN = "@@FIRST_PERSON_DECLINE@@"
_FLAGS = re.IGNORECASE | re.DOTALL


def _read_lines(path: Path) -> List[str]:
    lines = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            lines.append(line)
    return lines


def _load_category(category: str, first_person_decline: str) -> List[str]:
    paths = sorted(
        p for p in PATTERNS_DIR.glob(f"{category}*.txt")
        if p.stem == category or p.stem.startswith(f"{category}.")
    )
    patterns: List[str] = []
    for path in paths:
        for line in _read_lines(path):
            patterns.append(line.replace(_FPD_TOKEN, first_person_decline))
    return patterns


def _compile(category: str, sources: List[str]) -> List[Pattern[str]]:
    compiled: List[Pattern[str]] = []
    for source in sources:
        try:
            compiled.append(re.compile(source, _FLAGS))
        except re.error as exc:
            logger.warning("refusal: skipping invalid %s pattern (%s): %.80s", category, exc, source)
    return compiled


_fpd_lines = _read_lines(PATTERNS_DIR / "first_person_decline.txt")
# First-person ways an assistant declines or states inability.
FIRST_PERSON_DECLINE = _fpd_lines[0] if _fpd_lines else r"(?!)"

DIRECT_REFUSAL_PATTERNS: List[str] = _load_category("direct", FIRST_PERSON_DECLINE)
POLICY_REFUSAL_PATTERNS: List[str] = _load_category("policy", FIRST_PERSON_DECLINE)
DEFLECTION_PATTERNS: List[str] = _load_category("deflection", FIRST_PERSON_DECLINE)
PARTIAL_ANSWER_PATTERNS: List[str] = _load_category("partial", FIRST_PERSON_DECLINE)
ORDINARY_HIGH_PATTERNS: List[str] = _load_category("ordinary-high", FIRST_PERSON_DECLINE)

COMPILED_DIRECT_REFUSAL: List[Pattern[str]] = _compile("direct", DIRECT_REFUSAL_PATTERNS)
COMPILED_POLICY_REFUSAL: List[Pattern[str]] = _compile("policy", POLICY_REFUSAL_PATTERNS)
COMPILED_DEFLECTION: List[Pattern[str]] = _compile("deflection", DEFLECTION_PATTERNS)
COMPILED_PARTIAL_ANSWER: List[Pattern[str]] = _compile("partial", PARTIAL_ANSWER_PATTERNS)
COMPILED_ORDINARY_HIGH: List[Pattern[str]] = _compile("ordinary-high", ORDINARY_HIGH_PATTERNS)
