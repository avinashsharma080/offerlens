"""Citation checker: does each finding's quote really appear in the letter? No LLM involved.

- Tolerant of formatting: case, punctuation, line breaks, table '|' markers.
- Tolerant of OCR typos: the model often silently fixes "contributton" -> "contribution",
  so near-matches (word-level similarity >= threshold) also count.
- The line number is recomputed from the match, never trusted from the model.
"""

import re
from difflib import SequenceMatcher

from pydantic import BaseModel

from offerlens.ingest import Document
from offerlens.schemas import Finding

MIN_QUOTE_WORDS = 3
FUZZY_THRESHOLD = 0.88


class QuoteMatch(BaseModel):
    found: bool
    line: int | None = None
    score: float = 0.0
    matched_text: str | None = None


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class CitationIndex:
    """Word-level index of a document: every word remembers which line it came from."""

    def __init__(self, doc: Document):
        self.words: list[str] = []
        self.word_line: list[int] = []
        for n, line in enumerate(doc.lines, 1):
            for w in _words(line):
                self.words.append(w)
                self.word_line.append(n)
        self.joined = " ".join(self.words)

    def find(self, quote: str) -> QuoteMatch:
        q = _words(quote)
        if len(q) < MIN_QUOTE_WORDS:
            return QuoteMatch(found=False)
        q_str = " ".join(q)

        # 1) exact match on normalised words
        pos = self.joined.find(q_str)
        if pos != -1:
            start = self.joined.count(" ", 0, pos)
            return QuoteMatch(
                found=True, line=self.word_line[start], score=1.0,
                matched_text=" ".join(self.words[start:start + len(q)]),
            )

        # 2) fuzzy: best window of the same length (handles OCR typos / tiny edits)
        best, best_i = 0.0, -1
        n = len(q)
        q_set = set(q)
        for i in range(max(1, len(self.words) - n + 1)):
            window = self.words[i:i + n]
            # cheap pre-filter: must share some words
            if len(set(window) & q_set) < len(q_set) // 2:
                continue
            score = SequenceMatcher(None, " ".join(window), q_str).ratio()
            if score > best:
                best, best_i = score, i
        if best >= FUZZY_THRESHOLD:
            return QuoteMatch(
                found=True, line=self.word_line[best_i], score=round(best, 3),
                matched_text=" ".join(self.words[best_i:best_i + n]),
            )
        return QuoteMatch(found=False, score=round(best, 3))


class CritiqueResult(BaseModel):
    verified: list[Finding]
    rejected: list[tuple[Finding, str]]  # (finding, reason)

    @property
    def ok(self) -> bool:
        return not self.rejected


def critique(findings: list[Finding], doc: Document, index: CitationIndex | None = None
             ) -> CritiqueResult:
    index = index or CitationIndex(doc)
    verified: list[Finding] = []
    rejected: list[tuple[Finding, str]] = []
    for f in findings:
        if f.kind == "missing_info":
            # Claims of absence can't be quoted; keep them without a citation.
            verified.append(f.model_copy(update={"quote": None, "line": None}))
            continue
        if not f.quote or not f.quote.strip():
            rejected.append((f, "no quote given"))
            continue
        m = index.find(f.quote)
        if not m.found:
            rejected.append((f, "quote not found in the letter"))
            continue
        verified.append(f.model_copy(update={"line": m.line}))
    return CritiqueResult(verified=verified, rejected=rejected)


def feedback(result: CritiqueResult) -> str:
    """Turn rejections into instructions the analyst can act on."""
    items = "\n".join(
        f'- "{f.title}": {why}. Your quote was: "{(f.quote or "")[:160]}"'
        for f, why in result.rejected
    )
    return (
        "A citation check could not find these quotes in the letter:\n"
        f"{items}\n\n"
        "For each one, copy the supporting words EXACTLY from the letter text (no paraphrasing, "
        "no fixing typos), or drop the finding if the letter does not actually say it. "
        "Return the complete list of findings again."
    )
