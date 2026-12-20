"""Text utilities shared by EDA, weak rules and the junk tagger."""
from __future__ import annotations

import html
import re

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['\-.][A-Za-z0-9]+)*")

STOPWORDS = frozenset(
    """a an the and or but if of to in on at by for with from as is are was were be been being
    this that these those it its your you our we us they them their he she his her i my me
    not no so than too very can will just into over under up down out about all any each
    more most other some such only own same both few also has have had do does did
    which who whom what when where why how there here""".split()
)


def strip_html(s: str) -> str:
    """HTML -> plain text, keeping block boundaries as spaces."""
    if not isinstance(s, str):
        return ""
    s = re.sub(r"(?i)<br\s*/?>|</(p|li|h\d|div|ul)>", " \n ", s)
    s = _TAG_RE.sub(" ", s)
    s = html.unescape(s)
    return _WS_RE.sub(" ", s).strip()


def words(s: str) -> list[str]:
    return [w.lower() for w in WORD_RE.findall(s)]


def content_words(s: str) -> list[str]:
    return [w for w in words(s) if w not in STOPWORDS and len(w) > 1 and not w.isdigit()]


def html_word_spans(raw: str) -> list[tuple[int, int, str]]:
    """Words of the raw HTML string outside tags, with char offsets into the raw string.

    Offsets let word-level labels line up with the synthetic ground-truth char spans.
    """
    out = []
    pos = 0
    for m in re.finditer(r"<[^>]*>", raw + "<>"):
        chunk = raw[pos : m.start()]
        for w in WORD_RE.finditer(chunk):
            out.append((pos + w.start(), pos + w.end(), w.group().lower()))
        pos = m.end()
    return out
