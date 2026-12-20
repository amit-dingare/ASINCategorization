"""Description-level stuffing signals (Step 1) reused as weak-rule inputs (Step 2)."""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from text import content_words, html_word_spans, words

TAG_BLOCK_RE = re.compile(
    r"(?i)\b(tags|keywords|search terms|related searches|also search for|you may also like|"
    r"also great for|compatible items)\s*:")
# a run of >=4 short items separated by , | ; /
LIST_RUN_RE = re.compile(r"(?:[^,|;/.:\n<>]{1,40}\s*[,|;/]\s*){3,}[^,|;/.:\n<>]{1,40}")


# ---------------------------------------------------------------------------- signals
def list_share(text: str) -> float:
    """Share of words inside runs of >=4 short items separated by , | ; /."""
    n = len(words(text))
    if not n:
        return 0.0
    covered = 0
    for m in LIST_RUN_RE.finditer(text):
        items = re.split(r"[,|;/]", m.group())
        if np.mean([len(it.split()) for it in items]) <= 4:
            covered += len(words(m.group()))
    return min(covered / n, 1.0)


def repeated_ngram_share(ws: list[str], n: int, title_ws: set[str] = frozenset()) -> float:
    """Share of n-grams that are repeats, ignoring n-grams made only of title words
    (repeating the product name is normal; repeating an unrelated phrase is stuffing)."""
    grams = list(zip(*[ws[i:] for i in range(n)]))
    if not grams:
        return 0.0
    c = Counter(g for g in grams if not set(g) <= title_ws)
    return sum(v - 1 for v in c.values() if v > 1) / len(grams)


def fit_word_category(
    train: pd.DataFrame, title_col: str, label_col: str, min_count: int
) -> tuple[list[str], dict[str, np.ndarray], dict[str, float]]:
    """p(category | word) from TRAIN titles (titles are much cleaner than descriptions)."""
    counts: dict[str, Counter] = defaultdict(Counter)
    for t, y in zip(train[title_col], train[label_col]):
        for w in set(content_words(t)):
            counts[w][y] += 1
    cats = sorted(train[label_col].unique())
    k = len(cats)
    dist, ent = {}, {}
    for w, c in counts.items():
        tot = sum(c.values())
        if tot < min_count:
            continue
        p = np.array([(c[cat] + 0.1) / (tot + 0.1 * k) for cat in cats])  # light smoothing
        dist[w] = p
        ent[w] = float(-(p * np.log(p)).sum() / np.log(k))  # normalised to [0, 1]
    return cats, dist, ent


def foreign_word_share(
    ws: list[str], label: str, cats: list[str], dist: dict[str, np.ndarray], p_label_max: float, p_top_min: float
) -> tuple[float, int]:
    """Share of known words that clearly belong to a category other than `label`."""
    li = cats.index(label)
    known = [dist[w] for w in ws if w in dist]
    if not known:
        return 0.0, 0
    foreign = sum(1 for p in known if p[li] < p_label_max and p.max() > p_top_min)
    return foreign / len(known), len(known)


def gt_junk_ratio(raw: str, spans_json: str, kinds: tuple[str, ...] = ("injected", "gift")) -> float:
    """Synthetic-only: share of description words inside ground-truth junk spans."""
    spans = [s for s in json.loads(spans_json) if s[2] in kinds]
    ws = html_word_spans(raw)
    if not ws:
        return 0.0
    junk = sum(1 for a, b, _ in ws if any(s0 <= a and b <= s1 for s0, s1, _ in spans))
    return junk / len(ws)
