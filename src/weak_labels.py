"""Step 2: word-level keep/junk labels for the junk tagger, without hand labelling.

Sources, combined per word:
  1. Synthetic injection: copies of the cleanest ~20% of TRAIN descriptions with keywords from
     competing categories inserted (end lists, "Tags:" blocks, inline). Injected words = junk,
     everything else = keep. Keyword phrases and "competing" categories are learnt from TRAIN titles.
  2. Weak rules (labelling functions) on all other TRAIN descriptions, combined by a simple label
     model whose per-rule weights are the rule accuracies measured on the injected set.
  3. LLM labels: disabled by project decision (config flag must stay false).

Word units are the words of the raw HTML outside tags (`text.html_word_spans`), so labels line up
with char offsets and with the synthetic ground truth.
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from features import LIST_RUN_RE, fit_word_category
from text import STOPWORDS, content_words, html_word_spans, strip_html

JUNK, KEEP, ABSTAIN = 1, 0, -1
HEADER_RE = re.compile(
    r"(?i)\b(tags|keywords|search terms|related searches|also search for|you may also like|also great for|"
    r"perfect for|compatible items|shop more in|best seller in|top pick in|also in)\b[^:<>.]{0,40}:")
BLOCK_END_RE = re.compile(r"(?i)</p>|<br|</li>|<p>|<h\d|$")
Span = tuple[int, int, str]


# ---------------------------------------------------------------------------- vocabulary (train only)
@dataclass
class Vocab:
    """Statistics learnt from TRAIN only; used by injection, rules and tagger features."""
    cats: list[str]
    dist: dict[str, np.ndarray]           # p(category | word)
    ent: dict[str, float]                 # normalised entropy of p(category | word)
    phrases: dict[str, list[str]]         # category -> characteristic title phrases
    competing: dict[str, list[str]]       # category -> most similar other categories
    competing_w: dict[str, np.ndarray] = field(default_factory=dict)
    desc_dist: dict[str, np.ndarray] = field(default_factory=dict)  # p(category | word) in clean descriptions


def category_phrases(titles: pd.Series, labels: pd.Series, cats: list[str], dist: dict[str, np.ndarray],
                     p_min: float = 0.6, top_k: int = 150) -> dict[str, list[str]]:
    """Runs of 1-3 consecutive title words that all point to the title's own category."""
    counts: dict[str, Counter] = {c: Counter() for c in cats}
    for t, y in zip(titles, labels):
        li = cats.index(y)
        run: list[str] = []
        for w in content_words(t) + [""]:
            p = dist.get(w)
            if p is not None and p[li] > p_min:
                run.append(w)
                continue
            for n in (1, 2, 3):
                for i in range(len(run) - n + 1):
                    counts[y][" ".join(run[i:i + n])] += 1
            run = []
    return {c: [p for p, _ in counts[c].most_common(top_k)] for c in cats}


def competing_categories(cats: list[str], dist: dict[str, np.ndarray], k: int = 3) -> dict[str, list[str]]:
    """Categories whose title vocabularies overlap most (cosine of category word profiles)."""
    words = list(dist)
    m = np.stack([dist[w] for w in words])          # words x cats
    prof = m / np.linalg.norm(m, axis=0, keepdims=True)
    sim = prof.T @ prof
    k = min(k, len(cats) - 1)
    return {c: [cats[j] for j in np.argsort(-sim[i]) if j != i][:k] for i, c in enumerate(cats)}


def word_category_dist(texts: pd.Series, labels: pd.Series, cats: list[str], min_count: int) -> dict[str, np.ndarray]:
    """Smoothed p(category | word) from document counts, over a fixed category list."""
    counts: dict[str, Counter] = {}
    for t, y in zip(texts, labels):
        for w in set(content_words(t)):
            counts.setdefault(w, Counter())[y] += 1
    k = len(cats)
    out = {}
    for w, c in counts.items():
        tot = sum(c.values())
        if tot >= min_count:
            out[w] = np.array([(c[cat] + 0.1) / (tot + 0.1 * k) for cat in cats])
    return out


def build_vocab(train: pd.DataFrame, title_col: str, label_col: str, min_count: int = 3,
                desc_col: str | None = None, clean_frac: float = 0.3) -> Vocab:
    """Title statistics, plus (if desc_col) word-category statistics from the cleanest descriptions.

    Generic words that happen to cluster in one category's titles ("works" from "Works with Alexa")
    appear in clean descriptions of every category, so `desc_dist` vetoes them as "foreign".
    """
    cats, dist, ent = fit_word_category(train, title_col, label_col, min_count)
    phrases = category_phrases(train[title_col], train[label_col], cats, dist)
    vocab = Vocab(cats, dist, ent, phrases, competing_categories(cats, dist))
    if desc_col:
        share = np.array([rule_junk_share(labelling_functions(r, t, y, vocab))
                          for r, t, y in zip(train[desc_col], train[title_col], train[label_col])])
        idx = np.argsort(share, kind="stable")[: max(1, int(round(clean_frac * len(train))))]
        clean = train.iloc[idx]
        vocab.desc_dist = word_category_dist(clean[desc_col].map(strip_html), clean[label_col], cats, min_count)
    return vocab


def rule_junk_share(lf_out: dict[str, np.ndarray]) -> float:
    """Share of words on which at least one junk-voting rule fires (1.0 for empty text)."""
    if not len(lf_out["foreign"]):
        return 1.0
    return float(np.mean(np.any(np.stack([v == JUNK for v in lf_out.values()]), axis=0)))


# ---------------------------------------------------------------------------- ground-truth helpers
def spans_to_word_labels(raw: str, spans: list, kinds: tuple[str, ...] = ("injected", "gift")) -> np.ndarray:
    """1 for each HTML word inside a span of the given kinds, else 0."""
    ws = html_word_spans(raw)
    sp = [(a, b) for a, b, k in spans if k in kinds]
    return np.array([int(any(s0 <= a and b <= s1 for s0, s1 in sp)) for a, b, _ in ws], dtype=np.int8)


# ---------------------------------------------------------------------------- 1. synthetic injection
def _sample_phrases(cat: str, vocab: Vocab, n: int, rng: random.Random) -> list[str]:
    src = rng.sample(vocab.competing[cat], k=rng.choice([1, 1, 2])) if rng.random() < 0.8 else \
        rng.sample([c for c in vocab.cats if c != cat], k=1)
    out = [rng.choice(vocab.phrases[rng.choice(src)] or ["item"]) for _ in range(n)]
    return list(dict.fromkeys(out))


def inject(raw: str, cat: str, vocab: Vocab, rng: random.Random, style: str | None = None,
           heavy: bool | None = None) -> tuple[str, list[Span], str]:
    """Insert competing-category keywords into `raw`. Returns (new_raw, junk_spans, style)."""
    style = style or rng.choice(["end_list", "tags", "inline", "mixed"])
    heavy = rng.random() < 0.5 if heavy is None else heavy
    inserts: list[tuple[int, str]] = []          # (position in raw, text); text = junk only
    blocks: list[tuple[str, str, str]] = []      # appended blocks: (prefix, junk, suffix)
    if style in ("inline", "mixed"):
        ws = html_word_spans(raw)
        n = rng.randint(6, 14) if heavy else rng.randint(2, 5)
        for kw in _sample_phrases(cat, vocab, n, rng):
            if ws:
                inserts.append((rng.choice(ws)[1], kw))
    if style in ("end_list", "tags", "mixed"):
        kws = _sample_phrases(cat, vocab, rng.randint(25, 50) if heavy else rng.randint(6, 14), rng)
        if style == "tags" or (style == "mixed" and rng.random() < 0.5):
            body = f"{rng.choice(['Tags:', 'Keywords:', 'Search Terms:'])} " + rng.choice([", ", " | "]).join(kws)
        else:
            body = rng.choice(["", "Also great for: ", "You may also like: "]) + rng.choice([", ", " ", " | "]).join(kws)
        blocks.append((" <p>", body, "</p>"))
    out, spans, pos = [], [], 0
    shift = 0
    for p, kw in sorted(inserts):
        out.append(raw[pos:p])
        start = p + shift + 1
        out.append(" " + kw)
        spans.append((start, start + len(kw), "injected"))
        shift += len(kw) + 1
        pos = p
    out.append(raw[pos:])
    new = "".join(out)
    for pre, body, suf in blocks:
        start = len(new) + len(pre)
        new = new + pre + body + suf
        spans.append((start, start + len(body), "injected"))
    return new, spans, style


# ---------------------------------------------------------------------------- 2. labelling functions
def _block_ranges(raw: str) -> list[tuple[int, int]]:
    out = []
    for m in HEADER_RE.finditer(raw):
        end = BLOCK_END_RE.search(raw, m.end() + 1).start()
        out.append((m.start(), max(end, m.end())))
    return out


def _list_ranges(raw: str, min_items: int = 5) -> list[tuple[int, int]]:
    out = []
    for m in LIST_RUN_RE.finditer(raw):
        items = re.split(r"[,|;/]", m.group())
        spec_like = np.mean([bool(re.search(r"\d|:", i)) for i in items])  # "Capacity: 10000mAh; Output: 22.5W"
        if len(items) >= min_items and np.mean([len(i.split()) for i in items]) <= 4 and spec_like < 0.5:
            out.append((m.start(), m.end()))
    return out


def _inside(a: int, b: int, ranges: list[tuple[int, int]]) -> bool:
    return any(s <= a and b <= e for s, e in ranges)


def labelling_functions(raw: str, title: str, label: str, vocab: Vocab,
                        p_label_max: float = 0.15, p_top_min: float = 0.6) -> dict[str, np.ndarray]:
    """Run every LF over the words of one description. Each returns JUNK / KEEP / ABSTAIN per word."""
    ws = html_word_spans(raw)
    n = len(ws)
    title_ws = set(content_words(title))
    li = vocab.cats.index(label) if label in vocab.cats else None
    blocks, lists = _block_ranges(raw), _list_ranges(raw)
    words = [w for *_, w in ws]
    out = {k: np.full(n, ABSTAIN, dtype=np.int8) for k in
           ("tag_block", "list_run", "foreign", "own_category", "in_title", "repeat")}
    bigram_counts = Counter(zip(words, words[1:]))
    for i, (a, b, w) in enumerate(ws):
        if _inside(a, b, blocks):
            out["tag_block"][i] = JUNK
        if _inside(a, b, lists):
            out["list_run"][i] = JUNK
        p, pdsc = vocab.dist.get(w), vocab.desc_dist.get(w)
        if li is not None:
            desc_veto = pdsc is not None and pdsc[li] >= p_label_max   # seen in clean own-category descriptions
            title_foreign = p is not None and p[li] < p_label_max and p.max() > p_top_min
            desc_foreign = p is None and pdsc is not None and pdsc[li] < p_label_max / 2 and pdsc.max() > p_top_min
            if (title_foreign and not desc_veto) or desc_foreign:
                out["foreign"][i] = JUNK
            elif (p is not None and p[li] > 0.5) or (pdsc is not None and pdsc[li] > 0.5):
                out["own_category"][i] = KEEP
        if w in title_ws:
            out["in_title"][i] = KEEP
    for i in range(n - 1):
        g = (words[i], words[i + 1])
        if bigram_counts[g] > 1 and not set(g) <= title_ws and not set(g) & STOPWORDS:
            out["repeat"][i] = out["repeat"][i + 1] = JUNK
    return out


# ---------------------------------------------------------------------------- label model
@dataclass
class LabelModel:
    """Naive-Bayes-style vote: logit = prior + sum over fired LFs of sign * log(acc / (1 - acc))."""
    weights: dict[str, float] = field(default_factory=dict)
    prior_logit: float = float(np.log(0.2 / 0.8))

    def fit(self, lf_outputs: list[dict[str, np.ndarray]], gold: list[np.ndarray], clip: float = 0.98) -> "LabelModel":
        for k in lf_outputs[0]:
            votes = np.concatenate([o[k] for o in lf_outputs])
            y = np.concatenate(gold)
            fired = votes != ABSTAIN
            acc = float((votes[fired] == y[fired]).mean()) if fired.any() else 0.5
            acc = min(max(acc, 0.5), clip)
            self.weights[k] = float(np.log(acc / (1 - acc)))
        return self

    def predict_proba(self, lf_out: dict[str, np.ndarray]) -> np.ndarray:
        n = len(next(iter(lf_out.values())))
        logit = np.full(n, self.prior_logit)
        for k, v in lf_out.items():
            w = self.weights.get(k, 0.0)
            logit += np.where(v == JUNK, w, 0.0) - np.where(v == KEEP, w, 0.0)
        return 1 / (1 + np.exp(-logit))


# ---------------------------------------------------------------------------- dataset assembly
@dataclass
class LabelledDesc:
    item_id: str
    title: str
    raw: str
    label: str
    y: np.ndarray            # per-word 0/1
    weight: np.ndarray       # per-word confidence (0 = ignore)
    source: str              # injected / injected_orig / weak


def build_labels(train: pd.DataFrame, cfg: dict, vocab: Vocab, seed: int) -> tuple[list[LabelledDesc], dict]:
    """Assemble tagger training labels from TRAIN rows only. Returns (examples, label-quality stats)."""
    d, wl = cfg["data"], cfg["weak_labels"]
    if wl.get("llm", {}).get("enabled"):
        raise NotImplementedError("LLM labels are disabled for this project (weak_labels.llm.enabled must be false)")
    T, D, Y, ID = d["title_col"], d["desc_col"], d["label_col"], d["id_col"]
    rng = random.Random(seed)
    lfs = [labelling_functions(r, t, y, vocab) for r, t, y in zip(train[D], train[T], train[Y])]
    # cleanest = fewest words any junk rule fires on
    junk_share = np.array([rule_junk_share(o) for o in lfs])
    n_clean = int(round(wl["clean_frac"] * len(train)))
    clean_idx = set(np.argsort(junk_share, kind="stable")[:n_clean].tolist())

    examples: list[LabelledDesc] = []
    inj_lfs, inj_gold = [], []
    rows = list(train[[ID, T, D, Y]].itertuples(index=False, name=None))
    for i in sorted(clean_idx):
        iid, t, raw, y = rows[i]
        examples.append(LabelledDesc(iid, t, raw, y, np.zeros(len(html_word_spans(raw)), np.int8),
                                     np.ones(len(html_word_spans(raw))), "injected_orig"))
        for k in range(wl["injections_per_clean"]):
            new, spans, style = inject(raw, y, vocab, rng)
            g = spans_to_word_labels(new, spans, kinds=("injected",))
            examples.append(LabelledDesc(f"{iid}#inj{k}", t, new, y, g, np.ones(len(g)), "injected"))
            inj_lfs.append(labelling_functions(new, t, y, vocab))
            inj_gold.append(g)
    lm = LabelModel(prior_logit=float(np.log(wl["prior_junk"] / (1 - wl["prior_junk"])))).fit(inj_lfs, inj_gold)
    lo, hi = wl["keep_below"], wl["junk_above"]
    for i, (iid, t, raw, y) in enumerate(rows):
        if i in clean_idx:
            continue
        p = lm.predict_proba(lfs[i])
        yl = (p >= 0.5).astype(np.int8)
        conf = np.where((p <= lo) | (p >= hi), np.abs(p - 0.5) * 2, 0.0) * wl["weak_weight"]
        examples.append(LabelledDesc(iid, t, raw, y, yl, conf, "weak"))
    stats = {"n_train_rows": len(train), "n_clean_sources": n_clean,
             "n_injected": sum(e.source == "injected" for e in examples),
             "lf_weights": {k: round(v, 3) for k, v in lm.weights.items()},
             "competing_learnt": vocab.competing}
    return examples, stats


def label_quality(examples: list[LabelledDesc], gt: dict[str, list]) -> dict:
    """Compare weak labels with synthetic ground truth (only possible on synthetic data)."""
    ys, ps, ws = [], [], []
    for e in examples:
        if e.source != "weak" or e.item_id not in gt:
            continue
        g = spans_to_word_labels(e.raw, gt[e.item_id])
        ys.append(g); ps.append(e.y); ws.append(e.weight > 0)
    y, p, w = np.concatenate(ys), np.concatenate(ps), np.concatenate(ws)
    cov = float(w.mean())
    yc, pc = y[w], p[w]
    tp = int(((pc == 1) & (yc == 1)).sum())
    return {"coverage": round(cov, 3),
            "junk_precision": round(tp / max(int((pc == 1).sum()), 1), 3),
            "junk_recall": round(tp / max(int((yc == 1).sum()), 1), 3),
            "keep_recall": round(int(((pc == 0) & (yc == 0)).sum()) / max(int((yc == 0).sum()), 1), 3)}


def gt_lookup(df: pd.DataFrame, id_col: str) -> dict[str, list]:
    return {i: json.loads(s) for i, s in zip(df[id_col], df["gt_junk_spans"])}
