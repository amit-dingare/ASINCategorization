"""Step 3: word-level junk taggers and description cleaning.

- `word_features` + `LgbmTagger`: LightGBM baseline on per-word features (no label needed at inference).
- `BertTagger`: DistilBERT token classifier on `product_title [SEP] product_desc` words.
- `clean_description`: drop words with p(junk) >= threshold and tidy what is left.
"""
from __future__ import annotations

import math
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from text import STOPWORDS, content_words, html_word_spans, strip_html
from weak_labels import Vocab, _block_ranges, _inside, _list_ranges

# transformers 5 swaps in Hub-downloaded kernels on model.train(); keep training offline and deterministic.
os.environ.setdefault("DISABLE_KERNEL_MAPPING", "1")

FEATURES = ["agree", "p_top_other", "p_max", "entropy", "known", "in_title", "prefix_in_title", "rel_pos",
            "in_list", "in_block", "count_in_desc", "repeat_bigram", "stopword", "numeric", "length",
            "d_agree", "d_known", "d_p_max",
            "win_agree", "win_known_foreign", "win_in_list", "win_in_title", "win_d_agree"]


# ---------------------------------------------------------------------------- features
def title_category(title: str, vocab: Vocab) -> np.ndarray:
    """Category distribution implied by the title words (uniform if none are known)."""
    ps = [vocab.dist[w] for w in content_words(title) if w in vocab.dist]
    if not ps:
        return np.full(len(vocab.cats), 1 / len(vocab.cats))
    q = np.exp(np.mean(np.log(np.stack(ps)), axis=0))
    return q / q.sum()


def _window_mean(x: np.ndarray, k: int = 3) -> np.ndarray:
    if len(x) == 0:
        return x
    c = np.convolve(x, np.ones(2 * k + 1), mode="same")
    n = np.convolve(np.ones_like(x), np.ones(2 * k + 1), mode="same")
    return c / n


def word_features(raw: str, title: str, vocab: Vocab) -> pd.DataFrame:
    """One row of FEATURES per HTML word of `raw`. Uses the title, never the label."""
    ws = html_word_spans(raw)
    n = len(ws)
    q = title_category(title, vocab)
    top = int(q.argmax())
    tw = set(content_words(title))
    tprefix = {w[:4] for w in tw if len(w) >= 4}
    blocks, lists = _block_ranges(raw), _list_ranges(raw)
    words = [w for *_, w in ws]
    cnt = Counter(words)
    bigrams = Counter(zip(words, words[1:]))
    uni = np.full(len(vocab.cats), 1 / len(vocab.cats))
    rows = []
    for i, (a, b, w) in enumerate(ws):
        p = vocab.dist.get(w)
        known = p is not None
        p = p if known else uni
        other = np.delete(p, top)
        rep = (i + 1 < n and bigrams[(w, words[i + 1])] > 1) or (i > 0 and bigrams[(words[i - 1], w)] > 1)
        pd_ = vocab.desc_dist.get(w)
        d_known = pd_ is not None
        pd_ = pd_ if d_known else uni
        rows.append([float(p @ q), float(other.max()), float(p.max()), vocab.ent.get(w, 1.0), float(known),
                     float(w in tw), float(len(w) >= 4 and w[:4] in tprefix), i / max(n - 1, 1),
                     float(_inside(a, b, lists)), float(_inside(a, b, blocks)), float(cnt[w]),
                     float(rep and w not in tw), float(w in STOPWORDS), float(w.replace(".", "").isdigit()),
                     float(len(w)), float(pd_ @ q), float(d_known), float(pd_.max())])
    base = FEATURES[:18]
    f = pd.DataFrame(rows, columns=base) if rows else pd.DataFrame(columns=base)
    foreign = ((f["known"] == 1) & (f["p_top_other"] > 0.6) & (f["agree"] < 0.15)).astype(float).to_numpy()
    f["win_agree"] = _window_mean(f["agree"].to_numpy(dtype=float))
    f["win_known_foreign"] = _window_mean(foreign)
    f["win_in_list"] = _window_mean(f["in_list"].to_numpy(dtype=float))
    f["win_in_title"] = _window_mean(f["in_title"].to_numpy(dtype=float))
    f["win_d_agree"] = _window_mean(f["d_agree"].to_numpy(dtype=float))
    return f[FEATURES]


# ---------------------------------------------------------------------------- LightGBM baseline
class LgbmTagger:
    """Per-word gradient-boosted classifier."""

    def __init__(self, vocab: Vocab, params: dict, seed: int):
        self.vocab, self.params, self.seed = vocab, params, seed
        self.model = None
        self.device = None  # set by fit: "gpu" or "cpu"

    def _fit_gpu_first(self, X: pd.DataFrame, y: np.ndarray, w: np.ndarray) -> None:
        """Try LightGBM's GPU (OpenCL) learner first; fall back to CPU if this build or machine lacks it.
        The PyPI wheel is CPU-only, so the fallback is normal unless LightGBM was built with -DUSE_GPU=1."""
        import lightgbm as lgb
        for dev in ("gpu", "cpu"):
            model = lgb.LGBMClassifier(random_state=self.seed, verbose=-1, device_type=dev, **self.params)
            try:
                model.fit(X, y, sample_weight=w)
            except lgb.basic.LightGBMError as err:
                print(f"[device] LightGBM GPU learner unavailable ({str(err).splitlines()[0]}); using CPU", flush=True)
                continue
            self.model, self.device = model, dev
            return

    def fit(self, examples) -> "LgbmTagger":
        X, y, w = [], [], []
        for e in examples:
            X.append(word_features(e.raw, e.title, self.vocab)); y.append(e.y); w.append(e.weight)
        X, y, w = pd.concat(X, ignore_index=True), np.concatenate(y), np.concatenate(w)
        m = w > 0
        self._fit_gpu_first(X[m], y[m], w[m])
        return self

    def predict_proba(self, raw: str, title: str) -> np.ndarray:
        X = word_features(raw, title, self.vocab)
        return self.model.predict_proba(X)[:, 1] if len(X) else np.zeros(0)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.booster_.save_model(str(path))


# ---------------------------------------------------------------------------- DistilBERT tagger
class BertTagger:
    """Token classifier on (title words, description words); label = first sub-token of each word."""

    def __init__(self, cfg: dict, seed: int, device: str | None = None):
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        from config import get_device
        self.cfg, self.seed, self.device = cfg, seed, device or get_device()
        torch.manual_seed(seed)
        self.tok = AutoTokenizer.from_pretrained(cfg["model_name"])
        self.model = AutoModelForTokenClassification.from_pretrained(cfg["model_name"], num_labels=2).to(self.device)

    def _chunks(self, raw: str) -> list[tuple[int, list[str]]]:
        ws = [raw[a:b] for a, b, _ in html_word_spans(raw)]
        size = self.cfg["chunk_words"]
        return [(i, ws[i:i + size]) for i in range(0, max(len(ws), 1), size)]

    def _encode(self, title: str, words: list[str]):
        title_words = title.split()[: self.cfg["max_title_words"]]
        enc = self.tok(title_words, words or ["."], is_split_into_words=True, truncation="only_second",
                       max_length=self.cfg["max_length"])
        seq = enc.sequence_ids()
        wid = enc.word_ids()
        first = []
        prev = None
        for j, (s, w) in enumerate(zip(seq, wid)):
            first.append(w if (s == 1 and w is not None and w != prev) else None)
            prev = w if s == 1 else None
        return enc, first

    def fit(self, examples) -> "BertTagger":
        import torch
        from torch.nn.utils.rnn import pad_sequence
        items = []
        for e in examples:
            for start, words in self._chunks(e.raw):
                enc, first = self._encode(e.title, words)
                lab = [-100] * len(first)
                wt = [0.0] * len(first)
                for j, wi in enumerate(first):
                    if wi is not None and start + wi < len(e.y) and e.weight[start + wi] > 0:
                        lab[j] = int(e.y[start + wi]); wt[j] = float(e.weight[start + wi])
                items.append((torch.tensor(enc["input_ids"]), torch.tensor(lab), torch.tensor(wt)))
        g = torch.Generator().manual_seed(self.seed)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.cfg["lr"], weight_decay=0.01)
        bs, epochs = self.cfg["batch_size"], self.cfg["epochs"]
        steps = epochs * math.ceil(len(items) / bs)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.cfg["lr"], total_steps=steps, pct_start=0.1)
        cw = torch.tensor([1.0, self.cfg["junk_class_weight"]], device=self.device)
        self.model.train()
        for ep in range(epochs):
            order = torch.randperm(len(items), generator=g).tolist()
            tot = 0.0
            for b in range(0, len(order), bs):
                batch = [items[i] for i in order[b:b + bs]]
                ids = pad_sequence([x[0] for x in batch], batch_first=True, padding_value=self.tok.pad_token_id).to(self.device)
                lab = pad_sequence([x[1] for x in batch], batch_first=True, padding_value=-100).to(self.device)
                wt = pad_sequence([x[2] for x in batch], batch_first=True, padding_value=0.0).to(self.device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
                    logits = self.model(input_ids=ids, attention_mask=(ids != self.tok.pad_token_id)).logits
                loss_tok = torch.nn.functional.cross_entropy(logits.float().transpose(1, 2), lab.clamp(min=0),
                                                             weight=cw, reduction="none")
                m = (lab != -100).float() * wt
                loss = (loss_tok * m).sum() / m.sum().clamp(min=1)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step(); sched.step()
                tot += loss.item()
            print(f"  bert epoch {ep + 1}/{epochs} loss {tot / math.ceil(len(order) / bs):.4f}", flush=True)
        self.model.eval()
        return self

    def predict_proba(self, raw: str, title: str) -> np.ndarray:
        return self.predict_many([(raw, title)])[0]

    def predict_many(self, pairs: list[tuple[str, str]], batch_size: int = 64) -> list[np.ndarray]:
        import torch
        from torch.nn.utils.rnn import pad_sequence
        jobs = []  # (pair index, chunk start, input ids, first-subtoken map)
        outs = [np.zeros(len(html_word_spans(r))) for r, _ in pairs]
        for k, (raw, title) in enumerate(pairs):
            for start, words in self._chunks(raw):
                enc, first = self._encode(title, words)
                jobs.append((k, start, torch.tensor(enc["input_ids"]), first))
        with torch.no_grad():
            for b in range(0, len(jobs), batch_size):
                chunk = jobs[b:b + batch_size]
                ids = pad_sequence([j[2] for j in chunk], batch_first=True, padding_value=self.tok.pad_token_id).to(self.device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
                    logits = self.model(input_ids=ids, attention_mask=(ids != self.tok.pad_token_id)).logits
                p = torch.softmax(logits.float(), -1)[..., 1].cpu().numpy()
                for (k, start, _, first), row in zip(chunk, p):
                    for j, wi in enumerate(first):
                        if wi is not None and start + wi < len(outs[k]):
                            outs[k][start + wi] = row[j]
        return outs

    @classmethod
    def load(cls, path: Path, cfg: dict, device: str | None = None) -> "BertTagger":
        """Load a tagger saved with `save` (cfg supplies chunking/length settings)."""
        t = cls(dict(cfg, model_name=str(path)), seed=0, device=device)
        t.model.eval()
        return t

    def save(self, path: Path) -> None:
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)


# ---------------------------------------------------------------------------- cleaning
_SEP_RUN = re.compile(r"(\s*[,|;/]\s*){2,}")
_EMPTY_TAG = re.compile(r"<(p|b|strong|li|h\d)[^>]*>\s*(</\1>)")


def clean_description(raw: str, p_junk: np.ndarray, threshold: float = 0.5) -> str:
    """Remove words with p(junk) >= threshold from the HTML, tidy separators, return plain text."""
    ws = html_word_spans(raw)
    keep = np.ones(len(raw), dtype=bool)
    for (a, b, _), p in zip(ws, p_junk):
        if p >= threshold:
            keep[a:b] = False
    s = "".join(c for c, k in zip(raw, keep) if k)
    s = _EMPTY_TAG.sub(" ", s)
    s = strip_html(s)
    s = _SEP_RUN.sub(" ", s)
    s = re.sub(r"(^|\s)[,|;/]+(?=\s|$)", " ", s)                 # separators left between removed words
    s = re.sub(r"(^|[.!?;,]\s*)\s*:+(?=\s|$)", r"\1", s)          # colon orphaned by a removed "Tags:" header
    s = re.sub(r"\s+([,.;:|])", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------------------- evaluation
def word_metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    """Junk precision/recall/F1 and real-word (keep) recall."""
    pred = p >= threshold
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
    keep_ok = int((~pred & (y == 0)).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return {"junk_precision": round(prec, 4), "junk_recall": round(rec, 4),
            "junk_f1": round(2 * prec * rec / max(prec + rec, 1e-9), 4),
            "real_word_recall": round(keep_ok / max(int((y == 0).sum()), 1), 4), "n_words": int(len(y)),
            "n_junk": int((y == 1).sum())}
