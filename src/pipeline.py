"""Shared Step 4+ pipeline: training items (with padding augmentation), embeddings, A-D feature vectors."""
from __future__ import annotations

import json
import random

import numpy as np
import pandas as pd

from config import get_device, resolve
from data import load_data, load_split
from embed import Embedder, chunk_texts, chunk_weights, title_filter_weights, weighted_pool
from evaluate import stuffing_level
from features import gt_junk_ratio
from tagger import BertTagger
from text import html_word_spans, strip_html
from weak_labels import build_vocab, inject


def load_p_junk(cfg: dict, df: pd.DataFrame, tagger: BertTagger) -> list[np.ndarray]:
    """Per-word p(junk): out-of-fold for TRAIN / full model for VAL (from the cleaned CSV); tagger for the rest."""
    d = cfg["data"]
    cl = pd.read_csv(resolve(cfg["tagger"]["cleaned_path"]))
    cached = {i: np.array([p for _, p in json.loads(s)]) for i, s in zip(cl[d["id_col"]], cl["word_p_junk"])}
    missing = [k for k, i in enumerate(df[d["id_col"]]) if i not in cached]
    fresh = tagger.predict_many([(df[d["desc_col"]].iloc[k], df[d["title_col"]].iloc[k]) for k in missing])
    fresh = dict(zip(missing, fresh))
    out = []
    for k, (i, raw) in enumerate(zip(df[d["id_col"]], df[d["desc_col"]])):
        p = fresh[k] if k in fresh else cached[i]
        assert len(p) == len(html_word_spans(raw)), f"word count mismatch for {i}"
        out.append(p)
    return out


def make_items(cfg: dict, tagger: BertTagger, splits: tuple[str, ...]) -> pd.DataFrame:
    """Rows of `splits` plus padded TRAIN copies; adds p_junk, has_desc and (if GT exists) stuffing level."""
    d, cc = cfg["data"], cfg["classifier"]
    T, D, Y, ID = d["title_col"], d["desc_col"], d["label_col"], d["id_col"]
    df = load_split(load_data(cfg), cfg, splits).reset_index(drop=True)
    if "gt_junk_spans" in df:
        df["level"] = [stuffing_level(gt_junk_ratio(r, s), cc["heavy_min"]) for r, s in zip(df[D], df["gt_junk_spans"])]
    else:
        df["level"] = "unknown"
    df["p_junk"] = load_p_junk(cfg, df, tagger)
    df["is_pad"] = False

    # synthetic padding copies of TRAIN rows (vocab learnt from train titles only)
    train = df[df.split == "train"]
    vocab = build_vocab(train, T, Y, cfg["eda"]["min_word_count"])
    rng = random.Random(cfg["seed"])
    src = train.sample(frac=cc["pad_frac"], random_state=cfg["seed"])
    pads = []
    for _, r in src.iterrows():
        new, _, _ = inject(r[D], r[Y], vocab, rng)
        pads.append({**r.to_dict(), ID: f"{r[ID]}#pad", D: new, "is_pad": True, "level": "padded"})
    pad = pd.DataFrame(pads)
    pad["p_junk"] = tagger.predict_many(list(zip(pad[D], pad[T])))
    df = pd.concat([df, pad], ignore_index=True)

    # drop the description for a fixed share of TRAIN rows (same rows for every setup)
    rs = np.random.default_rng(cfg["seed"])
    is_tr = (df.split == "train").to_numpy()
    df["has_desc"] = 1.0
    drop = rs.random(len(df)) < cc["drop_desc_frac"]
    df.loc[is_tr & drop, "has_desc"] = 0.0
    df.loc[df[D].map(lambda s: len(html_word_spans(s)) == 0), "has_desc"] = 0.0
    return df


# ---------------------------------------------------------------------------- embeddings + features
def embed_items(df: pd.DataFrame, cfg: dict, emb: Embedder) -> dict:
    d, e, thr = cfg["data"], cfg["embed"], cfg["tagger"]["threshold"]
    size = e["chunk_words"]
    title = emb.encode(df[d["title_col"]].tolist())
    raw_desc = emb.encode([strip_html(s) for s in df[d["desc_col"]]])
    orig_chunks, d_chunks, d_weights, jr = [], [], [], []
    texts_o, texts_d = [], []
    for raw, p in zip(df[d["desc_col"]], df["p_junk"]):
        to = chunk_texts(raw, size)
        td = chunk_texts(raw, size, keep=p < thr)
        texts_o.append(to); texts_d.append(td)
        d_weights.append(chunk_weights(p, size))
        jr.append(float((p >= thr).mean()) if len(p) else 0.0)
    flat_o = emb.encode([t for ts in texts_o for t in ts])
    flat_d = emb.encode([t for ts in texts_d for t in ts])
    i = j = 0
    for to, td in zip(texts_o, texts_d):
        orig_chunks.append(flat_o[i:i + len(to)]); i += len(to)
        d_chunks.append(flat_d[j:j + len(td)]); j += len(td)
    emb.save_cache()
    return {"title": title, "raw_desc": raw_desc, "orig_chunks": orig_chunks, "d_chunks": d_chunks,
            "d_weights": d_weights, "junk_ratio": np.array(jr)}


def features(setup: str, E: dict, has: np.ndarray, tau: float | None = None) -> np.ndarray:
    t = E["title"]
    h = has[:, None]
    if setup == "A":
        return t
    if setup == "B":
        return np.hstack([t, E["raw_desc"] * h, h])
    if setup == "C":
        pooled = np.stack([weighted_pool(c, title_filter_weights(c, t[k], tau)) if len(c) else np.zeros(t.shape[1])
                           for k, c in enumerate(E["orig_chunks"])])
        return np.hstack([t, pooled * h, h])
    if setup == "D":
        return np.stack([d_vector(t[k], c, w, jr, hk) for k, (c, w, jr, hk) in
                         enumerate(zip(E["d_chunks"], E["d_weights"], E["junk_ratio"], has))])
    raise ValueError(setup)


def d_vector(title_emb: np.ndarray, chunk_embs: np.ndarray, weights: np.ndarray, junk_ratio: float,
             has_desc: float) -> np.ndarray:
    """Setup D input: [title_emb, junk-weighted desc_emb, junk_ratio, title-desc cosine, has_desc]."""
    pooled = weighted_pool(chunk_embs, weights) if len(chunk_embs) else np.zeros_like(title_emb)
    sim = float(pooled @ title_emb)
    return np.hstack([title_emb, pooled * has_desc, [junk_ratio * has_desc, sim * has_desc, has_desc]]).astype(np.float32)


class Predictor:
    """End-to-end setup D: junk tagger -> cleaned, junk-weighted chunks -> Qwen3 embeddings -> MLP."""

    def __init__(self, cfg: dict, device: str | None = None):
        from classifier import load_classifier
        self.device = device or get_device()
        art = resolve(cfg["classifier"]["artifacts_dir"])
        self.mlp, self.meta = load_classifier(art / "D_mlp.pt", self.device)
        self.tagger = BertTagger.load(resolve(cfg["tagger"]["artifacts_dir"]) / "bert", cfg["tagger"]["bert"], self.device)
        e = cfg["embed"]
        self.emb = Embedder(self.meta["embed_model"], e["batch_size"], e["max_seq_length"], None, self.device)
        self.size, self.thr = self.meta["chunk_words"], self.meta["threshold"]
        rp = art / "routing.json"
        self.review_tau = json.loads(rp.read_text())["tau"] if rp.exists() else None

    def predict_many(self, titles: list[str], descs: list[str]) -> list[dict]:
        """Predict product_cat for each (title, desc) pair."""
        from classifier import predict_proba
        from tagger import clean_description
        ps = self.tagger.predict_many(list(zip(descs, titles)))
        texts, spans = [], []
        for t, raw, p in zip(titles, descs, ps):
            ch = chunk_texts(raw, self.size, keep=p < self.thr)
            spans.append((len(texts), len(ch)))
            texts += [t] + ch
        ev = self.emb.encode(texts)
        X = []
        for (s0, n), raw, p in zip(spans, descs, ps):
            has = 1.0 if len(p) else 0.0
            jr = float((p >= self.thr).mean()) if len(p) else 0.0
            X.append(d_vector(ev[s0], ev[s0 + 1:s0 + 1 + n], chunk_weights(p, self.size), jr, has))
        probs = predict_proba(self.mlp, np.stack(X), self.device)
        out = []
        for raw, p, pr in zip(descs, ps, probs):
            k = int(pr.argmax())
            words = [w for *_, w in html_word_spans(raw)]
            r = {"product_cat": self.meta["classes"][k], "confidence": round(float(pr[k]), 4),
                 "product_desc_clean": clean_description(raw, p, self.thr),
                 "junk_ratio": round(float((p >= self.thr).mean()) if len(p) else 0.0, 4),
                 "word_p_junk": [[w, round(float(x), 3)] for w, x in zip(words, p)]}
            if self.review_tau is not None:
                r["needs_review"] = bool(pr[k] < self.review_tau)
            out.append(r)
        return out

    def predict(self, title: str, desc: str) -> dict:
        return self.predict_many([title], [desc])[0]
