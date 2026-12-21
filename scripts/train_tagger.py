"""Steps 2 + 3: build junk labels, train the LightGBM and DistilBERT junk taggers, write cleaned descriptions.

TRAIN rows get out-of-fold predictions (the tagger that cleans a row never trained on it), so Step 4
can train on tagger-processed text. VAL rows are cleaned by the full-train tagger and used for
evaluation against the synthetic ground truth. The TEST split is not loaded.

Real data has no ground-truth junk columns (`data.gt_cols`). Then the taggers are still trained and
the cleaned descriptions still written, but the GT-based scoring (tagger metrics, weak-label quality,
stuffing levels) is skipped and the report says so.

Outputs: artifacts/tagger/{lgbm.txt, bert/}, data/products_cleaned.csv, reports/tagger.md,
         reports/tagger_metrics.json
Usage:   python scripts/train_tagger.py [--config configs/default.yaml]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import get_device, load_config, resolve, save_json, set_seed  # noqa: E402
from data import duplicate_groups, load_data, load_split  # noqa: E402
from features import gt_junk_ratio  # noqa: E402
from tagger import BertTagger, LgbmTagger, clean_description, word_metrics  # noqa: E402
from text import html_word_spans, strip_html  # noqa: E402
from weak_labels import (LabelModel, build_labels, build_vocab, gt_lookup, label_quality,  # noqa: E402
                         labelling_functions, spans_to_word_labels)


def train_taggers(train: pd.DataFrame, cfg: dict, seed: int) -> tuple[LgbmTagger, BertTagger, dict]:
    """Fit vocab + labels + both taggers on `train` only."""
    d, tc = cfg["data"], cfg["tagger"]
    vocab = build_vocab(train, d["title_col"], d["label_col"], cfg["eda"]["min_word_count"],
                        desc_col=d["desc_col"], clean_frac=cfg["weak_labels"]["desc_vocab_clean_frac"])
    examples, stats = build_labels(train, cfg, vocab, seed)
    t0 = time.time()
    lgbm = LgbmTagger(vocab, tc["lgbm"], seed).fit(examples)
    stats["lgbm_device"] = lgbm.device
    stats["lgbm_train_s"] = round(time.time() - t0, 1)
    t0 = time.time()
    bert = BertTagger(tc["bert"], seed).fit(examples)
    stats["bert_train_s"] = round(time.time() - t0, 1)
    stats["examples"] = examples
    stats["vocab"] = vocab
    return lgbm, bert, stats


def predict_rows(df: pd.DataFrame, cfg: dict, lgbm: LgbmTagger, bert: BertTagger) -> tuple[list, list]:
    d = cfg["data"]
    pairs = list(zip(df[d["desc_col"]], df[d["title_col"]]))
    return [lgbm.predict_proba(r, t) for r, t in pairs], bert.predict_many(pairs)


def level_of(r: float) -> str:
    return "clean" if r == 0 else ("light" if r < 0.25 else "heavy")


def evaluate(df: pd.DataFrame, preds: dict[str, list], thr: float) -> dict:
    """Word metrics overall, by stuffing level and by stuffing type, against synthetic GT."""
    gold = [spans_to_word_labels(r, json.loads(s)) for r, s in zip(df["product_desc_raw"], df["gt_junk_spans"])]
    lv = df["level"].to_numpy()
    types = df["gt_stuff_types"].fillna("").to_numpy()
    out = {}
    for name, ps in preds.items():
        m = {"overall": word_metrics(np.concatenate(gold), np.concatenate(ps), thr)}
        for L in ("clean", "light", "heavy"):
            idx = np.where(lv == L)[0]
            if len(idx):
                m[f"level={L}"] = word_metrics(np.concatenate([gold[i] for i in idx]), np.concatenate([ps[i] for i in idx]), thr)
        for t in ("inline", "end_list", "tags", "category_claim", "repeat", "gift", "boilerplate"):
            idx = [i for i, s in enumerate(types) if t in s.split("|")]
            if idx:
                m[f"type={t}"] = word_metrics(np.concatenate([gold[i] for i in idx]), np.concatenate([ps[i] for i in idx]), thr)
        m["thresholds"] = {str(x): word_metrics(np.concatenate(gold), np.concatenate(ps), x) for x in (0.3, 0.5, 0.7, 0.9)}
        out[name] = m
    return out


def md_metrics(m: dict, keys: list[str]) -> str:
    rows = ["| slice | junk P | junk R | junk F1 | **real-word recall** | words | junk words |", "|---|---|---|---|---|---|---|"]
    for k in keys:
        if k in m:
            x = m[k]
            rows.append(f"| {k} | {x['junk_precision']:.3f} | {x['junk_recall']:.3f} | {x['junk_f1']:.3f} | "
                        f"**{x['real_word_recall']:.3f}** | {x['n_words']} | {x['n_junk']} |")
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed = cfg["seed"]
    set_seed(seed)
    d, tc = cfg["data"], cfg["tagger"]
    T, D, Y, ID = d["title_col"], d["desc_col"], d["label_col"], d["id_col"]
    thr = tc["threshold"]

    df = load_split(load_data(cfg), cfg, ("train", "val")).reset_index(drop=True)
    df["product_desc_raw"] = df[D]
    has_gt = all(c in df for c in d.get("gt_cols", []))
    if has_gt:
        df["gt_ratio"] = [gt_junk_ratio(r, s) for r, s in zip(df[D], df["gt_junk_spans"])]
        df["level"] = df["gt_ratio"].map(level_of)
    else:
        print("No ground-truth junk columns found: training without GT-based evaluation.", flush=True)
        df["level"] = "unknown"
    train = df[df.split == "train"].reset_index(drop=True)
    val = df[df.split == "val"].reset_index(drop=True)

    # ---- out-of-fold predictions for TRAIN (folds by duplicate group)
    k = tc["oof_folds"]
    rng = np.random.default_rng(seed)
    g = duplicate_groups(train, cfg)
    fold_of_group = rng.integers(0, k, size=g.max() + 1)
    fold = fold_of_group[g.to_numpy()]
    oof_l, oof_b = [None] * len(train), [None] * len(train)
    for f in range(k):
        print(f"[fold {f + 1}/{k}] training taggers on {int((fold != f).sum())} rows", flush=True)
        lg, bt, _ = train_taggers(train[fold != f].reset_index(drop=True), cfg, seed + f + 1)
        part = train[fold == f]
        pl, pb = predict_rows(part, cfg, lg, bt)
        for i, a, b in zip(part.index, pl, pb):
            oof_l[i], oof_b[i] = a, b
        del lg, bt

    # ---- full-train taggers -> VAL
    print(f"[full] training taggers on all {len(train)} train rows", flush=True)
    lgbm, bert, stats = train_taggers(train, cfg, seed)
    val_l, val_b = predict_rows(val, cfg, lgbm, bert)
    art = resolve(tc["artifacts_dir"])
    lgbm.save(art / "lgbm.txt")
    bert.save(art / "bert")

    # weak-label quality on train (vs GT) and the rule label model applied to VAL (it uses the gold label)
    examples, vocab = stats.pop("examples"), stats.pop("vocab")
    lq = label_quality(examples, gt_lookup(train, ID)) if has_gt else None
    lm = LabelModel(weights={k2: v for k2, v in stats["lf_weights"].items()},
                    prior_logit=float(np.log(cfg["weak_labels"]["prior_junk"] / (1 - cfg["weak_labels"]["prior_junk"]))))
    val_rules = [lm.predict_proba(labelling_functions(r, t, y, vocab)) for r, t, y in zip(val[D], val[T], val[Y])]

    if has_gt:
        m_val = evaluate(val, {"rules_label_model (uses gold label)": val_rules, "lgbm": val_l, "bert": val_b}, thr)
        m_oof = evaluate(train, {"lgbm": oof_l, "bert": oof_b}, thr)
    else:
        m_val, m_oof = {}, {}

    # ---- latency (GPU, single item and batched)
    sample = list(zip(val[D], val[T]))[:200]
    bert.predict_many(sample[:8])
    t0 = time.time()
    for r, t in sample[:100]:
        bert.predict_proba(r, t)
    lat_single = (time.time() - t0) / 100 * 1000
    t0 = time.time()
    bert.predict_many(sample)
    lat_batch = (time.time() - t0) / len(sample) * 1000

    # ---- cleaned descriptions (train = out-of-fold, val = full model)
    main_p = {"bert": (oof_b, val_b), "lgbm": (oof_l, val_l)}[tc["main"]]
    out = []
    for part, ps in ((train, main_p[0]), (val, main_p[1])):
        for (_, r), p in zip(part.iterrows(), ps):
            ws = html_word_spans(r[D])
            out.append({ID: r[ID], "split": r["split"], T: r[T], D: r[D],
                        "product_desc_clean": clean_description(r[D], p, thr), Y: r[Y],
                        "pred_junk_ratio": round(float((p >= thr).mean()) if len(p) else 0.0, 4),
                        "word_p_junk": json.dumps([[w, round(float(x), 3)] for (_, _, w), x in zip(ws, p)])})
    cleaned = pd.DataFrame(out)
    cleaned.to_csv(resolve(tc["cleaned_path"]), index=False)

    # ---- report
    flag = {}
    for name in ("lgbm", "bert") if has_gt else ():
        rr = m_val[name]["overall"]["real_word_recall"]
        flag[name] = rr < tc["min_real_word_recall"]
    metrics = {"run_at": datetime.now().isoformat(timespec="seconds"), "config": cfg, "labels": stats,
               "weak_label_quality_train": lq, "val": m_val, "train_oof": m_oof,
               "latency_ms": {"bert_single_item_gpu": round(lat_single, 2), "bert_batched_gpu": round(lat_batch, 2)},
               "real_word_recall_below_min": flag, "has_ground_truth": has_gt}
    save_json(metrics, tc["metrics_path"])

    keys = ["overall", "level=clean", "level=light", "level=heavy", "type=inline", "type=end_list", "type=tags",
            "type=category_claim", "type=repeat", "type=gift", "type=boilerplate"]
    L = ["# Steps 2–3 — Junk labels and junk tagger\n",
         f"_Generated {metrics['run_at']} by `scripts/train_tagger.py`, seed {seed}. Train {len(train)} rows, "
         f"val {len(val)} rows; test not loaded. Threshold p(junk) ≥ {thr}._\n",
         "## Labels (Step 2, train only, no hand labelling, no LLM)\n",
         f"- Synthetic injection: the cleanest {cfg['weak_labels']['clean_frac']:.0%} of train ({stats['n_clean_sources']} "
         f"descriptions) × {cfg['weak_labels']['injections_per_clean']} injected copies = {stats['n_injected']} examples. "
         "The injected phrases and competing categories are learnt from train titles, not taken from the generator.",
         "- Weak rules on the rest of train, combined by a label model whose rule weights are each rule's accuracy "
         "on the injected set. Words the label model is unsure about (0.3 < p < 0.7) are left out of training.",
         "- Learnt competing categories: " + "; ".join(f"{c} → {', '.join(v)}" for c, v in stats["competing_learnt"].items()),
         f"- Rule weights (log-odds): {stats['lf_weights']}",
         f"- Weak-label quality on train vs ground truth: {lq if has_gt else 'n/a (no ground-truth junk columns)'}\n",
         "## Junk tagger on VAL (Step 3)\n"]
    if has_gt:
        L.append("Real-word recall is the share of genuine product words that survive cleaning; target ≥ "
                 f"{tc['min_real_word_recall']}.\n")
        for name in ("bert", "lgbm", "rules_label_model (uses gold label)"):
            L.append(f"### {name}{'  ⚠ real-word recall below target' if flag.get(name) else ''}\n")
            L.append(md_metrics(m_val[name], keys) + "\n")
        L.append("Threshold sweep (BERT, val overall):\n")
        L.append(md_metrics(m_val["bert"]["thresholds"], ["0.3", "0.5", "0.7", "0.9"]) + "\n")
        L.append("Out-of-fold on train (these predictions produce the cleaned train text for Step 4):\n")
        L.append(md_metrics(m_oof["bert"], ["overall", "level=heavy", "type=inline"]) + "\n")
    else:
        L.append("Not scored: this dataset has no ground-truth junk columns "
                 f"({', '.join(d.get('gt_cols', []))}). To measure the tagger on real data, hand-label the junk "
                 "words of a sample of val listings and add them in that format.\n")
        L.append(f"Predicted junk ratio, val: mean {cleaned.loc[cleaned.split == 'val', 'pred_junk_ratio'].mean():.3f}.\n")
    L.append(f"Latency (BERT, {torch_device()}): {lat_single:.1f} ms per item one at a time, {lat_batch:.1f} ms per item batched. "
             f"Training time: LightGBM {stats['lgbm_train_s']}s ({stats.get('lgbm_device', 'cpu').upper()}), BERT {stats['bert_train_s']}s on full train.\n")
    vv = cleaned[cleaned.split == "val"].merge(val[[ID, "level"]], on=ID)
    if has_gt:
        L.append("## Example cleaned descriptions (val, heavy stuffing)\n")
        ex = vv[vv.level == "heavy"].head(6)
    else:
        L.append("## Example cleaned descriptions (val, highest predicted junk ratio)\n")
        ex = vv.sort_values("pred_junk_ratio", ascending=False).head(6)
    for _, r in ex.iterrows():
        before = strip_html(r[D])
        L.append(f"**[{r[Y]}] {r[T]}** (pred junk ratio {r['pred_junk_ratio']:.0%})  \n"
                 f"- before: {before[:700]}{' …' if len(before) > 700 else ''}  \n"
                 f"- after: {r['product_desc_clean'][:700]}\n")
    resolve(tc["report_path"]).write_text("\n".join(L), encoding="utf-8")

    for name in ("bert", "lgbm", "rules_label_model (uses gold label)") if has_gt else ():
        o = m_val[name]["overall"]
        print(f"VAL {name:38s} junk P {o['junk_precision']:.3f} R {o['junk_recall']:.3f} F1 {o['junk_f1']:.3f} "
              f"real-word recall {o['real_word_recall']:.3f}")
        for L_ in ("level=heavy", "type=inline", "type=category_claim"):
            x = m_val[name].get(L_)
            if x:
                print(f"     {L_:20s} junk R {x['junk_recall']:.3f} real-word recall {x['real_word_recall']:.3f}")
    print("weak-label quality (train):", lq)
    print(f"latency ms: single {lat_single:.1f}, batched {lat_batch:.1f}")
    print(f"wrote {resolve(tc['cleaned_path'])} ({len(cleaned)} rows) and {resolve(tc['report_path'])}")


def torch_device() -> str:
    import torch
    return torch.cuda.get_device_name(0) if get_device() == "cuda" else "CPU"


if __name__ == "__main__":
    main()
