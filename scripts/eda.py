"""Step 1: explore the data and estimate how much keyword stuffing there is.

Runs on train + val only. The test split is never loaded here.
Every per-word statistic (category distributions, entropy) is fit on TRAIN only.

Outputs: reports/eda.md, reports/eda_scores.csv, reports/eda_metrics.json
Usage:   python scripts/eda.py [--config configs/default.yaml]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import load_config, resolve, save_json, set_seed  # noqa: E402
from data import load_data, load_split, make_splits  # noqa: E402
from features import (TAG_BLOCK_RE, fit_word_category, foreign_word_share, gt_junk_ratio,  # noqa: E402
                      list_share, repeated_ngram_share)
from text import content_words, strip_html, words  # noqa: E402

# ---------------------------------------------------------------------------- report helpers
def describe(s: pd.Series) -> dict:
    q = s.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    return {"mean": round(s.mean(), 1), "p05": q[0.05], "p25": q[0.25], "p50": q[0.5], "p75": q[0.75],
            "p95": q[0.95], "max": s.max()}


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def example_block(r, d, i) -> str:
    txt = r["_desc_text"]
    short = txt if len(txt) <= 600 else txt[:380] + " … " + txt[-200:]
    return (f"**{i}. [{r[d['label_col']]}] {r[d['title_col']]}**  \n"
            f"score={r['stuff_score']:.2f} · list={r['sig_list_share']:.2f} · tags={int(r['sig_tag_blocks'])} · "
            f"rep2={r['sig_rep_bigram']:.2f} · foreign={r['sig_foreign_share']:.2f} · "
            f"entropy={r['sig_mean_entropy']:.2f} · sim={r['sig_title_desc_sim']:.2f} · "
            f"tail_sim={r['sig_tail_sim']:.2f}  \n"
            f"> {short}\n")


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    d, e = cfg["data"], cfg["eda"]
    T, D, Y, TS = d["title_col"], d["desc_col"], d["label_col"], d.get("timestamp_col")

    full = load_data(cfg)
    split = make_splits(full, cfg)  # writes data/splits.csv; deterministic
    split_counts = split.value_counts().to_dict()
    split_dates = {s: (str(full.loc[split == s, TS].min().date()), str(full.loc[split == s, TS].max().date()))
                   for s in ("train", "val", "test")} if TS else {}
    split_balance = pd.crosstab(full[Y], split)[["train", "val", "test"]]
    del full  # from here on only train+val exists in this script

    df = load_split(load_data(cfg), cfg, ("train", "val")).reset_index(drop=True)
    train = df[df.split == "train"]
    has_gt = all(c in df for c in d.get("gt_cols", []))

    # ---------------- profile
    df["_desc_text"] = df[D].map(strip_html)
    df["title_words"] = df[T].map(lambda s: len(words(s)))
    df["desc_words"] = df["_desc_text"].map(lambda s: len(words(s)))
    df["desc_chars_raw"] = df[D].str.len()
    df["html_share"] = 1 - df["_desc_text"].str.len() / df["desc_chars_raw"].clip(lower=1)
    lengths = {"title_words": describe(df["title_words"]), "desc_words": describe(df["desc_words"]),
               "desc_chars_raw": describe(df["desc_chars_raw"])}
    balance = df[Y].value_counts()
    imbalance_ratio = round(balance.max() / balance.min(), 2)

    # duplicates
    dup_title = int(df[T].duplicated(keep=False).sum())
    dup_desc = int(df[D].duplicated(keep=False).sum())
    dup_pair = int(df.duplicated([T, D], keep=False).sum())
    dup_desc_diff_label = int(df.groupby(D)[Y].nunique().gt(1).sum())
    tv = TfidfVectorizer(ngram_range=(1, 2), min_df=1).fit(df[T])
    tm = tv.transform(df[T])
    sim = cosine_similarity(tm)
    np.fill_diagonal(sim, 0)
    near_dup_pairs = int((np.triu(sim) > 0.9).sum())

    # ---------------- stuffing signals
    cats, dist, ent = fit_word_category(train, T, Y, e["min_word_count"])
    df["_cw"] = df["_desc_text"].map(content_words)
    df["sig_list_share"] = df["_desc_text"].map(list_share)
    df["sig_tag_blocks"] = df["_desc_text"].map(lambda s: len(TAG_BLOCK_RE.findall(s)))
    tw = df[T].map(lambda s: set(content_words(s)))
    df["sig_rep_bigram"] = [repeated_ngram_share(ws, 2, t) for ws, t in zip(df["_cw"], tw)]
    df["sig_rep_trigram"] = [repeated_ngram_share(ws, 3, t) for ws, t in zip(df["_cw"], tw)]
    df["sig_mean_entropy"] = df["_cw"].map(lambda ws: np.mean([ent[w] for w in ws if w in ent]) if any(w in ent for w in ws) else np.nan)
    df["sig_high_entropy_share"] = df["_cw"].map(lambda ws: np.mean([ent[w] > 0.6 for w in ws if w in ent]) if any(w in ent for w in ws) else np.nan)
    fw = [foreign_word_share(ws, y, cats, dist, e["foreign_p_label_max"], e["foreign_p_top_min"]) for ws, y in zip(df["_cw"], df[Y])]
    df["sig_foreign_share"] = [a for a, _ in fw]

    # title–description similarity (TF-IDF fit on train text). Sentence embeddings come in Step 4.
    vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 1), min_df=2, stop_words="english")
    vec.fit(pd.concat([train[T], train[D].map(strip_html)]))
    tt, dd = vec.transform(df[T]), vec.transform(df["_desc_text"])
    df["sig_title_desc_sim"] = np.asarray((tt.multiply(dd)).sum(1)).ravel()
    tails = df["_desc_text"].map(lambda s: " ".join(s.split()[-int(max(8, 0.3 * len(s.split()))):]))
    df["sig_tail_sim"] = np.asarray(tt.multiply(vec.transform(tails)).sum(1)).ravel()

    # composite: mean of z-scores; low similarity counts as stuffing
    parts = {"sig_list_share": 1, "sig_tag_blocks": 1, "sig_rep_bigram": 1, "sig_foreign_share": 1,
             "sig_high_entropy_share": 1, "sig_title_desc_sim": -1, "sig_tail_sim": -1}
    z = pd.DataFrame({c: s * (df[c].fillna(df[c].median()) - df[c].mean()) / (df[c].std() + 1e-9) for c, s in parts.items()})
    df["stuff_score"] = z.mean(axis=1)

    # rule-based "looks stuffed" flag (no GT used) for prevalence estimate
    th = e["rule_thresholds"]
    rules = {
        "tag_block_present": df["sig_tag_blocks"] > 0,
        f"list_share > {th['list_share']}": df["sig_list_share"] > th["list_share"],
        f"rep_bigram (non-title) > {th['rep_bigram']}": df["sig_rep_bigram"] > th["rep_bigram"],
        f"foreign_share > {th['foreign_share']}": df["sig_foreign_share"] > th["foreign_share"],
        f"tail_sim < {th['tail_sim']}": df["sig_tail_sim"] < th["tail_sim"],
    }
    df["rule_votes"] = pd.DataFrame(rules).sum(axis=1)
    df["rule_flag"] = df["rule_votes"] >= th["min_votes"]
    prevalence = {k: float(v.mean()) for k, v in rules.items()}
    flag_key = f"rule_flag (>= {th['min_votes']} votes)"
    prevalence[flag_key] = float(df["rule_flag"].mean())
    by_cat = df.groupby(Y).agg(n=("stuff_score", "size"), rule_flag=("rule_flag", "mean"),
                               foreign=("sig_foreign_share", "mean"), sim=("sig_title_desc_sim", "mean")).sort_values("rule_flag", ascending=False)
    by_q = None
    if TS:
        df["_q"] = pd.to_datetime(df[TS]).dt.to_period("Q").astype(str)
        by_q = df.groupby("_q").agg(n=("rule_flag", "size"), rule_flag=("rule_flag", "mean"),
                                    foreign=("sig_foreign_share", "mean"))

    # which categories do the foreign words come from? (trend sources)
    src = Counter()
    for ws, y in zip(df["_cw"], df[Y]):
        li = cats.index(y)
        for w in ws:
            p = dist.get(w)
            if p is not None and p[li] < e["foreign_p_label_max"] and p.max() > e["foreign_p_top_min"]:
                src[cats[int(p.argmax())]] += 1
    top_entropy = sorted(((w, h) for w, h in ent.items()), key=lambda x: -x[1])[:15]

    # ---------------- synthetic ground truth check (only possible because the data is synthetic)
    gt = {}
    if has_gt:
        df["gt_junk_ratio"] = [gt_junk_ratio(r, s) for r, s in zip(df[D], df["gt_junk_spans"])]
        df["gt_stuffed"] = df["gt_junk_ratio"] > 0
        gt["gt_stuffed_share"] = float(df["gt_stuffed"].mean())
        gt["gt_mean_junk_word_ratio_when_stuffed"] = float(df.loc[df.gt_stuffed, "gt_junk_ratio"].mean())
        gt["signals"] = {}
        for c in list(parts) + ["sig_rep_trigram", "sig_mean_entropy", "stuff_score"]:
            x = df[c].fillna(df[c].median())
            sgn = parts.get(c, 1)
            gt["signals"][c] = {"spearman_vs_junk_ratio": round(float(spearmanr(x, df.gt_junk_ratio).statistic), 3),
                                "auc_stuffed": round(float(roc_auc_score(df.gt_stuffed, sgn * x)), 3)}
        rf = df["rule_flag"]
        gt["rule_flag_precision"] = float((rf & df.gt_stuffed).sum() / max(rf.sum(), 1))
        gt["rule_flag_recall"] = float((rf & df.gt_stuffed).sum() / max(df.gt_stuffed.sum(), 1))
        types = df["gt_stuff_types"].fillna("").str.split("|").explode()
        gt["types"] = types[types != ""].value_counts().to_dict()
        # recall of rule_flag by stuffing type: which styles do the rules miss?
        per_type = {}
        for t in gt["types"]:
            m = df["gt_stuff_types"].fillna("").str.contains(t)
            per_type[t] = round(float(df.loc[m, "rule_flag"].mean()), 3)
        gt["rule_flag_recall_by_type"] = per_type

    # ---------------- examples
    n = e["n_examples"]
    most = df.sort_values("stuff_score", ascending=False).head(n)
    clean = df.sort_values("stuff_score", ascending=True).head(n)

    # ---------------- write outputs
    keep = [d["id_col"], "split", Y, T, "stuff_score", "rule_flag"] + [c for c in df if c.startswith("sig_")]
    if has_gt:
        keep += ["gt_junk_ratio", "gt_stuffed"]
    df[keep].to_csv(resolve(e["scores_path"]), index=False)

    metrics = {"run_at": datetime.now().isoformat(timespec="seconds"), "config": cfg, "rows_analysed": len(df),
               "split_counts": split_counts, "split_dates": split_dates, "lengths": lengths,
               "class_balance": balance.to_dict(), "imbalance_ratio": imbalance_ratio,
               "duplicates": {"rows_with_dup_title": dup_title, "rows_with_dup_desc": dup_desc,
                              "rows_with_dup_title_and_desc": dup_pair, "descs_with_conflicting_labels": dup_desc_diff_label,
                              "near_dup_title_pairs_cos_gt_0.9": near_dup_pairs},
               "prevalence": prevalence, "foreign_word_source_categories": dict(src.most_common()),
               "ground_truth_check": gt}
    save_json(metrics, e["metrics_path"])

    L = []
    L.append("# Step 1 — EDA: product catalog and keyword stuffing\n")
    L.append(f"_Generated {metrics['run_at']} by `scripts/eda.py` with `{Path(cfg['_config_path']).name}`, seed {cfg['seed']}. "
             f"Analysed **train + val only ({len(df)} rows)**; the test split was not loaded._\n")
    L.append("> **Data note:** this is the synthetic catalog from `scripts/generate_synthetic.py`. Because it is synthetic, "
             "we know exactly which words were injected (`gt_junk_spans`), so the stuffing signals below can be scored "
             "against ground truth. A real catalog will not have this, and its stuffing will be messier.\n")
    L.append("## 1. Splits\n")
    L.append(f"Time-based split on `{TS}` (spam trends drift): " +
             ", ".join(f"**{k}** {v} rows ({split_dates.get(k, ('', ''))[0]} → {split_dates.get(k, ('', ''))[1]})"
                       for k, v in split_counts.items()) + ". Saved to `data/splits.csv`.\n")
    L.append("Class counts per split (a time split is not stratified, so check that every class reaches val/test):\n")
    L.append(md_table(split_balance.reset_index()) + "\n")
    L.append("## 2. Lengths\n")
    L.append(md_table(pd.DataFrame(lengths).T.reset_index().rename(columns={"index": "field"})) + "\n")
    L.append(f"HTML markup is on average **{df['html_share'].mean():.0%}** of the raw `{D}` characters; "
             f"{(df['html_share'] < 0.02).mean():.0%} of descriptions are plain text.\n")
    L.append(f"## 3. `{Y}` balance\n")
    L.append(f"{len(balance)} flat categories, max/min ratio **{imbalance_ratio}** (mild imbalance).\n")
    L.append(md_table(balance.rename("rows").reset_index()) + "\n")
    L.append("## 4. Duplicates\n")
    for k, v in metrics["duplicates"].items():
        L.append(f"- {k.replace('_', ' ')}: **{v}**")
    L.append("\nThe duplicated descriptions are relistings (the same description with a lightly edited title). "
             "Before Step 4, group them so that one product cannot appear in both train and test.\n")
    L.append("## 5. How much stuffing is there?\n")
    L.append("Signals per description (word-category statistics fitted on **train titles only**):\n")
    L.append("- **list share**: share of words inside runs of 4 or more short items separated by `, | ; /`\n"
             "- **tag blocks**: count of `Tags:` / `Keywords:` / `Search Terms:` / `You may also like:` headers\n"
             "- **rep bigram**: share of repeated content-word bigrams\n"
             "- **foreign share**: share of known words with p(label | word) < "
             f"{e['foreign_p_label_max']} and another category above {e['foreign_p_top_min']}\n"
             "- **high-entropy share**: share of words whose category distribution is spread out (normalised entropy > 0.6)\n"
             "- **title–desc sim / tail sim**: TF-IDF cosine of the title with the whole description and with its last 30%\n")
    L.append("Prevalence of each rule. Thresholds are in `configs/default.yaml` (`eda.rule_thresholds`). They were chosen by "
             "looking at the signal distributions; on real data, calibrate them on a small hand-checked sample. "
             "A description is flagged when enough rules vote for it:\n")
    for k, v in prevalence.items():
        L.append(f"- {k.replace('_', ' ')}: **{v:.1%}**")
    L.append(f"\nBy roughly this estimate, **~{prevalence[flag_key]:.0%}** of descriptions in train + val carry some stuffing.\n")
    L.append("By category (rule flag rate, mean foreign share, mean title–desc similarity):\n")
    L.append(md_table(by_cat.reset_index()) + "\n")
    if by_q is not None:
        L.append("By quarter. Stuffing increases over time, which is why the split is by time:\n")
        L.append(md_table(by_q.reset_index().rename(columns={"_q": "quarter"})) + "\n")
    L.append("Categories that the foreign words come from (the \"trending\" sources sellers copy from):\n")
    L.append(md_table(pd.Series(src).sort_values(ascending=False).rename("foreign_words").reset_index().rename(columns={"index": "source_category"})) + "\n")
    L.append("The highest-entropy title words are generic and not junk, which is why entropy alone is a weak signal: "
             + ", ".join(f"`{w}` ({h:.2f})" for w, h in top_entropy) + "\n")
    if gt:
        L.append("## 6. Signal quality against synthetic ground truth\n")
        L.append(f"Ground truth: **{gt['gt_stuffed_share']:.1%}** of train + val descriptions contain injected or gift-spam words; "
                 f"in those, on average **{gt['gt_mean_junk_word_ratio_when_stuffed']:.1%}** of the words are junk. "
                 f"The rule flag reaches precision **{gt['rule_flag_precision']:.2f}** and recall **{gt['rule_flag_recall']:.2f}**.\n")
        sig = pd.DataFrame(gt["signals"]).T.reset_index().rename(columns={"index": "signal"})
        L.append(md_table(sig) + "\n")
        L.append("Rule-flag recall by stuffing type (`boilerplate` is same-category seller text and does not count as stuffing):\n")
        L.append(md_table(pd.Series(gt["rule_flag_recall_by_type"]).rename("recall").reset_index().rename(columns={"index": "type"})) + "\n")
    L.append(f"## 7. The {n} most-stuffed descriptions (by composite score)\n")
    L += [example_block(r, d, i + 1) for i, (_, r) in enumerate(most.iterrows())]
    L.append(f"## 8. The {n} cleanest descriptions\n")
    L += [example_block(r, d, i + 1) for i, (_, r) in enumerate(clean.iterrows())]
    resolve(e["report_path"]).write_text("\n".join(L), encoding="utf-8")

    # ---------------- console summary
    pd.set_option("display.width", 200, "display.max_colwidth", 110)
    print(f"rows analysed (train+val): {len(df)}  splits: {split_counts}")
    print("lengths:", json.dumps(lengths, default=str))
    print("duplicates:", metrics["duplicates"])
    print("prevalence:", {k: round(v, 3) for k, v in prevalence.items()})
    if gt:
        print("GT stuffed share:", round(gt["gt_stuffed_share"], 3), " rule P/R:",
              round(gt["rule_flag_precision"], 3), round(gt["rule_flag_recall"], 3))
        print(pd.DataFrame(gt["signals"]).T)
        print("rule recall by type:", gt["rule_flag_recall_by_type"])
    print(f"\nwrote {resolve(e['report_path'])}")


if __name__ == "__main__":
    main()
