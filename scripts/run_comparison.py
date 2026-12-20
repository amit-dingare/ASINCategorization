"""Step 4: four-way comparison of category classifiers on one frozen embedding model.

  A) product_title only
  B) product_title + raw product_desc
  C) product_title + product_desc chunks filtered by title similarity (no tagger; cutoff chosen on VAL)
  D) product_title + product_desc chunks weighted by (1 - p_junk), + junk_ratio + title-desc similarity

Same MLP, seeds and training rows for all four. Training rows are augmented with synthetic padding
(pad_frac extra copies, tagger-processed for D) and the description is dropped for drop_desc_frac of
them. TRAIN p(junk) is out-of-fold (data/products_cleaned.csv); VAL/TEST use the full-train tagger.
VAL is used only for early stopping and C's cutoff. TEST is scored once, at the end.

Usage: python scripts/run_comparison.py [--config configs/default.yaml]
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from classifier import predict_proba, train_mlp  # noqa: E402
from config import get_device, load_config, resolve, save_json, set_seed  # noqa: E402
from embed import Embedder, chunk_texts, chunk_weights  # noqa: E402
from evaluate import LEVELS, confused_pairs, paired_bootstrap, summarize  # noqa: E402
from pipeline import d_vector, embed_items, features, make_items  # noqa: E402
from tagger import BertTagger  # noqa: E402

SETUPS = ["A", "B", "C", "D"]
SETUP_NAMES = {"A": "A) title only", "B": "B) title + raw desc", "C": "C) title + desc filtered by title sim",
               "D": "D) title + junk-weighted desc + junk_ratio + sim"}


# ---------------------------------------------------------------------------- report helpers
def fmt(vals: list[float]) -> str:
    return f"{np.mean(vals):.3f} ± {np.std(vals):.3f}" if len(vals) > 1 else f"{vals[0]:.3f}"


def results_table(res: dict, split: str) -> str:
    cols = ["accuracy", "macro_f1"] + [f"acc_{L}" for L in LEVELS]
    n = res["D"][split][0]
    head = ["setup", "accuracy", "macro-F1"] + [f"acc {L} (n={n[f'n_{L}']})" for L in LEVELS]
    rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for s in SETUPS:
        rows.append("| " + " | ".join([SETUP_NAMES[s]] + [fmt([r[c] for r in res[s][split]]) for c in cols]) + " |")
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    d, cc, e = cfg["data"], cfg["classifier"], cfg["embed"]
    Y = d["label_col"]
    device = get_device()

    t0 = time.time()
    tagger = BertTagger.load(resolve(cfg["tagger"]["artifacts_dir"]) / "bert", cfg["tagger"]["bert"], device)
    df = make_items(cfg, tagger, ("train", "val", "test"))
    emb = Embedder(e["model_name"], e["batch_size"], e["max_seq_length"], resolve(e["cache_dir"]), device)
    E = embed_items(df, cfg, emb)
    print(f"items {len(df)} (train {int((df.split == 'train').sum())} incl. {int(df.is_pad.sum())} padded), "
          f"embedded in {time.time() - t0:.0f}s", flush=True)

    classes = sorted(df[Y].unique())
    y = df[Y].map({c: i for i, c in enumerate(classes)}).to_numpy()
    has = df["has_desc"].to_numpy()
    m_tr, m_va, m_te = [(df.split == s).to_numpy() for s in ("train", "val", "test")]
    lv = df["level"].to_numpy()

    # ---- C: choose the title-similarity cutoff on VAL (first seed)
    tau_scores = {}
    for tau in cc["filter_taus"]:
        X = features("C", E, has, tau)
        mdl, _ = train_mlp(X[m_tr], y[m_tr], X[m_va], y[m_va], len(classes), cc, cc["seeds"][0], device)
        tau_scores[tau] = float((predict_proba(mdl, X[m_va], device).argmax(1) == y[m_va]).mean())
    best_tau = max(tau_scores, key=tau_scores.get)
    print(f"C cutoff chosen on val: {best_tau}  {tau_scores}", flush=True)

    # ---- train every setup with every seed; score VAL, then TEST once
    res = {s: {"val": [], "test": [], "train_info": []} for s in SETUPS}
    probs = {s: {"val": [], "test": []} for s in SETUPS}
    for s in SETUPS:
        X = features(s, E, has, best_tau)
        for seed in cc["seeds"]:
            mdl, info = train_mlp(X[m_tr], y[m_tr], X[m_va], y[m_va], len(classes), cc, seed, device)
            for split, m in (("val", m_va), ("test", m_te)):
                p = predict_proba(mdl, X[m], device)
                probs[s][split].append(p)
                res[s][split].append(summarize(y[m], p.argmax(1), lv[m]))
            res[s]["train_info"].append({"seed": seed, "best_epoch": info["best_epoch"], "best_val_loss": info["best_val_loss"]})
            if s == "D" and seed == cc["seeds"][0]:
                art = resolve(cc["artifacts_dir"])
                art.mkdir(parents=True, exist_ok=True)
                torch.save({"state_dict": mdl.state_dict(), "classes": classes, "d_in": X.shape[1],
                            "config": cc}, art / "comparison_D_seed42.pt")
        print(f"{SETUP_NAMES[s]:52s} val acc {fmt([r['accuracy'] for r in res[s]['val']])}  "
              f"test acc {fmt([r['accuracy'] for r in res[s]['test']])}  "
              f"test heavy {fmt([r['acc_heavy'] for r in res[s]['test']])}", flush=True)

    # ---- seed-ensemble predictions on TEST: confusion pairs and paired bootstrap vs D
    yt = y[m_te]
    ens = {s: np.mean(probs[s]["test"], axis=0).argmax(1) for s in SETUPS}
    names = np.array(classes)
    conf = {s: confused_pairs(names[yt], names[ens[s]], 8) for s in SETUPS}
    boot = {f"D_vs_{s}": paired_bootstrap(ens["D"] == yt, ens[s] == yt, seed=cfg["seed"]) for s in ("A", "B", "C")}
    heavy = lv[m_te] == "heavy"
    boot_heavy = {f"D_vs_{s}": paired_bootstrap((ens["D"] == yt)[heavy], (ens[s] == yt)[heavy], seed=cfg["seed"])
                  for s in ("A", "B", "C")}

    # ---- end-to-end latency for D (tagger + embeddings + MLP), single item, uncached
    mdl_d = torch.load(resolve(cc["artifacts_dir"]) / "comparison_D_seed42.pt", weights_only=False)
    from classifier import MLP
    net = MLP(mdl_d["d_in"], len(classes), cc["hidden"], cc["dropout"]).to(device)
    net.load_state_dict(mdl_d["state_dict"]); net.eval()
    sample = df[m_va].head(60)
    lat = []
    for k, (_, r) in enumerate(sample.iterrows()):
        t1 = time.perf_counter()
        p = tagger.predict_proba(r[d["desc_col"]], r[d["title_col"]])
        texts = [r[d["title_col"]]] + chunk_texts(r[d["desc_col"]], e["chunk_words"], keep=p < cfg["tagger"]["threshold"])
        ev = emb.model.encode(texts, normalize_embeddings=True, batch_size=64)
        jr = float((p >= cfg["tagger"]["threshold"]).mean())
        x = d_vector(ev[0], ev[1:], chunk_weights(p, e["chunk_words"]), jr, 1.0)[None]
        predict_proba(net, x, device)
        if device == "cuda":
            torch.cuda.synchronize()
        if k >= 10:  # warm-up excluded
            lat.append((time.perf_counter() - t1) * 1000)

    metrics = {"run_at": datetime.now().isoformat(timespec="seconds"), "config": cfg, "classes": classes,
               "n_items": {"train": int(m_tr.sum()), "train_padded": int(df.is_pad.sum()), "val": int(m_va.sum()),
                           "test": int(m_te.sum())},
               "C_tau_val_acc": tau_scores, "C_tau": best_tau, "results": res,
               "test_ensemble_confused_pairs": conf, "test_bootstrap": boot, "test_bootstrap_heavy": boot_heavy,
               "latency_ms_D_single_item": {"median": float(np.median(lat)), "p95": float(np.percentile(lat, 95))}}
    save_json(metrics, cc["metrics_path"])

    L = ["# Step 4 — Four-way comparison\n",
         f"_Generated {metrics['run_at']} by `scripts/run_comparison.py`, seeds {cc['seeds']} (mean ± sd over seeds). "
         f"Frozen embeddings: `{e['model_name']}`. Train {int(m_tr.sum())} rows "
         f"(incl. {int(df.is_pad.sum())} synthetic-padding copies; description dropped for ~{cc['drop_desc_frac']:.0%}), "
         f"val {int(m_va.sum())}, test {int(m_te.sum())}._\n",
         "Same MLP (2 hidden layers, early stopping on val loss), same rows and same seeds for every setup. D is trained on "
         "tagger-processed text (out-of-fold p(junk) for train rows), never on hand-cleaned text. Stuffing level "
         f"comes from the synthetic ground truth: clean = no junk, light = < {cc['heavy_min']:.0%} junk words, heavy = ≥ {cc['heavy_min']:.0%}.\n",
         f"C's title-similarity cutoff was chosen on val: **τ = {best_tau}** (val accuracy by τ: {tau_scores}).\n",
         "## Test (held out; scored once)\n", results_table(res, "test") + "\n",
         "Paired bootstrap on test (seed-ensemble predictions), accuracy difference D − X with 95% CI:\n"]
    for k_, v in boot.items():
        hv = boot_heavy[k_]
        L.append(f"- {k_.replace('_', ' ')}: all {v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]; "
                 f"heavy {hv['diff']:+.3f} [{hv['ci95'][0]:+.3f}, {hv['ci95'][1]:+.3f}]")
    L += ["\n## Val\n", results_table(res, "val") + "\n",
          "## Most-confused `product_cat` pairs on test (true → predicted, seed ensemble)\n"]
    for s in ("B", "C", "D"):
        L.append(f"**{SETUP_NAMES[s]}**\n")
        L.append("| true | predicted | count |\n|---|---|---|")
        L += [f"| {a} | {b} | {n} |" for a, b, n in conf[s]] or ["| – | – | 0 |"]
        L.append("")
    L.append(f"## Latency\nD end-to-end on {torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'} "
             f"(tagger + Qwen3 embeddings of title and chunks + MLP), one item at a time: median "
             f"{np.median(lat):.1f} ms, p95 {np.percentile(lat, 95):.1f} ms.\n")
    resolve(cc["report_path"]).write_text("\n".join(L), encoding="utf-8")
    print("bootstrap test D vs X:", {k_: round(v["diff"], 3) for k_, v in boot.items()},
          "heavy:", {k_: round(v["diff"], 3) for k_, v in boot_heavy.items()})
    print(f"latency D median {np.median(lat):.1f} ms p95 {np.percentile(lat, 95):.1f} ms")
    print(f"wrote {resolve(cc['report_path'])}")


if __name__ == "__main__":
    main()
