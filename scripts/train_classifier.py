"""Train the production category classifier (setup D) on TRAIN, early-stopped on VAL. TEST is not loaded.

Same recipe as setup D in run_comparison.py: padded TRAIN copies, description dropped for a share of rows,
out-of-fold p(junk) for TRAIN rows. Saves artifacts/classifier/D_mlp.pt for scripts/predict.py.

Usage: python scripts/train_classifier.py [--config configs/default.yaml]
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from classifier import predict_proba, save_classifier, train_mlp  # noqa: E402
from config import get_device, load_config, resolve, save_json, set_seed  # noqa: E402
from embed import Embedder  # noqa: E402
from evaluate import summarize  # noqa: E402
from pipeline import embed_items, features, make_items  # noqa: E402
from tagger import BertTagger  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    d, cc, e = cfg["data"], cfg["classifier"], cfg["embed"]
    device = get_device()
    t0 = time.time()
    tagger = BertTagger.load(resolve(cfg["tagger"]["artifacts_dir"]) / "bert", cfg["tagger"]["bert"], device)
    df = make_items(cfg, tagger, ("train", "val"))
    emb = Embedder(e["model_name"], e["batch_size"], e["max_seq_length"], resolve(e["cache_dir"]), device)
    E = embed_items(df, cfg, emb)
    classes = sorted(df[d["label_col"]].unique())
    y = df[d["label_col"]].map({c: i for i, c in enumerate(classes)}).to_numpy()
    X = features("D", E, df["has_desc"].to_numpy())
    tr, va = (df.split == "train").to_numpy(), (df.split == "val").to_numpy()
    model, info = train_mlp(X[tr], y[tr], X[va], y[va], len(classes), cc, cfg["seed"], device)
    p = predict_proba(model, X[va], device)
    val = summarize(y[va], p.argmax(1), df["level"].to_numpy()[va])
    meta = {"classes": classes, "d_in": int(X.shape[1]), "hidden": cc["hidden"], "dropout": cc["dropout"],
            "embed_model": e["model_name"], "chunk_words": e["chunk_words"], "threshold": cfg["tagger"]["threshold"],
            "seed": cfg["seed"], "trained_at": datetime.now().isoformat(timespec="seconds"), "val": val,
            "best_epoch": info["best_epoch"]}
    save_classifier(resolve(cc["artifacts_dir"]) / "D_mlp.pt", model, meta)
    save_json({**meta, "config": cfg, "history": info["history"]}, "reports/classifier_metrics.json")
    print(f"trained D on {int(tr.sum())} rows in {time.time() - t0:.0f}s; best epoch {info['best_epoch']}; "
          f"val acc {val['accuracy']:.3f} macro-F1 {val['macro_f1']:.3f} heavy {val['acc_heavy']:.3f}")
    print(f"saved {resolve(cc['artifacts_dir']) / 'D_mlp.pt'}")


if __name__ == "__main__":
    main()
