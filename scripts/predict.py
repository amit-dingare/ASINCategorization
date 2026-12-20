"""Predict product_cat from product_title + product_desc with the trained setup-D pipeline.

Returns the predicted product_cat, its confidence, the cleaned description, the predicted junk ratio,
per-word p(junk), and needs_review (if a routing threshold was set by scripts/run_stretch.py).

Usage:
  python scripts/predict.py --title "..." --desc "<p>...</p>"          # one item, JSON to stdout
  python scripts/predict.py --input new.csv --output predictions.csv   # CSV with product_title, product_desc
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import load_config  # noqa: E402
from pipeline import Predictor  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--title")
    ap.add_argument("--desc", default="")
    ap.add_argument("--input", help="CSV with the configured title/desc columns")
    ap.add_argument("--output", help="where to write predictions (CSV); default: <input>_predictions.csv")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()
    cfg = load_config(args.config)
    T, D = cfg["data"]["title_col"], cfg["data"]["desc_col"]
    pred = Predictor(cfg)

    if args.input:
        df = pd.read_csv(args.input)
        df[T], df[D] = df[T].fillna("").astype(str), df[D].fillna("").astype(str)
        res = []
        for i in range(0, len(df), args.batch_size):
            part = df.iloc[i:i + args.batch_size]
            res += pred.predict_many(part[T].tolist(), part[D].tolist())
        out = pd.DataFrame(res)
        out["word_p_junk"] = out["word_p_junk"].map(json.dumps)
        out = pd.concat([df.reset_index(drop=True), out.rename(columns={"product_cat": f"pred_{cfg['data']['label_col']}"})], axis=1)
        path = args.output or str(Path(args.input).with_name(Path(args.input).stem + "_predictions.csv"))
        out.to_csv(path, index=False)
        print(f"wrote {len(out)} predictions -> {path}")
    elif args.title is not None:
        print(json.dumps(pred.predict(args.title, args.desc), indent=2))
    else:
        ap.error("give --title/--desc or --input")


if __name__ == "__main__":
    main()
