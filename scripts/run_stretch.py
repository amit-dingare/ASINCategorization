"""Step 5 (stretch): (a) end-to-end cross-encoder vs setup D; (b) confidence-threshold routing to human review.

(a) DistilBERT sequence classifier on product_title [SEP] raw product_desc, trained on the same rows as D
    (padded copies + 20% dropped descriptions), 3 seeds, best epoch by VAL accuracy.
(b) For D (the production model, artifacts/classifier/D_mlp.pt) and the cross-encoder: coverage vs accuracy.
    The cutoff tau is chosen on VAL to reach routing.target_accuracy and then applied to TEST.
    tau is saved to artifacts/classifier/routing.json, which scripts/predict.py uses for needs_review.

Usage: python scripts/run_stretch.py [--config configs/default.yaml]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from classifier import load_classifier, predict_proba, train_mlp  # noqa: E402
from config import get_device, load_config, resolve, save_json, set_seed  # noqa: E402
from cross_encoder import CrossEncoderClassifier  # noqa: E402
from embed import Embedder  # noqa: E402
from evaluate import LEVELS, choose_tau, coverage_curve, paired_bootstrap, routed, summarize  # noqa: E402
from pipeline import embed_items, features, make_items  # noqa: E402
from tagger import BertTagger  # noqa: E402
from text import strip_html  # noqa: E402

BLUE, ORANGE, TEXT, TEXT2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"  # validated palette slots 1-2


def plot_curves(curves: dict[str, tuple], taus: dict[str, dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    for (name, (cov, acc)), color in zip(curves.items(), (BLUE, ORANGE)):
        r = taus[name]
        label = f"{name}: τ={r['tau']:.2f} → {r['coverage']:.1%} auto-classified at {r['accuracy_auto']:.1%} accuracy"
        ax.plot(cov * 100, acc * 100, color=color, lw=2, label=label)
        ax.plot(r["coverage"] * 100, r["accuracy_auto"] * 100, "o", ms=8, color=color, mec="white", mew=2, zorder=5)
    ax.set_xlabel("Coverage: share of items auto-classified (%)", color=TEXT2)
    ax.set_ylabel("Accuracy on auto-classified items (%)", color=TEXT2)
    ax.set_title("Test: coverage vs accuracy (items below τ go to human review)", color=TEXT, fontsize=11, loc="left")
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2)
    ax.set_xlim(80, 100.3)
    lo = min(acc[int(0.8 * len(acc)) - 1:].min() for _, acc in curves.values()) * 100
    ax.set_ylim(max(lo - 1, 80), 100.3)
    ax.legend(frameon=False, loc="lower left", labelcolor=TEXT, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    d, cc, e, ce, rt = cfg["data"], cfg["classifier"], cfg["embed"], cfg["cross_encoder"], cfg["routing"]
    device = get_device()
    T, D, Y = d["title_col"], d["desc_col"], d["label_col"]

    tagger = BertTagger.load(resolve(cfg["tagger"]["artifacts_dir"]) / "bert", cfg["tagger"]["bert"], device)
    df = make_items(cfg, tagger, ("train", "val", "test"))
    emb = Embedder(e["model_name"], e["batch_size"], e["max_seq_length"], resolve(e["cache_dir"]), device)
    E = embed_items(df, cfg, emb)
    del emb
    torch.cuda.empty_cache()
    classes = sorted(df[Y].unique())
    y = df[Y].map({c: i for i, c in enumerate(classes)}).to_numpy()
    m = {s: (df.split == s).to_numpy() for s in ("train", "val", "test")}
    lv = df["level"].to_numpy()
    has = df["has_desc"].to_numpy()

    # ---- D: 3 seeds (same recipe as run_comparison) + the production model for routing
    X = features("D", E, has)
    probs = {"D": {"val": [], "test": []}, "CE": {"val": [], "test": []}}
    res = {"D": {"val": [], "test": []}, "CE": {"val": [], "test": []}}
    for seed in cc["seeds"]:
        mdl, _ = train_mlp(X[m["train"]], y[m["train"]], X[m["val"]], y[m["val"]], len(classes), cc, seed, device)
        for s in ("val", "test"):
            p = predict_proba(mdl, X[m[s]], device)
            probs["D"][s].append(p)
            res["D"][s].append(summarize(y[m[s]], p.argmax(1), lv[m[s]]))
    prod, meta = load_classifier(resolve(cc["artifacts_dir"]) / "D_mlp.pt", device)
    assert meta["classes"] == classes
    prod_p = {s: predict_proba(prod, X[m[s]], device) for s in ("val", "test")}

    # ---- (a) cross-encoder on title [SEP] raw description (no tagger), same rows
    desc_txt = [strip_html(r) if h else "" for r, h in zip(df[D], has)]
    titles = df[T].tolist()
    sel = {s: np.where(m[s])[0] for s in m}
    pick = lambda xs, s: [xs[i] for i in sel[s]]  # noqa: E731
    ce_info = []
    t0 = time.time()
    for seed in ce["seeds"]:
        model = CrossEncoderClassifier(ce, len(classes), seed, device)
        info = model.fit(pick(titles, "train"), pick(desc_txt, "train"), y[m["train"]],
                         pick(titles, "val"), pick(desc_txt, "val"), y[m["val"]])
        ce_info.append({"seed": seed, **info})
        for s in ("val", "test"):
            p = model.predict_proba(pick(titles, s), pick(desc_txt, s))
            probs["CE"][s].append(p)
            res["CE"][s].append(summarize(y[m[s]], p.argmax(1), lv[m[s]]))
        if seed == ce["seeds"][0]:
            ce_first = model
        else:
            del model
        torch.cuda.empty_cache()
    ce_train_s = (time.time() - t0) / len(ce["seeds"])
    # cross-encoder latency, one item at a time
    lat = []
    for k, i in enumerate(sel["val"][:60]):
        t1 = time.perf_counter()
        ce_first.predict_proba([titles[i]], [desc_txt[i]])
        if device == "cuda":
            torch.cuda.synchronize()
        if k >= 10:
            lat.append((time.perf_counter() - t1) * 1000)

    yt = y[m["test"]]
    ens = {k: np.mean(probs[k]["test"], axis=0).argmax(1) for k in probs}
    boot = paired_bootstrap(ens["D"] == yt, ens["CE"] == yt, seed=cfg["seed"])
    hv = lv[m["test"]] == "heavy"
    boot_h = paired_bootstrap((ens["D"] == yt)[hv], (ens["CE"] == yt)[hv], seed=cfg["seed"])

    # ---- (b) routing: production D and the cross-encoder seed ensemble
    route_p = {"D (production model)": prod_p, "Cross-encoder (3-seed ensemble)":
               {s: np.mean(probs["CE"][s], axis=0) for s in ("val", "test")}}
    routing, curves = {}, {}
    for name, pp in route_p.items():
        cv, okv = pp["val"].max(1), pp["val"].argmax(1) == y[m["val"]]
        ct, okt = pp["test"].max(1), pp["test"].argmax(1) == yt
        tau = choose_tau(cv, okv, rt["target_accuracy"])
        _, cov, acc = coverage_curve(ct, okt)
        curves[name] = (cov, acc)
        at_cov = {}
        for c in (1.0, 0.95, 0.9, 0.85, 0.8):
            k = max(int(round(c * len(cov))) - 1, 0)
            at_cov[f"{c:.0%}"] = float(acc[k])
        routing[name] = {"val": routed(cv, okv, tau), "test": routed(ct, okt, tau), "test_acc_at_coverage": at_cov}
    rd = routing["D (production model)"]
    (resolve(cc["artifacts_dir"]) / "routing.json").write_text(json.dumps(
        {"tau": rd["val"]["tau"], "target_accuracy": rt["target_accuracy"], "chosen_on": "val",
         "val": rd["val"]}, indent=2))
    plot_curves(curves, {k: v["test"] for k, v in routing.items()}, resolve(rt["plot_path"]))
    np.savez(resolve(rt["metrics_path"]).with_suffix(".curves.npz"),
             **{f"{k.split()[0]}_{part}": arr for k, (cov, acc) in curves.items() for part, arr in (("coverage", cov), ("accuracy", acc))})

    metrics = {"run_at": datetime.now().isoformat(timespec="seconds"), "config": cfg, "results": res,
               "cross_encoder_training": ce_info, "test_bootstrap_D_minus_CE": boot,
               "test_bootstrap_D_minus_CE_heavy": boot_h, "routing": routing,
               "latency_ms_cross_encoder_single": {"median": float(np.median(lat)), "p95": float(np.percentile(lat, 95))},
               "cross_encoder_train_s_per_seed": round(ce_train_s, 1)}
    save_json(metrics, rt["metrics_path"])

    def row(name, rs):
        cols = ["accuracy", "macro_f1"] + [f"acc_{L}" for L in LEVELS]
        return "| " + " | ".join([name] + [f"{np.mean([r[c] for r in rs]):.3f} ± {np.std([r[c] for r in rs]):.3f}"
                                           for c in cols]) + " |"
    def head(split):
        n = res["D"][split][0]
        return "| model | accuracy | macro-F1 | " + " | ".join(f"acc {L} (n={n[f'n_{L}']})" for L in LEVELS) + " |"
    sep = "|" + "---|" * 6
    cmp = json.loads(resolve(cc["metrics_path"]).read_text()) if resolve(cc["metrics_path"]).exists() else None
    lat_d = cmp["latency_ms_D_single_item"]["median"] if cmp else float("nan")
    L = ["# Step 5 — Stretch: cross-encoder vs D, and confidence routing\n",
         f"_Generated {metrics['run_at']} by `scripts/run_stretch.py`, seeds {ce['seeds']}. Same training rows as Step 4 "
         "(padded copies, 20% of descriptions dropped). VAL picks the cross-encoder's best epoch and the routing cutoff; "
         "TEST is scored once._\n",
         "## (a) End-to-end cross-encoder vs D (test)\n",
         f"Cross-encoder: `{ce['model_name']}` fine-tuned on `product_title [SEP] product_desc` (raw text, no tagger), "
         f"max {ce['max_length']} tokens, {ce['epochs']} epochs.\n",
         head("test"), sep,
         row("D) junk tagger + Qwen3 embeddings + MLP", res["D"]["test"]),
         row("Cross-encoder (single model)", res["CE"]["test"]), "",
         f"D − cross-encoder (seed ensembles, paired bootstrap 95% CI): all {boot['diff']:+.3f} "
         f"[{boot['ci95'][0]:+.3f}, {boot['ci95'][1]:+.3f}]; heavy {boot_h['diff']:+.3f} "
         f"[{boot_h['ci95'][0]:+.3f}, {boot_h['ci95'][1]:+.3f}].\n",
         f"Latency one item at a time on GPU: cross-encoder median {np.median(lat):.1f} ms; D median {lat_d:.1f} ms "
         f"(tagger + embeddings + MLP, from Step 4). Cross-encoder training: {ce_train_s:.0f} s per seed.\n",
         "Val:\n", head("val"), sep, row("D", res["D"]["val"]), row("Cross-encoder", res["CE"]["val"]), "",
         "## (b) Confidence threshold routing (no LLM: low-confidence items go to human review)\n",
         f"τ is the lowest confidence cutoff whose auto-classified VAL items reach {rt['target_accuracy']:.0%} accuracy; "
         "the same τ is then applied to TEST. D's τ is saved to `artifacts/classifier/routing.json` and `predict.py` "
         "reports `needs_review = confidence < τ`.\n",
         "| model | τ (from val) | test coverage (auto) | test accuracy (auto) | test share to review | accuracy of the reviewed items |",
         "|---|---|---|---|---|---|"]
    for name, r in routing.items():
        t = r["test"]
        L.append(f"| {name} | {t['tau']:.3f} | {t['coverage']:.1%} | {t['accuracy_auto']:.1%} | {t['review_share']:.1%} | "
                 f"{t['accuracy_in_review']:.1%} |")
    L += ["", "Test accuracy when auto-classifying the most confident X% of items:\n",
          "| model | " + " | ".join(routing[next(iter(routing))]["test_acc_at_coverage"]) + " |",
          "|---|" + "---|" * 5]
    for name, r in routing.items():
        L.append(f"| {name} | " + " | ".join(f"{v:.1%}" for v in r["test_acc_at_coverage"].values()) + " |")
    L += ["", f"![coverage vs accuracy]({Path(rt['plot_path']).name})\n"]
    resolve(rt["report_path"]).write_text("\n".join(L), encoding="utf-8")

    for k in ("D", "CE"):
        print(f"{k:3s} test acc {np.mean([r['accuracy'] for r in res[k]['test']]):.3f} ± "
              f"{np.std([r['accuracy'] for r in res[k]['test']]):.3f}  heavy "
              f"{np.mean([r['acc_heavy'] for r in res[k]['test']]):.3f}")
    print(f"D - CE: {boot['diff']:+.3f} {boot['ci95']}  heavy {boot_h['diff']:+.3f} {boot_h['ci95']}")
    print(f"CE latency median {np.median(lat):.1f} ms")
    for name, r in routing.items():
        print(name, {k_: round(v, 3) for k_, v in r["test"].items()})
    print(f"wrote {resolve(rt['report_path'])}")


if __name__ == "__main__":
    main()
