# Step 5 — Stretch: cross-encoder vs D, and confidence routing

_Generated 2026-12-19T16:02:02 by `scripts/run_stretch.py`, seeds [42, 43, 44]. Same training rows as Step 4 (padded copies, 20% of descriptions dropped). VAL picks the cross-encoder's best epoch and the routing cutoff; TEST is scored once._

## (a) End-to-end cross-encoder vs D (test)

Cross-encoder: `distilbert/distilbert-base-uncased` fine-tuned on `product_title [SEP] product_desc` (raw text, no tagger), max 384 tokens, 4 epochs.

| model | accuracy | macro-F1 | acc clean (n=161) | acc light (n=104) | acc heavy (n=335) |
|---|---|---|---|---|---|
| D) junk tagger + Qwen3 embeddings + MLP | 0.968 ± 0.004 | 0.970 ± 0.003 | 0.977 ± 0.003 | 0.949 ± 0.005 | 0.970 ± 0.005 |
| Cross-encoder (single model) | 0.928 ± 0.017 | 0.930 ± 0.015 | 0.921 ± 0.015 | 0.907 ± 0.020 | 0.937 ± 0.017 |

D − cross-encoder (seed ensembles, paired bootstrap 95% CI): all +0.042 [+0.025, +0.060]; heavy +0.036 [+0.015, +0.060].

Latency one item at a time on GPU: cross-encoder median 21.3 ms; D median 57.5 ms (tagger + embeddings + MLP, from Step 4). Cross-encoder training: 141 s per seed.

Val:

| model | accuracy | macro-F1 | acc clean (n=201) | acc light (n=111) | acc heavy (n=288) |
|---|---|---|---|---|---|
| D | 0.989 ± 0.001 | 0.990 ± 0.001 | 0.987 ± 0.002 | 1.000 ± 0.000 | 0.987 ± 0.002 |
| Cross-encoder | 0.972 ± 0.010 | 0.973 ± 0.010 | 0.978 ± 0.017 | 0.979 ± 0.011 | 0.965 ± 0.006 |

## (b) Confidence threshold routing (no LLM: low-confidence items go to human review)

τ is the lowest confidence cutoff whose auto-classified VAL items reach 99% accuracy; the same τ is then applied to TEST. D's τ is saved to `artifacts/classifier/routing.json` and `predict.py` reports `needs_review = confidence < τ`.

| model | τ (from val) | test coverage (auto) | test accuracy (auto) | test share to review | accuracy of the reviewed items |
|---|---|---|---|---|---|
| D (production model) | 0.334 | 98.3% | 98.5% | 1.7% | 30.0% |
| Cross-encoder (3-seed ensemble) | 0.407 | 96.3% | 96.0% | 3.7% | 13.6% |

Test accuracy when auto-classifying the most confident X% of items:

| model | 100% | 95% | 90% | 85% | 80% |
|---|---|---|---|---|---|
| D (production model) | 97.3% | 99.3% | 100.0% | 100.0% | 100.0% |
| Cross-encoder (3-seed ensemble) | 93.0% | 96.8% | 99.6% | 100.0% | 100.0% |

![coverage vs accuracy](coverage_accuracy.png)
