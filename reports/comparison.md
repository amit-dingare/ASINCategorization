# Step 4 — Four-way comparison

_Generated 2026-12-19T15:31:49 by `scripts/run_comparison.py`, seeds [42, 43, 44] (mean ± sd over seeds). Frozen embeddings: `Qwen/Qwen3-Embedding-0.6B`. Train 3640 rows (incl. 840 synthetic-padding copies; description dropped for ~20%), val 600, test 600._

Same MLP (2 hidden layers, early stopping on val loss), same rows and same seeds for every setup. D is trained on tagger-processed text (out-of-fold p(junk) for train rows), never on hand-cleaned text. Stuffing level comes from the synthetic ground truth: clean = no junk, light = < 25% junk words, heavy = ≥ 25%.

C's title-similarity cutoff was chosen on val: **τ = 0.3** (val accuracy by τ: {0.3: 0.9216666666666666, 0.4: 0.92, 0.5: 0.9166666666666666, 0.6: 0.8816666666666667}).

## Test (held out; scored once)

| setup | accuracy | macro-F1 | acc clean (n=161) | acc light (n=104) | acc heavy (n=335) |
|---|---|---|---|---|---|
| A) title only | 0.799 ± 0.004 | 0.800 ± 0.003 | 0.785 ± 0.003 | 0.760 ± 0.008 | 0.818 ± 0.011 |
| B) title + raw desc | 0.925 ± 0.012 | 0.926 ± 0.013 | 0.928 ± 0.021 | 0.923 ± 0.008 | 0.924 ± 0.011 |
| C) title + desc filtered by title sim | 0.924 ± 0.003 | 0.924 ± 0.003 | 0.942 ± 0.003 | 0.926 ± 0.012 | 0.915 ± 0.003 |
| D) title + junk-weighted desc + junk_ratio + sim | 0.968 ± 0.004 | 0.970 ± 0.003 | 0.977 ± 0.003 | 0.949 ± 0.005 | 0.970 ± 0.005 |

Paired bootstrap on test (seed-ensemble predictions), accuracy difference D − X with 95% CI:

- D vs A: all +0.163 [+0.132, +0.195]; heavy +0.149 [+0.110, +0.188]
- D vs B: all +0.043 [+0.028, +0.060]; heavy +0.045 [+0.024, +0.069]
- D vs C: all +0.047 [+0.032, +0.063]; heavy +0.054 [+0.030, +0.081]

## Val

| setup | accuracy | macro-F1 | acc clean (n=201) | acc light (n=111) | acc heavy (n=288) |
|---|---|---|---|---|---|
| A) title only | 0.757 ± 0.002 | 0.766 ± 0.004 | 0.798 ± 0.002 | 0.712 ± 0.007 | 0.745 ± 0.004 |
| B) title + raw desc | 0.943 ± 0.004 | 0.943 ± 0.004 | 0.950 ± 0.008 | 0.955 ± 0.013 | 0.934 ± 0.003 |
| C) title + desc filtered by title sim | 0.922 ± 0.003 | 0.921 ± 0.004 | 0.965 ± 0.007 | 0.940 ± 0.004 | 0.885 ± 0.006 |
| D) title + junk-weighted desc + junk_ratio + sim | 0.989 ± 0.001 | 0.990 ± 0.001 | 0.987 ± 0.002 | 1.000 ± 0.000 | 0.987 ± 0.002 |

## Most-confused `product_cat` pairs on test (true → predicted, seed ensemble)

**B) title + raw desc**

| true | predicted | count |
|---|---|---|
| Electronics | Health & Household | 11 |
| Home & Kitchen | Sports & Outdoors | 5 |
| Sports & Outdoors | Toys & Games | 5 |
| Beauty & Personal Care | Health & Household | 5 |
| Automotive | Tools & Home Improvement | 4 |
| Tools & Home Improvement | Automotive | 4 |
| Health & Household | Home & Kitchen | 2 |
| Health & Household | Beauty & Personal Care | 1 |

**C) title + desc filtered by title sim**

| true | predicted | count |
|---|---|---|
| Electronics | Health & Household | 7 |
| Home & Kitchen | Sports & Outdoors | 4 |
| Sports & Outdoors | Toys & Games | 4 |
| Tools & Home Improvement | Automotive | 4 |
| Automotive | Tools & Home Improvement | 3 |
| Health & Household | Home & Kitchen | 2 |
| Electronics | Office Products | 2 |
| Sports & Outdoors | Clothing, Shoes & Jewelry | 2 |

**D) title + junk-weighted desc + junk_ratio + sim**

| true | predicted | count |
|---|---|---|
| Electronics | Health & Household | 7 |
| Home & Kitchen | Sports & Outdoors | 5 |
| Electronics | Clothing, Shoes & Jewelry | 1 |
| Health & Household | Office Products | 1 |
| Beauty & Personal Care | Health & Household | 1 |
| Tools & Home Improvement | Electronics | 1 |
| Tools & Home Improvement | Automotive | 1 |

## Latency
D end-to-end on NVIDIA RTX 4000 Ada Generation Laptop GPU (tagger + Qwen3 embeddings of title and chunks + MLP), one item at a time: median 57.5 ms, p95 70.6 ms.
