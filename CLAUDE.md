# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A product-category (`product_cat`) classifier that holds up against keyword stuffing in `product_desc`.
It runs in two stages. A word-level **junk tagger** (DistilBERT; a LightGBM baseline exists too) gives
each description word a p(junk). An **MLP** then classifies from frozen Qwen3 embeddings of the title
plus a junk-weighted description (called "setup D"). The data is synthetic (`scripts/generate_synthetic.py`).

## Environment and commands

This is a `uv` project with CUDA 12.8 PyTorch and Python 3.11. The venv sits outside OneDrive so the ~5 GB
of packages are not synced. Set this before running any `uv` command (PowerShell):

```powershell
$env:UV_PROJECT_ENVIRONMENT = "$HOME\.venvs\asincat"
$env:HF_HUB_DISABLE_IMPLICIT_TOKEN = "1"   # the saved HF token is expired; the models are public
uv sync
```

- All tests: `uv run python -m pytest` (43 tests, ~5 s). They load no models and need no GPU.
- One test: `uv run python -m pytest tests/test_features.py::test_list_share_detects_keyword_list_but_not_prose`
- Lint: `uv run pyflakes src scripts tests` (pyflakes is in the dev group).
- Pipeline, in order: `generate_synthetic.py` → `eda.py` → `train_tagger.py` → `run_comparison.py` →
  `train_classifier.py` → `run_stretch.py`. Run each as `uv run python scripts/<name>`. Every script takes `--config`.
  Later steps read earlier outputs: `data/splits.csv`, `data/products_cleaned.csv` (out-of-fold p(junk)) and
  `artifacts/tagger/bert/`. So if you re-run `train_tagger.py`, re-run everything after it too.
  `run_stretch.py` writes the `routing.json` that `predict.py` reads.
- Inference: `uv run python scripts/predict.py --title "..." --desc "<p>...</p>"` or `--input x.csv --output y.csv`.

## Architecture notes

- **One config** (`configs/default.yaml`) drives everything. Column names come from `cfg["data"]`, so
  never hard-code `product_title` and the like in `src/`. Paths are relative to the project root; use `config.resolve()`.
- **Imports**: `src/` is not a package. Scripts do `sys.path.insert(0, src)` and import modules flat
  (`from tagger import ...`). `tests/conftest.py` adds both `src/` and `scripts/` to the path, so tests
  can import `generate_synthetic` directly.
- **Word units**: `text.html_word_spans(raw)` sets the word list everywhere. It returns words of the raw
  HTML outside tags, with char offsets. Tagger outputs, weak labels, the `word_p_junk` arrays and the
  ground-truth spans all line up on it, and `pipeline.load_p_junk` asserts the lengths match.
- **Leakage rules** that the pipeline is built around:
  - `gt_junk_spans` / `gt_stuff_types` are synthetic ground truth. They are used only for scoring, never as model inputs.
  - Vocabularies, competing categories and the injection phrases are learnt from TRAIN titles only (`weak_labels.build_vocab`).
  - Splits are time-based on `listing_date` (spam drifts over time). Relistings (same description) are
    grouped so they never cross splits. The saved assignment is in `data/splits.csv`.
  - TRAIN rows get **out-of-fold** p(junk) from `train_tagger.py`, which writes them to `data/products_cleaned.csv`.
    The classifier trains on text the tagger has processed, never on hand-cleaned text.
  - VAL is for early stopping and choosing thresholds (C's τ, the routing τ). TEST is scored once.
- **Labels without hand labelling** (`weak_labels.py`): synthetic injection into the cleanest train
  descriptions, plus labelling functions combined by a label model. LLM labelling is turned off by project
  decision, and `weak_labels.llm.enabled` must stay `false`.
- **Setups A–D** (`pipeline.features`) share one MLP, one set of seeds and one set of rows. The
  production path is setup D: `pipeline.d_vector` and `pipeline.Predictor` (tagger → chunks of `chunk_words`
  that keep words with p<threshold → embeddings → MLP). If you change the D feature layout, change both
  training (`features("D")`) and `Predictor` together.
- **Embedding cache**: `Embedder` caches embeddings by text SHA-1 in `artifacts/emb_cache/`. Changing
  the embedding model needs a fresh cache directory.
- **Device: GPU first, CPU fallback.** Always get the device from `config.get_device()`, never pick it
  inline. Library functions take `device=None` and resolve it through `get_device()`. Guard CUDA-only calls
  (`torch.cuda.synchronize()`, autocast) with `device == "cuda"`. `LgbmTagger` tries `device_type="gpu"`
  and then CPU, and the PyPI wheel always ends up on CPU.
- `tagger.py` / `cross_encoder.py` set `DISABLE_KERNEL_MAPPING=1` so that transformers keeps training offline and deterministic.
- Each script writes a markdown report plus a metrics JSON to `reports/`. Artifacts go to
  `artifacts/tagger/{lgbm.txt,bert/}`, `artifacts/classifier/D_mlp.pt` and `routing.json` (the review cutoff that `predict.py` uses for `needs_review`).
- **`artifacts/` is git-ignored.** The BERT weights are 265 MB, over GitHub's 100 MB limit. A fresh clone
  has no models, so run the pipeline from `train_tagger.py` onward before `predict.py` works.
  `data/` and `reports/` are committed.
- **The README walkthrough is tied to these trained models.** It traces listings `SYN01352` (train) and
  `SYN02621` / `SYN03169` (test), and its per-step outputs and numbers come from the current runs.
  If you retrain or change the pipeline, those figures go stale.
