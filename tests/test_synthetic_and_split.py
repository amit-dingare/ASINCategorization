"""Tests for the synthetic generator's injection/span bookkeeping and the data split."""
import random

import numpy as np
import pandas as pd

import generate_synthetic as gs
from data import make_splits


def test_doc_spans_cover_exactly_the_labelled_text():
    doc = gs.Doc()
    doc.add("<p>")
    doc.add("  dog toys ", "injected")
    doc.add("</p>")
    (a, b, kind), = doc.spans
    assert doc.text[a:b] == "dog toys" and kind == "injected"


def test_inline_injection_keeps_original_words_in_order():
    random.seed(0)
    doc = gs.Doc()
    sentence = "Memory foam relieves pressure on joints."
    doc.sentence_with_inline(sentence, ["yoga mat", "gel pens"])
    junk = [doc.text[a:b] for a, b, _ in doc.spans]
    assert sorted(junk) == ["gel pens", "yoga mat"]
    rest = doc.text
    for j in junk:
        rest = rest.replace(j, "", 1)
    assert rest.split() == sentence.split()


def test_build_desc_spans_match_and_clean_desc_has_none():
    random.seed(1)
    np.random.seed(1)
    cat = "Pet Supplies"
    prod = gs.CATS[cat]["products"][0]
    desc, spans = gs.build_desc(cat, prod, "PawHaven", ["end_list", "inline", "tags"], quarter=4)
    assert spans and all(desc[a:b].strip() == desc[a:b] for a, b, _ in spans)
    assert {k for *_, k in spans} == {"injected"}
    clean, clean_spans = gs.build_desc(cat, prod, "PawHaven", [], quarter=4)
    assert clean_spans == []


def test_foreign_keywords_never_come_from_own_category():
    np.random.seed(2)
    random.seed(2)
    own = {k.lower() for k in gs.CATS["Electronics"]["keywords"]} | {
        p["noun"].lower() for p in gs.CATS["Electronics"]["products"]}
    for q in (1, 2, 3, 4):
        assert not set(gs.foreign_keywords("Electronics", q, 30)) & own


def _cfg(tmp_path, ts):
    return {"seed": 0,
            "data": {"id_col": "id", "label_col": "y", "timestamp_col": ts},
            "split": {"val_frac": 0.2, "test_frac": 0.2, "splits_path": str(tmp_path / "splits.csv")}}


def test_time_split_puts_latest_rows_in_test(tmp_path):
    df = pd.DataFrame({"id": range(10), "y": list("ab") * 5,
                       "ts": pd.date_range("2024-01-01", periods=10)[::-1]})
    split = make_splits(df, _cfg(tmp_path, "ts"))
    assert split.value_counts().to_dict() == {"train": 6, "val": 2, "test": 2}
    assert df.loc[split == "test", "ts"].min() > df.loc[split == "val", "ts"].max()
    assert df.loc[split == "val", "ts"].min() > df.loc[split == "train", "ts"].max()


def test_random_split_is_stratified_without_timestamp(tmp_path):
    df = pd.DataFrame({"id": range(100), "y": ["a"] * 50 + ["b"] * 50})
    split = make_splits(df, _cfg(tmp_path, None))
    assert pd.crosstab(df.y, split).loc[:, "test"].tolist() == [10, 10]


def test_relistings_never_cross_splits(tmp_path):
    df = pd.DataFrame({"id": range(20), "y": list("ab") * 10, "d": [f"desc{i // 2}" for i in range(20)],
                       "ts": pd.date_range("2024-01-01", periods=20)})
    cfg = _cfg(tmp_path, "ts")
    cfg["data"]["desc_col"] = "d"
    split = make_splits(df, cfg)
    assert (split.groupby(df.d).nunique() == 1).all()
    cfg["data"]["timestamp_col"] = None
    split = make_splits(df, cfg)
    assert (split.groupby(df.d).nunique() == 1).all()


def test_late_launch_products_exist_and_vague_titles_hide_the_noun():
    assert sum("launch" in p for ps in gs.CATS.values() for p in ps["products"]) == 12
    random.seed(3)
    prod = gs.CATS["Pet Supplies"]["products"][0]
    for _ in range(50):
        assert prod["noun"].lower() not in gs.make_vague_title(prod, "Ozzo").lower()
