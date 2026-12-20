"""Tests for Step 2 (injection, labelling functions, label model) and Step 3 (features, cleaning)."""
import random

import numpy as np
import pandas as pd
import pytest

from tagger import FEATURES, clean_description, title_category, word_features, word_metrics
from text import html_word_spans
from weak_labels import (ABSTAIN, JUNK, KEEP, LabelModel, build_vocab, inject, labelling_functions,
                         spans_to_word_labels)


@pytest.fixture(scope="module")
def vocab():
    titles = (["dog bed large orthopedic", "dog harness reflective", "cat litter clumping", "dog toys chew"] * 3
              + ["usb hub aluminum", "usb cable braided", "wireless earbuds bluetooth", "usb charger fast"] * 3
              + ["kitchen knife set", "frying pan nonstick", "coffee maker drip", "kitchen storage containers"] * 3)
    labels = ["Pet"] * 12 + ["Elec"] * 12 + ["Home"] * 12
    return build_vocab(pd.DataFrame({"t": titles, "y": labels}), "t", "y", min_count=2)


RAW = "<p>Soft orthopedic dog bed for large dogs.</p> <p>Machine washable cover.</p>"


def test_vocab_learns_phrases_and_competing(vocab):
    assert "dog" in " ".join(vocab.phrases["Pet"])
    assert set(vocab.competing["Pet"]) == {"Elec", "Home"}


@pytest.mark.parametrize("style", ["end_list", "tags", "inline", "mixed"])
def test_inject_spans_are_exact_and_original_survives(vocab, style):
    new, spans, _ = inject(RAW, "Pet", vocab, random.Random(0), style=style)
    assert spans
    removed = new
    for a, b, k in sorted(spans, reverse=True):
        assert k == "injected" and new[a:b].strip() == new[a:b]
        removed = removed[:a] + removed[b:]
    assert [w for *_, w in html_word_spans(removed)] == [w for *_, w in html_word_spans(RAW)]
    y = spans_to_word_labels(new, spans)
    assert y.sum() > 0 and len(y) == len(html_word_spans(new))


def test_injected_phrases_come_from_other_categories(vocab):
    new, spans, _ = inject(RAW, "Pet", vocab, random.Random(1), style="end_list", heavy=False)
    junk = " ".join(new[a:b] for a, b, _ in spans).lower()
    assert "dog" not in junk and "cat" not in junk


def test_labelling_functions(vocab):
    raw = RAW + " <p><b>Tags:</b> usb hub, wireless earbuds, frying pan, coffee maker, usb cable</p>"
    out = labelling_functions(raw, "Orthopedic Dog Bed", "Pet", vocab)
    words = [w for *_, w in html_word_spans(raw)]
    i_usb, i_dog = words.index("usb"), words.index("dog")
    assert out["tag_block"][i_usb] == JUNK and out["tag_block"][i_dog] == ABSTAIN
    assert out["foreign"][i_usb] == JUNK
    assert out["in_title"][i_dog] == KEEP and out["own_category"][i_dog] == KEEP
    assert out["list_run"][i_usb] == JUNK


def test_label_model_weights_follow_accuracy():
    good = {"a": np.array([JUNK, KEEP, JUNK, KEEP]), "b": np.array([JUNK, JUNK, KEEP, KEEP])}
    gold = np.array([1, 0, 1, 0])
    lm = LabelModel().fit([good], [gold])
    assert lm.weights["a"] > lm.weights["b"]
    p = lm.predict_proba(good)
    assert p[0] > 0.5 and p[1] < 0.5


def test_word_features_shape_and_title_signal(vocab):
    f = word_features(RAW + " usb hub", "Orthopedic Dog Bed", vocab)
    assert list(f.columns) == FEATURES and len(f) == len(html_word_spans(RAW + " usb hub"))
    words = [w for *_, w in html_word_spans(RAW + " usb hub")]
    assert f.loc[words.index("dog"), "agree"] > f.loc[words.index("usb"), "agree"]
    assert np.isclose(title_category("Dog Bed", vocab).sum(), 1)


def test_clean_description_removes_junk_and_tidies_separators():
    raw = "<p>Soft dog bed.</p> <p><b>Tags:</b> usb hub, earbuds, pan</p>"
    ws = html_word_spans(raw)
    p = np.array([1.0 if w in {"tags", "usb", "hub", "earbuds", "pan"} else 0.0 for *_, w in ws])
    assert clean_description(raw, p) == "Soft dog bed."
    assert clean_description(raw, np.zeros(len(ws))).startswith("Soft dog bed. Tags: usb hub")
    spec = "<p><strong>Dimensions</strong>: 1.5 inches</p>"
    assert clean_description(spec, np.zeros(len(html_word_spans(spec)))) == "Dimensions: 1.5 inches"


def test_word_metrics():
    m = word_metrics(np.array([1, 1, 0, 0]), np.array([0.9, 0.2, 0.1, 0.8]))
    assert m["junk_precision"] == 0.5 and m["junk_recall"] == 0.5 and m["real_word_recall"] == 0.5


def test_clean_description_vocab_vetoes_generic_title_words():
    titles = (["smart plug works with alexa"] * 4 + ["dog bed large"] * 4 + ["dog harness"] * 4)
    labels = ["Tools"] * 4 + ["Pet"] * 8
    descs = ["<p>This plug works with any outlet.</p>"] * 4 + ["<p>The bed works with crates.</p>"] * 8
    df = pd.DataFrame({"t": titles, "y": labels, "d": descs})
    plain = build_vocab(df, "t", "y", min_count=2)
    vetoed = build_vocab(df, "t", "y", min_count=2, desc_col="d", clean_frac=1.0)
    raw = "<p>The bed works with crates.</p>"
    i = [w for *_, w in html_word_spans(raw)].index("works")
    assert labelling_functions(raw, "Dog Bed", "Pet", plain)["foreign"][i] == JUNK
    assert labelling_functions(raw, "Dog Bed", "Pet", vetoed)["foreign"][i] != JUNK


def test_list_rule_skips_spec_lists(vocab):
    spec = "Capacity: 10000mAh; Output: 22.5W; Weight: 8.1 oz; Ports: 2; Color: black"
    junk = "air fryer, yoga mat, gel pens, dog toys, usb hub"
    assert all(v == ABSTAIN for v in labelling_functions(spec, "Power Bank", "Elec", vocab)["list_run"])
    assert all(v == JUNK for v in labelling_functions(junk, "Power Bank", "Elec", vocab)["list_run"])
