"""Unit tests for Step 1 text utilities and stuffing signals."""
import json

import numpy as np
import pandas as pd
import pytest

from features import (TAG_BLOCK_RE, fit_word_category, foreign_word_share, gt_junk_ratio, list_share,
                      repeated_ngram_share)
from text import content_words, html_word_spans, strip_html


def test_strip_html_keeps_block_boundaries_and_unescapes():
    assert strip_html("<p>Hi&amp;bye</p><p>next</p>") == "Hi&bye next"
    assert strip_html("a<br>b") == "a b"
    assert strip_html(None) == ""


def test_content_words_drops_stopwords_digits_and_single_chars():
    assert content_words("The 10 best USB-C hub for a laptop") == ["best", "usb-c", "hub", "laptop"]


def test_html_word_spans_offsets_point_into_raw_string():
    raw = '<b style="x">Tags:</b> dog bed'
    spans = html_word_spans(raw)
    assert [w for *_, w in spans] == ["tags", "dog", "bed"]
    assert all(raw[a:b].lower() == w for a, b, w in spans)
    assert "style" not in [w for *_, w in spans]  # attribute text is not a word


def test_list_share_detects_keyword_list_but_not_prose():
    stuffed = "Great pan. air fryer, knife set, yoga mat, dog toys, gel pens"
    prose = "This pan heats evenly and the handle stays cool while you cook dinner."
    assert list_share(stuffed) > 0.5
    assert list_share(prose) == 0.0
    assert list_share("") == 0.0


def test_list_share_ignores_long_comma_clauses():
    text = ("it heats very evenly across the whole surface, the handle stays cool to the touch, "
            "the coating is nonstick and safe, and it cleans up in seconds")
    assert list_share(text) == 0.0


def test_tag_block_regex():
    assert TAG_BLOCK_RE.search("Search Terms: a, b")
    assert TAG_BLOCK_RE.search("you may also like: x")
    assert not TAG_BLOCK_RE.search("tags are attached to the collar")


def test_repeated_ngram_share_ignores_title_only_repeats():
    ws = ["dog", "bed", "soft", "dog", "bed", "warm"]
    assert repeated_ngram_share(ws, 2) == pytest.approx(1 / 5)
    assert repeated_ngram_share(ws, 2, title_ws={"dog", "bed"}) == 0.0
    assert repeated_ngram_share(["x"], 2) == 0.0


def _toy_train() -> pd.DataFrame:
    return pd.DataFrame({
        "t": ["dog bed large", "dog harness", "dog toys", "usb hub", "usb cable", "usb charger", "large hub"],
        "y": ["Pet", "Pet", "Pet", "Elec", "Elec", "Elec", "Elec"],
    })


def test_fit_word_category_uses_min_count_and_normalised_entropy():
    cats, dist, ent = fit_word_category(_toy_train(), "t", "y", min_count=2)
    assert cats == ["Elec", "Pet"]
    assert set(dist) == {"dog", "usb", "large", "hub"}  # count >= 2 only
    assert dist["dog"][cats.index("Pet")] > 0.9
    assert ent["large"] > ent["dog"]  # 'large' is in both categories
    assert all(0 <= h <= 1 for h in ent.values())
    assert np.allclose([p.sum() for p in dist.values()], 1)


def test_foreign_word_share():
    cats, dist, _ = fit_word_category(_toy_train(), "t", "y", min_count=2)
    share, n_known = foreign_word_share(["dog", "dog", "usb", "unknown"], "Pet", cats, dist, 0.15, 0.6)
    assert n_known == 3 and share == pytest.approx(1 / 3)
    assert foreign_word_share(["unknown"], "Pet", cats, dist, 0.15, 0.6) == (0.0, 0)


def test_gt_junk_ratio_counts_only_requested_kinds():
    raw = "<p>soft bed</p> dog toys"
    a = raw.index("dog")
    spans = json.dumps([[a, len(raw), "injected"], [3, 7, "boilerplate"]])
    assert gt_junk_ratio(raw, spans) == pytest.approx(2 / 4)
    assert gt_junk_ratio(raw, spans, kinds=("boilerplate",)) == pytest.approx(1 / 4)
