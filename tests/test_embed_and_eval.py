"""Tests for Step 4 chunking, junk weighting, pooling and evaluation helpers."""
import numpy as np
import pytest

from embed import chunk_texts, chunk_weights, title_filter_weights, weighted_pool, word_chunks
from evaluate import confused_pairs, paired_bootstrap, stuffing_level, summarize


def test_word_chunks_cover_all_words_without_overlap():
    ch = word_chunks(35, 16)
    assert ch == [(0, 16), (16, 32), (32, 35)]
    assert word_chunks(0, 16) == []


def test_chunk_texts_drop_masked_words_and_keep_chunk_count():
    raw = "<p>soft dog bed</p> usb hub"
    assert chunk_texts(raw, 2) == ["soft dog", "bed usb", "hub"]
    keep = np.array([True, True, True, False, False])
    assert chunk_texts(raw, 2, keep) == ["soft dog", "bed", ""]


def test_chunk_weights_are_mean_of_one_minus_p():
    w = chunk_weights(np.array([0.0, 1.0, 0.5, 0.5, 1.0]), 2)
    assert np.allclose(w, [0.5, 0.5, 0.0])


def test_weighted_pool_ignores_zero_weight_chunks_and_normalises():
    e = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert np.allclose(weighted_pool(e, np.array([1.0, 0.0])), [1.0, 0.0])
    v = weighted_pool(e, np.array([1.0, 1.0]))
    assert np.isclose(np.linalg.norm(v), 1) and np.allclose(v, [2 ** -0.5, 2 ** -0.5])
    assert np.allclose(weighted_pool(e, np.zeros(2)), 0)


def test_junk_weighting_moves_pooled_vector_toward_product_chunks():
    product, junk = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    e = np.stack([product, junk, junk, junk])
    unweighted = weighted_pool(e, np.ones(4))
    weighted = weighted_pool(e, chunk_weights(np.array([0.0, 1.0, 1.0, 1.0]), 1))
    assert weighted @ product > unweighted @ product


def test_title_filter_weights():
    e = np.array([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]])
    assert title_filter_weights(e, np.array([1.0, 0.0]), 0.5).tolist() == [1.0, 1.0, 0.0]


@pytest.mark.parametrize("r,lv", [(0.0, "clean"), (0.1, "light"), (0.25, "heavy"), (0.6, "heavy")])
def test_stuffing_level(r, lv):
    assert stuffing_level(r, 0.25) == lv


def test_summarize_and_confusion_and_bootstrap():
    y = np.array(["a", "a", "b", "b"])
    p = np.array(["a", "b", "b", "b"])
    s = summarize(y, p, np.array(["clean", "heavy", "heavy", "light"]))
    assert s["accuracy"] == 0.75 and s["acc_heavy"] == 0.5 and s["n_clean"] == 1
    assert confused_pairs(y, p) == [("a", "b", 1)]
    b = paired_bootstrap(np.array([1, 1, 1, 0.0]), np.array([1, 0, 1, 0.0]), n=200)
    assert b["diff"] == 0.25 and b["ci95"][0] <= 0.25 <= b["ci95"][1]


def test_eval_without_ground_truth_levels():
    # real data: every row's stuffing level is "unknown", so the heavy slice is empty
    y = np.array(["a", "b", "a"])
    s = summarize(y, y, np.array(["unknown"] * 3))
    assert s["accuracy"] == 1.0 and s["n_heavy"] == 0 and np.isnan(s["acc_heavy"])
    b = paired_bootstrap(np.array([]), np.array([]))
    assert np.isnan(b["diff"]) and all(np.isnan(b["ci95"]))


def test_coverage_curve_and_tau_selection():
    from evaluate import choose_tau, coverage_curve, routed
    conf = np.array([0.99, 0.95, 0.9, 0.6, 0.5])
    ok = np.array([1, 1, 1, 0, 1])
    thr, cov, acc = coverage_curve(conf, ok)
    assert cov.tolist() == [0.2, 0.4, 0.6, 0.8, 1.0] and acc[2] == 1.0 and np.isclose(acc[3], 0.75)
    tau = choose_tau(conf, ok, target=1.0)
    assert tau == 0.9
    r = routed(conf, ok, tau)
    assert r["coverage"] == 0.6 and r["accuracy_auto"] == 1.0 and r["review_share"] == 0.4
