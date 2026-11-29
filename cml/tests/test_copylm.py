import numpy as np
import pytest
import torch

import cml
import copylm


def test_match_labels_point_to_exact_spans() -> None:
    data = b"q\nabcXYZabcXYZ\n"
    src, ln = copylm.match_labels(data, 64, 6, 8, 4)
    i = 8
    assert src[i] == 2
    assert data[src[i] : src[i] + ln[i]] == data[i : i + ln[i]]
    for t in range(len(data)):
        if src[t] >= 1:
            assert data[src[t] : src[t] + ln[t]] == data[t : t + ln[t]]


def test_buckets() -> None:
    assert copylm._bucket(8) == 0
    assert copylm._bucket(15) == 0
    assert copylm._bucket(16) == 1
    assert copylm._bucket(64) == 3


def test_match_len_and_exact_copies() -> None:
    w = b"zabcdefghabcdefgh"
    assert copylm._match_len(w, 1, 9, 8) == 8
    assert copylm._match_len(w, 9, 1, 8) == 0
    idx = np.array([8])
    pred = np.array([0])  # key 0 means source byte 1
    run = np.array([0])  # bucket 0 means length 8
    assert copylm._exact_copies(w, idx, pred, run, np.array([True]))[0]
    assert not copylm._exact_copies(w, idx, pred, run, np.array([False]))[0]


def test_valid_sources_accept_every_exact_match() -> None:
    w = b"abcXYZabcQQQabc"
    idx = np.array([len(w) - 4])
    mask = copylm._valid_sources(w, idx, 3, 32)
    at = int(idx[0]) + 1
    slots = np.nonzero(mask[0])[0]
    assert slots.tolist() == [5]
    for j in slots:
        assert w[j + 1 : j + 1 + 3] == w[at : at + 3]


def test_best_verified_rejects_near_miss() -> None:
    w = b"zabcdefghabcdefgh"
    src, length = copylm._best_verified(w, [1, 3], 9, 8, 8)
    assert src == 1 and length == 8
    assert copylm._best_verified(w, [2], 9, 8, 8) == (-1, 0)


def test_cross_match_reads_a_prior_pack() -> None:
    pack = b"abcdefgh"
    w = b"zzabcdefgh"
    assert copylm._cross_match(pack, 0, w, 2, 8) == 8
    assert copylm._cross_match(pack, 0, w, 3, 8) == 0
    assert copylm._cross_match(pack, 6, w, 8, 8) == 2


def test_pack_oracle_copies_a_fixed_pack() -> None:
    cfg = copylm.CopyConfig(window=16, min_len=4, cap=8)
    pack = b"abcdefgh" * 4
    data = b"zz" + b"abcdefgh" * 4
    m = copylm._pack_oracle(data, pack, cfg)
    assert m["coverage"] > 0.5
    assert m["speedup"] > 1.0


def test_pack_index_finds_verified_sources() -> None:
    pack = b"zzzzabcdefgh" * 30
    idx = copylm.PackIndex(pack, 8, 4)
    w = b"qqabcdefgh"
    wh = idx.window_hashes(w)
    assert idx.best(w, 2, wh, 8) == 8
    miss = b"qqZZZZZZZZ"
    assert idx.best(miss, 2, idx.window_hashes(miss), 8) == 0
    near = b"qqabcdefgx"
    assert idx.best(near, 2, idx.window_hashes(near), 8) < 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="copy accuracy uses cuda")
def test_copy_or_generate_accuracy_is_exact() -> None:
    model = cml.Trunk(256, 16, 1, 4, 32).cuda()
    cfg = copylm.CopyConfig(window=32, min_len=4, cap=8, depth=4)
    data = b"abcdefgh" * 8
    m = copylm.generate_accuracy(model, data, cfg, pack=b"abcdefgh" * 4)
    assert m["coverage"] > 0
    assert m["precision"] == 1.0
    assert m["combined_exact"] >= m["trunk_exact"]
    assert m["benefit"] >= 0
