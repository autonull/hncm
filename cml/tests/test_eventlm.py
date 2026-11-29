import torch

import eventlm

DATA = b"def a(x):\n    return x+1\ndef b(y):\n    return y+2\n" * 3


def test_library_events_and_alignment() -> None:
    lib = eventlm.build_library(DATA, min_count=1, max_n=8)
    stream = eventlm.events(DATA, lib, max_n=8)
    assert lib.keys and lib.fills and stream
    ids, kinds, lens, slots, fids, tids = eventlm.flatten(stream, lib)
    assert ids.shape == kinds.shape == lens.shape == slots.shape == fids.shape
    assert ids.shape == tids.shape
    limit = len(lib.keys)
    for token, kind in zip(ids.tolist(), kinds.tolist()):
        assert (kind == 0 and token < limit) or (
            kind != 0 and limit <= token < limit + len(lib.fills)
        )


def test_masked_ce_runs_on_cpu() -> None:
    lib = eventlm.build_library(DATA, min_count=1, max_n=8)
    stream = eventlm.events(DATA, lib, max_n=8)
    ids, kinds, _, _, _, _ = eventlm.flatten(stream, lib)
    logits = torch.randn(1, len(ids) - 1, lib.vocab)
    total, count = eventlm.masked_ce_sum(
        logits, ids[1:].unsqueeze(0), kinds[1:].unsqueeze(0), lib
    )
    assert count == len(ids) - 1


def test_dpo_reject_and_loss_run_on_cpu() -> None:
    lib = eventlm.build_library(DATA, min_count=1, max_n=8)
    stream = eventlm.events(DATA, lib, max_n=8)
    ids, kinds, _, _, _, _ = eventlm.flatten(stream, lib)
    reject = eventlm.dpo_reject(stream, lib, {})
    assert reject.shape == ids.shape
    logits = torch.randn(1, len(ids) - 1, lib.vocab)
    ref = torch.randn(1, len(ids) - 1, lib.vocab)
    loss = eventlm.dpo_loss(
        logits,
        ref,
        ids[1:].unsqueeze(0),
        kinds[1:].unsqueeze(0),
        reject[1:].unsqueeze(0),
        lib,
        0.1,
    )
    assert loss.ndim == 0 and torch.isfinite(loss)


def test_copy_probe_is_bounded() -> None:
    lib = eventlm.build_library(DATA, min_count=1, max_n=8)
    stream = eventlm.events(DATA, lib, max_n=8)
    probe = eventlm.copy_probe(stream, lib)
    assert probe["fills"] > 0
    assert 0.0 <= probe["context"] <= 1.0
    assert 0.0 <= probe["recent"] <= 1.0


def test_pointer_targets_are_causal_and_exact() -> None:
    lib = eventlm.build_library(DATA, min_count=1, max_n=8)
    stream = eventlm.events(DATA, lib, max_n=8)
    ids, kinds, _, _, _, _ = eventlm.flatten(stream, lib)
    seq = len(ids) - 1
    wins = ids.unfold(0, seq + 1, seq).contiguous()
    kwins = kinds.unfold(0, seq + 1, seq).contiguous()
    pos, mask = eventlm.pointer_targets(wins, kwins, lib)
    assert pos.shape == (1, seq)
    assert mask.shape == (1, seq, seq)
    n = len(lib.keys)
    for t in range(seq):
        assert not bool(mask[0, t, t + 1 :].any())
        j = int(pos[0, t])
        if j < 0:
            continue
        target = lib.fills[int(wins[0, t + 1]) - n][1]
        target_kind, _ = lib.fills[int(wins[0, t + 1]) - n]
        assert lib.fills[int(wins[0, j]) - n][0] == target_kind
        assert lib.fills[int(wins[0, j]) - n][1] == target
        assert bool(mask[0, t, j])


def test_fill_pointer_scores_are_causal_shaped() -> None:
    ptr = eventlm.FillPointer(8)
    hidden = torch.randn(2, 4, 8)
    emb = torch.randn(2, 4, 8)
    assert ptr(hidden, emb).shape == (2, 4, 4)


def test_fill_predictions_respect_kind_groups() -> None:
    lib = eventlm.build_library(DATA, min_count=1, max_n=8)
    kinds = torch.zeros(1, 3, dtype=torch.long)
    kinds[0, 1] = eventlm.KIND[lib.fills[0][0]]
    logits = torch.full((1, 3, lib.vocab), -100.0)
    logits[0, 1, len(lib.keys)] = 100.0
    pred = eventlm.fill_predictions(logits, kinds, lib)
    assert pred[0, 0].item() == -1
    assert pred[0, 1].item() == len(lib.keys)


def test_split_keeps_every_event() -> None:
    lib = eventlm.build_library(DATA, min_count=1, max_n=8)
    stream = eventlm.events(DATA, lib, max_n=8)
    keep, held, seen = eventlm.split(stream, stream)
    assert keep == stream
    assert not held
    assert seen
