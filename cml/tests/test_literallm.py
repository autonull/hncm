import literallm

DATA = b"def foo(self, x):\n    return self.value + x\n" * 4
TEST = b"# one-off comment\n" + DATA


def test_stream_byte_mask_and_ablation() -> None:
    vocab, lib = literallm.build_vocab(
        DATA, min_fill=4, min_count=1, max_n=8, max_holes=4, min_fixed=6
    )
    ids, mask = literallm.stream(TEST, vocab, lib, False, min_fill=4, max_n=8)
    ab_ids, ab_mask = literallm.stream(TEST, vocab, lib, True, min_fill=4, max_n=8)
    assert bool(mask.any())
    assert bool(ab_mask.any())
    assert int(ab_mask.sum()) >= int(mask.sum())
    assert ids.shape != ab_ids.shape or ids.tolist() != ab_ids.tolist()


def test_ablation_has_no_identity_ids() -> None:
    vocab, lib = literallm.build_vocab(
        DATA, min_fill=4, min_count=1, max_n=8, max_holes=4, min_fixed=6
    )
    ids, mask = literallm.stream(TEST, vocab, lib, False, min_fill=4, max_n=8)
    ab_ids, ab_mask = literallm.stream(TEST, vocab, lib, True, min_fill=4, max_n=8)
    allowed = {literallm.EVENT, literallm.LIT}
    assert set(ab_ids[~ab_mask].tolist()) <= allowed
    assert set(ids[~mask].tolist()) & set(vocab.tids.values())


def test_unseen_fill_falls_back_to_bytes() -> None:
    vocab, lib = literallm.build_vocab(
        DATA, min_fill=4, min_count=1, max_n=8, max_holes=4, min_fixed=6
    )
    name = b"unseen_identifier_xyz"
    ids, mask = literallm.stream(
        name + b"\n" + DATA, vocab, lib, False, min_fill=4, max_n=8
    )
    byte_ids = set(ids[mask].tolist())
    assert all(vocab.byte_offset + byte in byte_ids for byte in name)
