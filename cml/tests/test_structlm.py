import torch

import structlm


def test_pack_encode_decode_roundtrip() -> None:
    units = (b"def ", b"return ", b"self", b"\n")
    data = b"def f(self):\n    return self\n"
    ids = structlm.encode(data, units)
    assert structlm.decode(ids, units) == data


def test_span_token_expands_to_bytes() -> None:
    units = (b"abc",)
    ids = structlm.encode(b"abcx", units)
    assert ids[0].item() == 0
    assert structlm.decode(ids, units) == b"abcx"


def test_text_split_holds_out_tail() -> None:
    raw = bytes(range(100))
    train, test = structlm.split_text(raw, 10)
    assert train == raw[:90]
    assert test == raw[90:]


def test_nested_rows_remap_the_eval_pack() -> None:
    logits = torch.arange(8.0).reshape(1, 8)
    rows, targets = structlm.nested(logits, torch.tensor([0, 2, 1, 3]), 4, 2, n_bytes=4)
    assert rows.tolist() == [[0.0, 1.0, 4.0, 5.0, 6.0, 7.0]]
    assert targets.tolist() == [0, 4, 1, 5]


def test_freeze_trunk_leaves_only_the_embedding_writable() -> None:
    model = torch.nn.Module()
    model.tok = torch.nn.Embedding(4, 2)
    model.trunk = torch.nn.Linear(2, 2)
    structlm.freeze_trunk(model)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == {"tok.weight"}


def test_pack_embedding_seeds_span_rows_from_bytes() -> None:
    weight = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    units = (b"\x00\x01", b"\x02\x03")
    packed = structlm.pack_embedding(weight, units)
    assert packed.shape == (6, 3)
    assert torch.equal(packed[2:], weight)
    assert torch.equal(packed[0], (weight[0] + weight[1]) / 2)
    assert torch.equal(packed[1], (weight[2] + weight[3]) / 2)
