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
