import templates


def test_tokenize_marks_syntax_and_holes() -> None:
    ts = templates.tokenize(b"def f(x):\n")
    assert (b"F", b"def") in ts
    assert (b"I", b"f") in ts
    assert (b"I", b"x") in ts


def test_induce_and_roundtrip() -> None:
    data = b"def a(x):\n    return x+1\ndef b(y):\n    return y+2\n"
    lines = data.splitlines(keepends=True)
    found, fills = templates.induce(lines, min_count=1, max_n=8)
    assert found
    assert fills
    events = templates.parse(data, found, max_n=8)
    assert any(isinstance(event, templates.Hit) for event in events)
    assert templates.render(events) == data


def test_probe_reports_categories() -> None:
    train = b"def a(x):\n    return x\ndef b(y):\n    return y\n" * 2
    test = b"def c(z):\n    return z\n"
    m = templates.probe(train, test, min_count=1, max_n=8)
    assert m["roundtrip"]
    assert 0.0 < m["fixed"] < 1.0
    assert m["decisions"] > 0.0
    assert m["bytes_per_decision"] > 1.0


def test_union_is_exact_and_complementary() -> None:
    train = b"def a(x):\n    return x+1\n" * 50
    test = b"def b(y):\n    return y+2\n" * 5
    m = templates.union(train, test, min_count=1, max_n=8, window=64)
    assert m["roundtrip"]
    assert 0.0 <= m["template_only"] <= 1.0
    assert m["union"] >= m["template"]
    assert m["union"] >= m["flat"]


def test_policy_prices_the_complete_channel() -> None:
    train = b"def f(long_name):\n    return long_name+1\n" * 50
    memory = train + b"x = another_name\n" * 20
    test = b"def f(another_name):\n    return another_name+1\n" * 5
    m = templates.policy(train, test, memory, min_count=1, max_n=8, min_len=4)
    assert m["roundtrip"]
    assert m["mem_fill"] > 0.0
    assert m["exact"] > 0.0
    assert m["decisions_per_byte"] > 0.0
