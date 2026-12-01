import pytest
from dedup import MinHasher, find_duplicates, jaccard, shingles


def test_shingles():
    assert shingles("a b c d", 3) == {"a b c", "b c d"}
    assert shingles("Hello, World", 3) == {"hello world"}
    assert shingles("", 3) == set()


def test_jaccard():
    assert jaccard({1, 2}, {2, 3}) == pytest.approx(1 / 3)
    assert jaccard(set(), set()) == 1.0


def test_identical_signatures():
    mh = MinHasher(64)
    s = shingles("the quick brown fox jumps over the lazy dog")
    assert MinHasher.estimate(mh.signature(s), mh.signature(s)) == 1.0


def test_estimate_close_to_jaccard():
    mh = MinHasher(256)
    a = set(f"s{i}" for i in range(100)); b = set(f"s{i}" for i in range(50, 150))
    est = MinHasher.estimate(mh.signature(a), mh.signature(b))
    assert abs(est - jaccard(a, b)) < 0.1


def test_find_duplicates_flags_near_copy_only():
    base = " ".join(f"word{i}" for i in range(60))
    near = base.replace("word10", "other")
    far = " ".join(f"zzz{i}" for i in range(60))
    pairs = find_duplicates([base, near, far], threshold=0.5)
    assert [(i, j) for i, j, _ in pairs] == [(0, 1)]


def test_bad_band_config():
    with pytest.raises(ValueError):
        find_duplicates(["a b c"], num_perm=100, bands=32)
