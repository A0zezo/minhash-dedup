"""Near-duplicate detection with shingles, MinHash and banded LSH."""
from __future__ import annotations
import hashlib, re
from collections import defaultdict
import numpy as np

PRIME = (1 << 61) - 1


def shingles(text: str, k: int = 3) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _h(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big") % PRIME


class MinHasher:
    def __init__(self, num_perm: int = 128, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, PRIME, num_perm, dtype=np.uint64).astype(object)
        self.b = rng.integers(0, PRIME, num_perm, dtype=np.uint64).astype(object)
        self.num_perm = num_perm

    def signature(self, sh: set[str]) -> tuple[int, ...]:
        if not sh:
            return tuple([PRIME] * self.num_perm)
        hs = [_h(s) for s in sh]
        return tuple(min((int(a) * h + int(b)) % PRIME for h in hs) for a, b in zip(self.a, self.b))

    @staticmethod
    def estimate(s1, s2) -> float:
        return sum(x == y for x, y in zip(s1, s2)) / len(s1)


def find_duplicates(texts: list[str], threshold: float = 0.6, k: int = 3,
                    num_perm: int = 128, bands: int = 32) -> list[tuple[int, int, float]]:
    if num_perm % bands:
        raise ValueError("num_perm must be divisible by bands")
    rows = num_perm // bands
    mh = MinHasher(num_perm)
    shs = [shingles(t, k) for t in texts]
    sigs = [mh.signature(s) for s in shs]
    buckets: dict = defaultdict(list)
    for i, sig in enumerate(sigs):
        for b in range(bands):
            buckets[(b, sig[b * rows:(b + 1) * rows])].append(i)
    pairs = set()
    for members in buckets.values():
        for x in range(len(members)):
            for y in range(x + 1, len(members)):
                pairs.add((members[x], members[y]))
    out = []
    for i, j in sorted(pairs):
        est = MinHasher.estimate(sigs[i], sigs[j])
        if est >= threshold:
            out.append((i, j, round(jaccard(shs[i], shs[j]), 3)))
    return out
