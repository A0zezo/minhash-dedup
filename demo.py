import random, time
from dedup import MinHasher, find_duplicates, jaccard, shingles

rng = random.Random(5)
vocab = [f"w{i}" for i in range(3000)]
docs = [" ".join(rng.choices(vocab, k=80)) for _ in range(300)]
truth = set()
for n in range(40):  # near-duplicates: 6 random word edits
    src = rng.randrange(300)
    w = docs[src].split()
    for _ in range(6):
        w[rng.randrange(len(w))] = rng.choice(vocab)
    docs.append(" ".join(w)); truth.add((src, len(docs) - 1))

t0 = time.perf_counter()
found = find_duplicates(docs, threshold=0.5)
t_lsh = time.perf_counter() - t0
got = {(i, j) for i, j, _ in found}
print(f"{len(docs)} docs, {len(truth)} planted near-duplicate pairs")
print(f"found {len(got)} pairs: true positives {len(got & truth)}, false positives {len(got - truth)}, missed {len(truth - got)}")
print(f"banded MinHash: {t_lsh:.2f}s")
t0 = time.perf_counter()
sh = [shingles(d) for d in docs]
exact = {(i, j) for i in range(len(docs)) for j in range(i + 1, len(docs)) if jaccard(sh[i], sh[j]) >= 0.5}
print(f"exact all-pairs Jaccard: {time.perf_counter()-t0:.2f}s, {len(exact)} pairs >= 0.5")
mh = MinHasher(128)
a, b = sh[truth.copy().pop()[0]], sh[truth.copy().pop()[1]]
print(f"one pair: true Jaccard {jaccard(a, b):.3f}, MinHash estimate {MinHasher.estimate(mh.signature(a), mh.signature(b)):.3f}")
