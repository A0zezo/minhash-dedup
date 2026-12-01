# minhash-dedup

Near-duplicate document detection with word shingles, MinHash signatures, and banded LSH. Exact Jaccard is computed for flagged pairs, so reported similarities are exact, not estimates.

## Pipeline

1. k-word shingles (default k=3) per document.
2. MinHash signature (universal hashing mod 2^61-1, seeded).
3. Banding: signatures split into bands; documents sharing any band bucket become candidate pairs.
4. Candidates above the MinHash-estimated threshold get their exact Jaccard reported.

## Real output (python demo.py, 300 random docs + 40 planted near-duplicates with 6 word edits each)

```
340 docs, 40 planted near-duplicate pairs
found 40 pairs: true positives 40, false positives 0, missed 0
banded MinHash: 1.38s
exact all-pairs Jaccard: 0.50s, 40 pairs >= 0.5
one pair: true Jaccard 0.696, MinHash estimate 0.727
```

## Honest limits

- All 40 planted pairs found with no false positives on this run, at threshold 0.5. Different seeds edit different words, so recall can vary run to run.
- At 340 documents exact all-pairs is faster than building signatures. MinHash+banding wins when n is large: signature cost is O(n), candidate generation avoids the O(n^2) pair loop.
- Documents are synthetic random words, not natural text; real text has skewed shingle distributions.

## Run

```
pip install -r requirements.txt
python demo.py
python -m pytest -q   # 6 tests
```
