# Parity fixture

`reference.json` is generated from the original Python implementation and is
committed so the Nim test suite does not need Python, NumPy or SciPy.

It contains, for the deterministic 128×128 blob image:

| Key | Contents |
|-----|----------|
| `image` | a few raw pixel samples |
| `stats` | mean, population std, min, max after preprocessing |
| `pyramid` | octave/scale counts, every level's shape, sigma schedule, samples from levels 0 and 3 of octave 0 |
| `dog` | DoG level samples and per-level sums of octave 0 |
| `keypoints` | candidate count, final count, and every field (`x`, `y`, `octave`, `scale`, `orientation`, `response`) |
| `descriptors` | shape, norms, sums, and all values of the first three descriptors |
| `matches` | match count and the first ten `(queryIdx, trainIdx, distance)` triples against a deterministically perturbed copy |

`tests/test_parity.nim` compares these to ~1e-7 relative error.

## Regenerating

```sh
python3 -m venv .venv
.venv/bin/pip install -r tools/requirements.txt
git clone https://github.com/DataEdd/SIFT upstream   # if not present
.venv/bin/python tools/reference.py
```

`tools/reference.py` inserts `upstream/` on `sys.path` and imports the original
`sift` package, so the checkout must sit next to this repository's root.
