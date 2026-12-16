# SIFT — Scale-Invariant Feature Transform in Nim

A from-scratch port of [DataEdd/SIFT](https://github.com/DataEdd/SIFT) to idiomatic
Nim. The whole package has **no external dependencies** — no graphics library,
no OpenCV, no Arraymancer, just the standard library. The full pipeline is
implemented: Gaussian scale space, Difference of Gaussians, sub-pixel keypoint
localization, orientation assignment, 128-D descriptors and descriptor matching
with Lowe's ratio test.

The numerical pipeline works on `GrayImage` (a flat `seq[float64]` in `[0, 1]`)
or on raw pixel buffers (`openArray[uint8]` / `openArray[float64]` with
height, width and channels). The package performs no image decoding or file
I/O at all — callers pass a `GrayImage` or raw pixel buffers produced by their
own decoder.

```nim
import sift

let detector = initSIFT()
let (keypoints, descriptors) = detector.detectAndCompute(grayImage)

echo keypoints.len, " keypoints, ", descriptors.len, " descriptors"
```

## Installation

Nim 2.0 or newer. No external packages are required.

```sh
nimble install            # or add this directory to your path
```

Import the umbrella module `sift`, or a specific stage module
(`sift/gaussian`, `sift/descriptors`, ...).

## No graphics-library dependency

Nothing in `sift` imports a graphics or image-decoding library. All modules —
`sift/sift`, `sift/core`, `sift/config`, `preprocessing`, `gaussian`, `dog`,
`keypoints`, `orientation`, `descriptors`, `matching` and `template_library` — are pure Nim + stdlib and
build with `--noNimblePath`. There is no image-file or rendering code in the
package at all.

Two ways to feed image samples in:

```nim
# 1. A GrayImage (float64, values normally in [0, 1])
let (kps, desc) = initSIFT().detectAndCompute(grayImage)

# 2. An interleaved pixel buffer from any decoder (uint8 or float64, 1/3/4 channels)
let (kps, desc) = initSIFT().detectAndCompute(rgbSamples, height, width, channels = 3)
```

A consumer that wants JPEG/PNG/PGM decoding and visualization supplies its own
decoder and converts to `GrayImage` (or a raw sample buffer) — for example FrameSeek
does this in its own `imageio.nim` (pixie + a small netpbm decoder).

## Quick start

```nim
import std/options
import sift

# `scene` is a GrayImage (float64, values in [0, 1]) from your own decoder.
let detector = initSIFT()
let (keypoints, descriptors) = detector.detectAndCompute(scene)
for kp in keypoints:
  echo kp.x, " ", kp.y, " scale=", kp.scale, " angle=", kp.orientation

# Match two images (GrayImage or raw pixel buffers)
let (kps1, kps2, matches) = detector.matchImages(scene, template)
let (points1, points2) = detector.getMatchedPoints(kps1, kps2, matches)
```

`GrayImage` is a flat `seq[float64]` with `h`/`w` and `image[y, x]` indexing,
in `[0, 1]` unless `normalizeInput = false`.

## Pipeline

| Stage | Module | Description |
|-------|--------|-------------|
| Preprocessing | `sift/preprocessing` | Grayscale conversion, normalization, optional denoise, up/downscaling |
| Gaussian pyramid | `sift/gaussian` | Incremental Gaussian blur across octaves (`S+3` levels per octave) |
| DoG pyramid | `sift/dog` | Adjacent Gaussian differences |
| Keypoint detection | `sift/keypoints` | 26-neighbour extrema, Taylor refinement, contrast and edge rejection |
| Orientation | `sift/orientation` | Gradient histograms, peak interpolation, dominant orientations |
| Descriptors | `sift/descriptors` | 4×4×8 = 128-D histograms, trilinear interpolation, L2 normalization |
| Matching | `sift/matching` | L2 distance matrix, k-NN, ratio test, cross-check |

Each stage can be used on its own. For example, to inspect the scale space:

```nim
import sift

let (pyramid, sigmas) = buildGaussianPyramid(grayImage, newSIFTConfig())
let dog = buildDogPyramid(pyramid)

echo "octaves: ", pyramid.len, ", scales: ", pyramid[0].len
for sigma in sigmas[0]:
  echo "sigma = ", sigma
```

## Configuration

All parameters are exposed in `SIFTConfig`. Build one with `newSIFTConfig`;
values are validated immediately (invalid combinations raise `ValueError`).

```nim
let config = newSIFTConfig(
  sigmaInitial      = 1.6,          # base blur (Lowe: 1.6)
  scalesPerOctave   = 3,            # S samples per octave
  contrastThreshold = 0.03,         # minimum |D(x)| after refinement
  edgeThreshold     = 10.0,         # max principal-curvature ratio
  maxKeypoints      = some(500),    # keep only the strongest N
  adaptiveContrast  = false,        # scale threshold by image contrast
  descriptorWindowSize = 16,        # sampled patch size
  descriptorNumBins    = 8,         # orientation bins per cell
  descriptorGridSize   = 4,         # 4x4 cells -> 4*4*8 = 128
  descriptorClipThreshold = 0.2,    # normalization clip
  orientationBins   = 36,           # 10 degree bins
  orientationPeakRatio = 0.8,       # secondary orientation threshold
  normalizeInput    = true,         # map pixels to [0, 1]
  denoiseSigma      = none(float64),# optional pre-blur
  upscaleFirstOctave = true,        # doubles the image before the pyramid
  numOctaves        = none(int),    # none -> derived from image size
)

let detector = initSIFT(config)
```

Presets mirror the reference library:

```nim
initSIFT(forRealtime())      # fast: 2 scales/octave, max 500 keypoints
initSIFT(forSmallObjects())  # 5 scales/octave, upscaled first octave
initSIFT(forNoisyImages())   # adaptive threshold + denoising
initSIFT(forHighPrecision()) # 4 scales/octave, stricter edge rejection
```

`detector.withConfig(other)` returns a new detector without touching the
original.

## Template library

`TemplateLibrary` stores descriptors for several template images and searches a
query image against all of them, sorted by confidence. It works on `GrayImage`
(or raw pixel buffers); no image files are needed.

```nim
import sift

let library = initTemplateLibrary()
discard library.addTemplate(templateA, "logo_a")
discard library.addTemplate(templateB, "logo_b")

let best = library.findBestMatch(queryImage, minMatches = 1)
if best.isSome:
  echo "found: ", best.get.templateName

library.save("templates.nimsift")
let restored = fromFile("templates.nimsift")
```

Persistence uses a small self-describing binary format (the Python version
pickles, which is not portable).

## Image input

- `GrayImage`: `h, w: int`, `data: seq[float64]` row-major, values in `[0, 1]`
  after preprocessing. `initGrayImage(height, width)` and
  `initGrayImage(data, height, width)` help build one.
- Raw sample buffers: `detectAndCompute(samples, height, width, channels)` and
  `detect(...)` accept `openArray[uint8]` or `openArray[float64]` with 1, 3 or
  4 interleaved channels. The whole pipeline runs in float64 so the scale space
  and DoG responses keep enough precision for sub-pixel localization.

Why float64 internally: an 8-bit grayscale buffer has a quantization step of
1/255 ≈ 0.0039, while DoG responses are typically 0.01–0.04. Quantizing the
pyramid to 8 bits leaves only a handful of levels for the DoG, breaking extrema
comparisons and Taylor sub-pixel refinement. The caller's bitmap can stay 8-bit
(or anything else) at the boundary.

## Performance

The pipeline is about six times faster than a direct transliteration of the
Python code while keeping the same numeric results (the parity suite still
agrees to ~1e-7). The gains come from precomputed gradients, fewer allocations
in the keypoint, orientation and descriptor stages, and auto-vectorised
Gaussian blur passes.

`detectAndCompute` can also spread the work over all cores:

```nim
let (keypoints, descriptors) =
  initSIFT().detectAndCompute(grayImage, threaded = true)
```

Threading parallelises the blur passes, gradient computation and octave
keypoint detection (GCD on Apple platforms, worker threads elsewhere). Build
with `--threads:on` (the default with the ORC memory manager in Nim 2.x); the
output is identical to the single-threaded run.

## Testing

Unit tests plus a numerical parity suite:

```sh
nimble test
```

`tests/test_parity.nim` compares the Nim port against
`tests/data/reference.json`, generated from the original NumPy/SciPy code by
`tools/reference.py`. It checks pyramid shapes, sigmas, pixel samples, DoG
values, every keypoint field, descriptor norms and values, and the match list
to ~1e-7 relative error. The fixture is committed, so running the tests only
needs Nim.

To regenerate it (Python is required only for this step):

```sh
python3 -m venv .venv
.venv/bin/pip install -r tools/requirements.txt
git clone https://github.com/DataEdd/SIFT upstream
.venv/bin/python tools/reference.py
```

## Example

```sh
nimble example     # builds a synthetic image and prints detection statistics
```

## Notes on fidelity

The port reproduces the reference implementation's numeric behaviour, including
its quirks:

- SciPy-compatible `gaussian_filter` (truncate 4.0, `reflect` boundary) and
  `ndimage.zoom` order-1 (corner-aligned coordinates).
- NumPy's round-half-to-even, first-minimum `argmin`, population standard
  deviation and `[0, 2π)` angle wrapping.
- Descriptor sampling uses the unrotated integer sample position for pixel
  lookup while cells are assigned in rotated coordinates.
- `maxKeypoints` caps detected candidates; orientation assignment may still
  produce multiple keypoints per position (as upstream).

## Project layout

```
src/sift.nim               umbrella module
src/sift/core.nim          GrayImage type and small numeric helpers
src/sift/config.nim        SIFTConfig, Keypoint, Match, presets
src/sift/filtering.nim     SciPy-compatible Gaussian filtering
src/sift/preprocessing.nim grayscale, normalization, denoise, scaling
src/sift/gaussian.nim      sigma schedules and Gaussian pyramid
src/sift/dog.nim           DoG pyramid and neighbourhood access
src/sift/keypoints.nim     extrema, localization, filtering
src/sift/orientation.nim   gradient histograms and orientation assignment
src/sift/descriptors.nim   128-D descriptors
src/sift/matching.nim      distances, k-NN, ratio test, cross-check
src/sift/sift.nim          high-level SIFT object
src/sift/template_library.nim multi-template database
examples/basic_detection.nim
tests/                     unit tests and parity fixtures
tools/reference.py         regenerates the parity fixture
.github/workflows/ci.yml   Nim test matrix
```

## License

MIT. See [LICENSE](LICENSE): the original Python implementation is copyright
Aditya Joshi, the Nim port is copyright its contributors.

The upstream Python checkout (`upstream/`) and the Python virtual environment
(`tools/reference.py` uses them to regenerate the parity fixture) are
deliberately not committed.
