# SIFT — Scale-Invariant Feature Transform in Nim

A from-scratch port of [DataEdd/SIFT](https://github.com/DataEdd/SIFT) to idiomatic
Nim. The numerical pipeline is dependency-free — no OpenCV, no Arraymancer, no
numeric packages, just the standard library. Image decoding, encoding and
keypoint rendering are delegated to [pixie](https://github.com/treeform/pixie),
a pure-Nim 2D graphics library. The full pipeline is implemented: Gaussian
scale space, Difference of Gaussians, sub-pixel keypoint localization,
orientation assignment, 128-D descriptors and descriptor matching with Lowe's
ratio test.

```nim
import sift

let image = loadImage("photo.png")
let detector = initSIFT()
let (keypoints, descriptors) = detector.detectAndCompute(image)

echo keypoints.len, " keypoints, ", descriptors.len, " descriptors"
```

## Installation

Nim 2.0 or newer. Image I/O needs [pixie](https://github.com/treeform/pixie);
`nimble` installs it (and its pure-Nim dependencies) automatically.

```sh
nimble install            # or add this directory to your path
```

Import the umbrella module `sift`, or a specific stage module
(`sift/gaussian`, `sift/descriptors`, ...).

## Quick start

```nim
import sift

# 1. Load an image (PNG/JPEG/BMP/GIF/QOI/PNM) as normalized grayscale
let image = loadImage("scene.png")

# 2. Detect and describe
let detector = initSIFT()
let (keypoints, descriptors) = detector.detectAndCompute(image)

for kp in keypoints:
  echo kp.x, " ", kp.y, " scale=", kp.scale, " angle=", kp.orientation

# 3. Match two images
let (kps1, kps2, matches) = detector.matchImages(image, loadImage("template.png"))
let (points1, points2) = detector.getMatchedPoints(kps1, kps2, matches)
```

`loadImage` returns pixie's `Image` (8-bit RGBA, indexed `image[x, y]`), so a
bitmap can go straight into other pixie code. The numerical pipeline works on
`GrayImage`, a flat `seq[float64]` with `h`/`w` and `image[y, x]` indexing, in
`[0, 1]` unless `normalizeInput = false`; `toGrayImage` and `toPixie` convert
between the two. Raw pixel buffers are accepted directly, so a decoder is not
needed when the pixels come from a game engine, a camera SDK or a GUI toolkit:

```nim
# Interleaved RGB, RGBA, grayscale — float64 or uint8
let (keypoints, descriptors) =
  detector.detectAndCompute(rgbPixels, height, width, channels = 3)
```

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
| I/O | `sift/io`, `sift/pnm` | pixie-backed decoding/encoding, netpbm codec, keypoint rendering |

Each stage can be used on its own. For example, to inspect the scale space:

```nim
import sift

let image = toGrayImage(loadImage("scene.pgm"))
let (pyramid, sigmas) = buildGaussianPyramid(image, newSIFTConfig())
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
query image against all of them, sorted by confidence.

```nim
import sift

let library = initTemplateLibrary()
discard library.addTemplate(loadImage("logo_a.png"), "logo_a")
discard library.addTemplate(loadImage("logo_b.png"), "logo_b")

if library.findBestMatch(loadImage("frame.png")).isSome:
  echo "found: ", library.findBestMatch(loadImage("frame.png")).get.templateName

library.save("templates.nimsift")
let restored = fromFile("templates.nimsift")
```

Persistence uses a small self-describing binary format (the Python version
pickles, which is not portable). `addTemplatesFromFolder` accepts the image
formats listed below, optionally recursive.

## Image I/O

`sift/io` returns and accepts pixie's `Image` directly:

- `loadImage(path)` — PNG, JPEG, BMP, GIF, QOI, SVG and netpbm. The format is
  sniffed from the content, not the extension. PPM keeps its color (decoded by
  pixie); PGM `P2`/`P5` (including 16-bit) goes through the built-in codec and
  comes back as a grayscale bitmap.
- `decodeImageBytes(data)` — the same, from memory (no temporary file).
- `saveImage(image, path)` — picks the encoder from the extension: `.png`,
  `.bmp`, `.qoi`, `.ppm` through pixie; `.pgm`/`.pnm` through the built-in
  writer. pixie can decode but not encode JPEG/GIF, so those extensions raise
  `IOError`. Works for both pixie bitmaps and `GrayImage`.
- `toGrayImage(bitmap)` / `toPixie(grayImage)` — bridge to the numeric
  `GrayImage` used by the pipeline. `toGrayImage` uses the Rec. 709 weights and
  ignores alpha, matching Pillow's `convert("L")`.
- `drawKeypoints(image, keypoints)` and `saveKeypointsImage(image, keypoints,
  path)` — circles plus orientation ticks; accepts either type.

`sift/pnm` is the dependency-free netpbm codec: `parsePnm` / `loadPnm` return a
`GrayImage` (exact 16-bit values), `savePgm` writes `P5`. Grayscale pipelines
therefore work without pixie's decoders, and PGM input never loses precision
on the way in.

Why two types: pixie's bitmap is 8-bit premultiplied RGBA. Storing the scale
space or DoG responses in it would quantize them to ~20 levels and destroy
sub-pixel localization; the pyramid stays in `float64`.

## Testing

192 unit tests plus a numerical parity suite:

```sh
nimble test
```

`tests/test_parity.nim` compares the Nim port against
`tests/data/reference.json`, generated from the original NumPy/SciPy code by
`tools/reference.py`. It checks pyramid shapes, sigmas, pixel samples, DoG
values, every keypoint field, descriptor norms and values, and the match list
to ~1e-7 relative error. The fixture is committed, so running the tests only
needs Nim and pixie.

To regenerate it (Python is required only for this step):

```sh
python3 -m venv .venv
.venv/bin/pip install -r tools/requirements.txt
git clone https://github.com/DataEdd/SIFT upstream
.venv/bin/python tools/reference.py
```

## Example

```sh
nimble example     # builds a synthetic image, prints statistics, writes keypoints_output.png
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
src/sift/pnm.nim           dependency-free netpbm codec
src/sift/io.nim            pixie Image I/O, conversions and keypoint rendering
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

