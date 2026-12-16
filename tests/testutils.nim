## Shared fixtures for the test suite.

import std/[math, random, unittest]
import sift

proc blobImage*(size = 128): GrayImage =
  ## Three Gaussian blobs; the same fixture used by the Python tests.
  result = initGrayImage(size, size)
  let blobs = [(32.0, 32.0, 10.0), (96.0, 32.0, 8.0), (64.0, 96.0, 12.0)]
  for y in 0 ..< size:
    for x in 0 ..< size:
      var value = 0.0
      for (cx, cy, sigma) in blobs:
        let dx = float64(x) - cx
        let dy = float64(y) - cy
        value += exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma))
      result[y, x] = value

  let (lo, hi) = result.minMax()
  let range = hi - lo + 1e-10
  for i in 0 ..< result.data.len:
    result.data[i] = (result.data[i] - lo) / range

proc templateImage*(size = 64, pattern = "blob"): GrayImage =
  ## Blob or ring template used by the template-library tests.
  result = initGrayImage(size, size)
  let center = float64(size div 2)
  for y in 0 ..< size:
    for x in 0 ..< size:
      let dx = float64(x) - center
      let dy = float64(y) - center
      case pattern
      of "blob":
        let sigma = float64(size div 4)
        result[y, x] = exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma))
      of "ring":
        let distance = sqrt(dx * dx + dy * dy)
        let radius = float64(size div 3)
        let diff = distance - radius
        result[y, x] = exp(-(diff * diff) / (2.0 * 5.0 * 5.0))
      else:
        result[y, x] = 0.0

proc randomImage*(size: int, seed = 42): GrayImage =
  ## Deterministic pseudo-random image in [0, 1).
  var rng = initRand(seed)
  result = initGrayImage(size, size)
  for i in 0 ..< result.data.len:
    result.data[i] = rng.rand(1.0)

proc approx*(a, b: float64, tolerance = 1e-9): bool =
  abs(a - b) <= tolerance * (1.0 + abs(b))

proc checkImageClose*(actual, expected: GrayImage, tolerance = 1e-9) =
  check actual.h == expected.h
  check actual.w == expected.w
  var maxDiff = 0.0
  for i in 0 ..< min(actual.data.len, expected.data.len):
    maxDiff = max(maxDiff, abs(actual.data[i] - expected.data[i]))
  if maxDiff > tolerance:
    checkpoint "max pixel difference: " & $maxDiff
    check false

proc rgbFromGray*(gray: GrayImage): seq[float64] =
  ## Interleaved RGB copy of a grayscale image.
  result = newSeq[float64](gray.w * gray.h * 3)
  for i in 0 ..< gray.data.len:
    result[i * 3] = gray.data[i]
    result[i * 3 + 1] = gray.data[i]
    result[i * 3 + 2] = gray.data[i]
