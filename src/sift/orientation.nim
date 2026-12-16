## Dominant orientation assignment.
##
## Gradients in a circular window around each keypoint are accumulated into a
## 36-bin (10° per bin) histogram, weighted by magnitude and a Gaussian
## window.  The dominant peak gives rotation invariance; secondary peaks above
## 80% of the maximum produce additional keypoints.

import std/math
import ./core
import ./config

type
  Gradients* = tuple[magnitude, orientation: GrayImage]

  GradientCache* = object
    ## Reusable cache of gradient images for (octave, scale) pairs. Sharing it
    ## between orientation assignment and descriptor computation avoids
    ## computing the same gradients twice.
    maxLevels*: int
    data*: seq[Gradients]
    ready*: seq[bool]
    threads*: int

proc initGradientCache*(pyramid: seq[seq[GrayImage]], threads = 1): GradientCache =
  let maxLevels = if pyramid.len > 0: pyramid[0].len else: 0
  result.maxLevels = maxLevels
  result.data = newSeq[Gradients](pyramid.len * maxLevels)
  result.ready = newSeq[bool](result.data.len)
  result.threads = threads

{.emit: """
#include <stddef.h>
#include <math.h>
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#define FS_O_HAVE_GCD 1
#else
#define FS_O_HAVE_GCD 0
#endif
#if defined(_MSC_VER) || defined(__cplusplus)
#define FS_O_RESTRICT __restrict
#else
#define FS_O_RESTRICT restrict
#endif
#define FS_O_TWO_PI (2.0 * 3.141592653589793)

static inline void fs_grad_store(double *FS_O_RESTRICT mag,
                                 double *FS_O_RESTRICT ori,
                                 size_t idx, double dx, double dy) {
  mag[idx] = sqrt(dx * dx + dy * dy);
  double angle = atan2(dy, dx);
  if (angle < 0.0) {
    angle += FS_O_TWO_PI;
  } else if (angle >= FS_O_TWO_PI) {
    angle = 0.0;
  }
  ori[idx] = angle;
}

static void fs_grad_row(const double *FS_O_RESTRICT src,
                        double *FS_O_RESTRICT mag,
                        double *FS_O_RESTRICT ori, int w, int h, int y) {
  const double *FS_O_RESTRICT row = src + (size_t)y * (size_t)w;
  double *FS_O_RESTRICT mrow = mag + (size_t)y * (size_t)w;
  double *FS_O_RESTRICT orow = ori + (size_t)y * (size_t)w;
  const int hasUD = (y > 0 && y < h - 1);
  for (int x = 0; x < w; x++) {
    if (x > 0 && x < w - 1) {
      const double dx = (row[x + 1] - row[x - 1]) / 2.0;
      if (hasUD) {
        const double dy = (row[x + w] - row[x - w]) / 2.0;
        mrow[x] = sqrt(dx * dx + dy * dy);
        double angle = atan2(dy, dx);
        if (angle < 0.0) {
          angle += FS_O_TWO_PI;
        } else if (angle >= FS_O_TWO_PI) {
          angle = 0.0;
        }
        orow[x] = angle;
      } else {
        fs_grad_store(mrow, orow, (size_t)x, dx, 0.0);
      }
    } else if (hasUD) {
      fs_grad_store(mrow, orow, (size_t)x, 0.0,
                    (row[x + w] - row[x - w]) / 2.0);
    } else {
      fs_grad_store(mrow, orow, (size_t)x, 0.0, 0.0);
    }
  }
}

/* Central-difference gradients with zero-padded derivative rules. */
static void fs_gradients(const double *FS_O_RESTRICT src,
                         double *FS_O_RESTRICT mag,
                         double *FS_O_RESTRICT ori,
                         int w, int h, int threaded) {
#if FS_O_HAVE_GCD
  if (threaded) {
    dispatch_apply((size_t)h, DISPATCH_APPLY_AUTO, ^(size_t y) {
      fs_grad_row(src, mag, ori, w, h, (int)y);
    });
    return;
  }
#else
  (void)threaded;
#endif
  for (int y = 0; y < h; y++) {
    fs_grad_row(src, mag, ori, w, h, y);
  }
}
""".}

proc fsGradients(src, mag, ori: ptr UncheckedArray[float64], w, h,
    threaded: cint) {.importc: "fs_gradients", nodecl.}

proc computeGradients*(image: GrayImage, threads = 1): Gradients =
  ## Central-difference gradients.
  ##
  ## `dx = I(x+1, y) - I(x-1, y)`, `dy = I(x, y+1) - I(x, y-1)` (halved), with
  ## zero borders.  Orientation is wrapped to [0, 2π). When `threads > 1`
  ## rows are processed in parallel on platforms with GCD.
  let h = image.h
  let w = image.w
  result.magnitude = initGrayImage(h, w)
  result.orientation = initGrayImage(h, w)
  if w < 3 or h < 3:
    return
  let srcData = image.data
  let src = cast[ptr UncheckedArray[float64]](unsafeAddr srcData[0])
  let magPtr = cast[ptr UncheckedArray[float64]](addr result.magnitude.data[0])
  let oriPtr = cast[ptr UncheckedArray[float64]](addr result.orientation.data[0])
  fsGradients(src, magPtr, oriPtr, cint(w), cint(h),
      cint(if threads > 1: 1 else: 0))

proc getGradients*(cache: var GradientCache, pyramid: seq[seq[GrayImage]],
    octaveIdx, scaleIdx: int): ptr Gradients =
  ## Borrow the cached gradients for one (octave, scale) level, computing them
  ## on first use. The returned pointer stays valid while `cache` is alive.
  let idx = octaveIdx * cache.maxLevels + scaleIdx
  if not cache.ready[idx]:
    cache.data[idx] = computeGradients(pyramid[octaveIdx][scaleIdx], cache.threads)
    cache.ready[idx] = true
  addr cache.data[idx]

proc gaussianWeight*(distance, sigma: float64): float64 =
  ## `exp(-d² / (2σ²))`.
  exp(-(distance * distance) / (2.0 * sigma * sigma))

proc buildOrientationHistogram*(
  magnitude, orientation: GrayImage,
  centerX, centerY, scale: float64,
  numBins = 36,
): seq[float64] =
  ## Weighted orientation histogram around a keypoint.
  ##
  ## The sampling window has radius `3 * 1.5 * scale`; samples outside the
  ## circle are skipped and the rest are linearly interpolated between bins.
  result = newSeq[float64](numBins)
  let windowSigma = 1.5 * scale
  let radius = int(roundHalfEven(3.0 * windowSigma))

  let cx = int(roundHalfEven(centerX))
  let cy = int(roundHalfEven(centerY))

  let yMin = max(0, cy - radius)
  let yMax = min(magnitude.h - 1, cy + radius)
  let xMin = max(0, cx - radius)
  let xMax = min(magnitude.w - 1, cx + radius)
  if xMin > xMax or yMin > yMax:
    return

  let w = magnitude.w
  let magData = magnitude.data
  let oriData = orientation.data
  let magPtr = cast[ptr UncheckedArray[float64]](unsafeAddr magData[0])
  let oriPtr = cast[ptr UncheckedArray[float64]](unsafeAddr oriData[0])

  # The Gaussian window is separable: exp(-(dx^2 + dy^2) / 2σ^2) factors into
  # an x term and a y term, so only O(width + height) exponentials are needed.
  let invTwoSigmaSq = 1.0 / (2.0 * windowSigma * windowSigma)
  let radiusSq = float64(radius) * float64(radius)
  let binWidth = TwoPi / float64(numBins)
  let cols = xMax - xMin + 1
  let rows = yMax - yMin + 1
  var xSq = newSeq[float64](cols)
  var xWeight = newSeq[float64](cols)
  var ySq = newSeq[float64](rows)
  var yWeight = newSeq[float64](rows)
  for x in xMin .. xMax:
    let dx = float64(x) - centerX
    let d2 = dx * dx
    xSq[x - xMin] = d2
    xWeight[x - xMin] = exp(-d2 * invTwoSigmaSq)
  for y in yMin .. yMax:
    let dy = float64(y) - centerY
    let d2 = dy * dy
    ySq[y - yMin] = d2
    yWeight[y - yMin] = exp(-d2 * invTwoSigmaSq)

  for y in yMin .. yMax:
    let rowBase = y * w
    let wy = yWeight[y - yMin]
    let dy2 = ySq[y - yMin]
    for x in xMin .. xMax:
      let xi = x - xMin
      if sqrt(xSq[xi] + dy2) > float64(radius):
        continue
      let idx = rowBase + x
      let mag = magPtr[idx]
      let ori = oriPtr[idx]
      let contribution = wy * xWeight[xi] * mag

      let binFloat = ori / binWidth
      let fl = floor(binFloat)
      let binLow = int(fl) mod numBins
      let binHigh = (binLow + 1) mod numBins
      let frac = binFloat - fl

      result[binLow] += contribution * (1.0 - frac)
      result[binHigh] += contribution * frac

proc smoothHistogram*(histogram: seq[float64], iterations = 2): seq[float64] =
  ## Circular `[1, 2, 1] / 4` smoothing.
  result = histogram
  let numBins = histogram.len
  for _ in 0 ..< iterations:
    var temp = newSeq[float64](numBins)
    for i in 0 ..< numBins:
      let prevIdx = (i - 1 + numBins) mod numBins
      let nextIdx = (i + 1) mod numBins
      temp[i] = (result[prevIdx] + 2.0 * result[i] + result[nextIdx]) / 4.0
    result = temp

proc findOrientationPeaks*(
  histogram: seq[float64],
  peakRatio = 0.8,
): seq[float64] =
  ## Return all local maxima above `peakRatio * max`, refined to sub-bin
  ## accuracy with parabolic interpolation.
  result = @[]
  let numBins = histogram.len
  if numBins == 0:
    return

  var maxValue = -Inf
  for v in histogram:
    if v > maxValue: maxValue = v
  let threshold = maxValue * peakRatio
  let binWidth = TwoPi / float64(numBins)

  for i in 0 ..< numBins:
    let prevIdx = (i - 1 + numBins) mod numBins
    let nextIdx = (i + 1) mod numBins
    if histogram[i] > histogram[prevIdx] and histogram[i] > histogram[nextIdx]:
      if histogram[i] >= threshold:
        let left = histogram[prevIdx]
        let center = histogram[i]
        let right = histogram[nextIdx]
        var offset = 0.5 * (left - right) / (left - 2.0 * center + right + 1e-10)
        offset = clampf(offset, -0.5, 0.5)
        result.add wrap2Pi((float64(i) + offset) * binWidth)

proc assignOrientations*(
  keypoints: seq[Keypoint],
  gaussianPyramid: seq[seq[GrayImage]],
  config: SIFTConfig,
  gradientCache: var GradientCache,
): seq[Keypoint] =
  ## Assign one or more dominant orientations to every keypoint, reusing and
  ## populating `gradientCache`.
  result = @[]
  if keypoints.len == 0:
    return

  # Sigma spacing and octave scale factors only depend on the config, so
  # compute them once instead of for every keypoint.
  var sigmas = newSeq[float64](gaussianPyramid[0].len)
  for i in 0 ..< sigmas.len:
    sigmas[i] = config.sigmaInitial *
                pow(2.0, float64(i) / float64(config.scalesPerOctave))
  var scaleFactors = newSeq[float64](gaussianPyramid.len)
  for octaveIdx in 0 ..< scaleFactors.len:
    scaleFactors[octaveIdx] =
      if config.upscaleFirstOctave:
        pow(2.0, float64(octaveIdx - 1))
      else:
        pow(2.0, float64(octaveIdx))

  for kp in keypoints:
    let octaveIdx = kp.octave
    let nScales = gaussianPyramid[octaveIdx].len
    let scaleFactor = scaleFactors[octaveIdx]

    let kpSigmaInOctave = kp.scale / scaleFactor

    var scaleIdx = 0
    var bestDiff = abs(sigmas[0] - kpSigmaInOctave)
    for i in 1 ..< nScales:
      let diff = abs(sigmas[i] - kpSigmaInOctave)
      if diff < bestDiff:
        bestDiff = diff
        scaleIdx = i
    scaleIdx = max(0, min(scaleIdx, nScales - 1))

    let gradients = gradientCache.getGradients(gaussianPyramid, octaveIdx, scaleIdx)

    let localX = kp.x / scaleFactor
    let localY = kp.y / scaleFactor
    let localScale = kpSigmaInOctave

    if localX < 1.0 or localX >= float64(gradients.magnitude.w - 1) or
       localY < 1.0 or localY >= float64(gradients.magnitude.h - 1):
      continue

    var histogram = buildOrientationHistogram(
      gradients.magnitude, gradients.orientation,
      localX, localY, localScale,
      config.orientationBins,
    )
    histogram = smoothHistogram(histogram)
    let orientations = findOrientationPeaks(histogram, config.orientationPeakRatio)

    for ori in orientations:
      result.add Keypoint(
        x: kp.x,
        y: kp.y,
        octave: kp.octave,
        scale: kp.scale,
        orientation: ori,
        response: kp.response,
      )

proc assignOrientations*(
  keypoints: seq[Keypoint],
  gaussianPyramid: seq[seq[GrayImage]],
  config: SIFTConfig,
): seq[Keypoint] =
  ## Assign one or more dominant orientations to every keypoint.
  var cache = initGradientCache(gaussianPyramid)
  assignOrientations(keypoints, gaussianPyramid, config, cache)
