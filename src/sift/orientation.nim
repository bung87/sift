## Dominant orientation assignment.
##
## Gradients in a circular window around each keypoint are accumulated into a
## 36-bin (10° per bin) histogram, weighted by magnitude and a Gaussian
## window.  The dominant peak gives rotation invariance; secondary peaks above
## 80% of the maximum produce additional keypoints.

import std/[math, tables]
import ./core
import ./config

type
  Gradients* = tuple[magnitude, orientation: GrayImage]

proc computeGradients*(image: GrayImage): Gradients =
  ## Central-difference gradients.
  ##
  ## `dx = I(x+1, y) - I(x-1, y)`, `dy = I(x, y+1) - I(x, y-1)` (halved), with
  ## zero borders.  Orientation is wrapped to [0, 2π).
  result.magnitude = initGrayImage(image.h, image.w)
  result.orientation = initGrayImage(image.h, image.w)

  for y in 0 ..< image.h:
    for x in 0 ..< image.w:
      var dx = 0.0
      var dy = 0.0
      if x > 0 and x < image.w - 1:
        dx = (image[y, x + 1] - image[y, x - 1]) / 2.0
      if y > 0 and y < image.h - 1:
        dy = (image[y + 1, x] - image[y - 1, x]) / 2.0

      result.magnitude[y, x] = sqrt(dx * dx + dy * dy)
      result.orientation[y, x] = wrap2Pi(arctan2(dy, dx))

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

  let binWidth = TwoPi / float64(numBins)

  for y in yMin .. yMax:
    for x in xMin .. xMax:
      let dx = float64(x) - centerX
      let dy = float64(y) - centerY
      let distance = sqrt(dx * dx + dy * dy)
      if distance > float64(radius):
        continue

      let weight = gaussianWeight(distance, windowSigma)
      let mag = magnitude[y, x]
      let ori = orientation[y, x]
      let contribution = weight * mag

      let binFloat = ori / binWidth
      let binLow = int(floor(binFloat)) mod numBins
      let binHigh = (binLow + 1) mod numBins
      let frac = binFloat - floor(binFloat)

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
): seq[Keypoint] =
  ## Assign one or more dominant orientations to every keypoint.
  result = @[]
  var gradientCache = initTable[(int, int), Gradients]()

  for kp in keypoints:
    let octaveIdx = kp.octave
    let octave = gaussianPyramid[octaveIdx]

    var sigmas = newSeq[float64](octave.len)
    for i in 0 ..< octave.len:
      sigmas[i] = config.sigmaInitial *
                  pow(2.0, float64(i) / float64(config.scalesPerOctave))

    let kpSigmaInOctave =
      if config.upscaleFirstOctave:
        kp.scale / pow(2.0, float64(octaveIdx - 1))
      else:
        kp.scale / pow(2.0, float64(octaveIdx))

    var scaleIdx = 0
    var bestDiff = abs(sigmas[0] - kpSigmaInOctave)
    for i in 1 ..< sigmas.len:
      let diff = abs(sigmas[i] - kpSigmaInOctave)
      if diff < bestDiff:
        bestDiff = diff
        scaleIdx = i
    scaleIdx = max(0, min(scaleIdx, octave.len - 1))

    let cacheKey = (octaveIdx, scaleIdx)
    if not gradientCache.hasKey(cacheKey):
      gradientCache[cacheKey] = computeGradients(octave[scaleIdx])
    let gradients = gradientCache[cacheKey]

    let scaleFactor =
      if config.upscaleFirstOctave:
        pow(2.0, float64(octaveIdx - 1))
      else:
        pow(2.0, float64(octaveIdx))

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
