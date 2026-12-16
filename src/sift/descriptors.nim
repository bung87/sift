## 128-dimensional SIFT descriptors.
##
## A 16x16 patch is rotated to the keypoint orientation, split into a 4x4
## grid of cells, and each cell accumulates an 8-bin gradient histogram.
## Contributions are distributed trilinearly over neighbouring cells and bins.
## The result is L2-normalized, clipped at 0.2 and re-normalized to reduce the
## influence of illumination changes.

import std/math
import ./core
import ./config
import ./orientation

proc rotatePoint*(x, y, angle: float64): tuple[x, y: float64] =
  ## Rotate a point around the origin (counter-clockwise).
  let cosA = cos(angle)
  let sinA = sin(angle)
  (x * cosA - y * sinA, x * sinA + y * cosA)

proc computeDescriptor*(
  keypoint: Keypoint,
  gaussianImage, magnitude, orientation: GrayImage,
  config: SIFTConfig,
): seq[float64] =
  ## Compute the descriptor for one keypoint (in octave coordinates).
  let windowSize = config.descriptorWindowSize
  let gridSize = config.descriptorGridSize
  let numBins = config.descriptorNumBins
  let clipThreshold = config.descriptorClipThreshold

  let cellSize = float64(windowSize) / float64(gridSize)
  result = newSeq[float64](gridSize * gridSize * numBins)

  let kpX = keypoint.x
  let kpY = keypoint.y
  let kpOri = keypoint.orientation

  let cosOri = cos(kpOri)
  let sinOri = sin(kpOri)
  let weightSigma = float64(windowSize) / 2.0
  let radius = int(roundHalfEven(float64(windowSize) * sqrt(2.0) / 2.0))
  let binWidth = TwoPi / float64(numBins)
  let halfWindow = float64(windowSize) / 2.0
  let w = gaussianImage.w
  let h = gaussianImage.h
  let magData = magnitude.data
  let oriData = orientation.data
  let magPtr = cast[ptr UncheckedArray[float64]](unsafeAddr magData[0])
  let oriPtr = cast[ptr UncheckedArray[float64]](unsafeAddr oriData[0])

  # Sample coordinates depend only on dx / dy, and because (rotX, rotY) is a
  # rotation of (dx, dy), rotX^2 + rotY^2 = dx^2 + dy^2, so the Gaussian
  # window factorises into an x term and a y term.
  let span = 2 * radius + 1
  var sampleX = newSeq[int](span)
  var sampleY = newSeq[int](span)
  var validX = newSeq[bool](span)
  var validY = newSeq[bool](span)
  var weightX = newSeq[float64](span)
  var weightY = newSeq[float64](span)
  let invTwoSigmaSq = 1.0 / (2.0 * weightSigma * weightSigma)
  for dx in -radius .. radius:
    let i = dx + radius
    let sx = int(roundHalfEven(kpX + float64(dx)))
    sampleX[i] = sx
    validX[i] = sx >= 0 and sx < w
    let d = float64(dx)
    weightX[i] = exp(-(d * d) * invTwoSigmaSq)
  for dy in -radius .. radius:
    let i = dy + radius
    let sy = int(roundHalfEven(kpY + float64(dy)))
    sampleY[i] = sy
    validY[i] = sy >= 0 and sy < h
    let d = float64(dy)
    weightY[i] = exp(-(d * d) * invTwoSigmaSq)

  for dy in -radius .. radius:
    let iy = dy + radius
    let fdy = float64(dy)
    let wy = weightY[iy]
    let sy = sampleY[iy]
    let yValid = validY[iy]
    let yBase = sy * w
    let dySin = fdy * sinOri
    let dyCos = fdy * cosOri
    for dx in -radius .. radius:
      let ix = dx + radius
      let fdx = float64(dx)
      let rotX = fdx * cosOri + dySin
      let rotY = -fdx * sinOri + dyCos
      if abs(rotX) > halfWindow or abs(rotY) > halfWindow:
        continue
      if not yValid or not validX[ix]:
        continue
      let idx = yBase + sampleX[ix]
      let mag = magPtr[idx]
      let ori = oriPtr[idx]
      var relOri = ori - kpOri
      if relOri < 0.0:
        relOri += TwoPi
      elif relOri >= TwoPi:
        relOri -= TwoPi
      let weight = wy * weightX[ix]
      let cellX = (rotX + halfWindow) / cellSize
      let cellY = (rotY + halfWindow) / cellSize
      let cellXLow = int(floor(cellX - 0.5))
      let cellYLow = int(floor(cellY - 0.5))
      let cellXFrac = cellX - 0.5 - float64(cellXLow)
      let cellYFrac = cellY - 0.5 - float64(cellYLow)
      let binFloat = relOri / binWidth
      let fl = floor(binFloat)
      let binLow = int(fl) mod numBins
      let binFrac = binFloat - fl
      let contribution = weight * mag

      # Trilinear interpolation over a 2x2 spatial cell neighbourhood and two
      # adjacent orientation bins.
      for cxOffset in 0 .. 1:
        let cx = cellXLow + cxOffset
        if cx < 0 or cx >= gridSize:
          continue
        let cxWeight = if cxOffset == 0: 1.0 - cellXFrac else: cellXFrac

        for cyOffset in 0 .. 1:
          let cy = cellYLow + cyOffset
          if cy < 0 or cy >= gridSize:
            continue
          let cyWeight = if cyOffset == 0: 1.0 - cellYFrac else: cellYFrac
          let cellWeight = cxWeight * cyWeight

          for bOffset in 0 .. 1:
            let b = (binLow + bOffset) mod numBins
            let bWeight = if bOffset == 0: 1.0 - binFrac else: binFrac
            let outIdx = (cy * gridSize + cx) * numBins + b
            result[outIdx] += contribution * cellWeight * bWeight

  # L2 normalize -> clip -> renormalize.
  var norm = 0.0
  for v in result:
    norm += v * v
  norm = sqrt(norm)
  if norm > 1e-10:
    for i in 0 ..< result.len:
      result[i] /= norm

  for i in 0 ..< result.len:
    result[i] = clampf(result[i], 0.0, clipThreshold)

  norm = 0.0
  for v in result:
    norm += v * v
  norm = sqrt(norm)
  if norm > 1e-10:
    for i in 0 ..< result.len:
      result[i] /= norm

proc computeDescriptors*(
  keypoints: seq[Keypoint],
  gaussianPyramid: seq[seq[GrayImage]],
  config: SIFTConfig,
  gradientCache: var GradientCache,
): seq[seq[float64]] =
  ## Compute descriptors for all keypoints, reusing and populating
  ## `gradientCache` (shared with orientation assignment when available).
  if keypoints.len == 0:
    return @[]

  result = newSeqOfCap[seq[float64]](keypoints.len)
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

    let localKp = Keypoint(
      x: kp.x / scaleFactor,
      y: kp.y / scaleFactor,
      octave: kp.octave,
      scale: kpSigmaInOctave,
      orientation: kp.orientation,
      response: kp.response,
    )

    result.add computeDescriptor(
      localKp, gaussianPyramid[octaveIdx][scaleIdx], gradients.magnitude,
      gradients.orientation, config)

proc computeDescriptors*(
  keypoints: seq[Keypoint],
  gaussianPyramid: seq[seq[GrayImage]],
  config: SIFTConfig,
): seq[seq[float64]] =
  ## Compute descriptors for all keypoints.
  var cache = initGradientCache(gaussianPyramid)
  computeDescriptors(keypoints, gaussianPyramid, config, cache)
