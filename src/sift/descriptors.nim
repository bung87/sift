## 128-dimensional SIFT descriptors.
##
## A 16x16 patch is rotated to the keypoint orientation, split into a 4x4
## grid of cells, and each cell accumulates an 8-bin gradient histogram.
## Contributions are distributed trilinearly over neighbouring cells and bins.
## The result is L2-normalized, clipped at 0.2 and re-normalized to reduce the
## influence of illumination changes.

import std/[math, tables]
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

  for dy in -radius .. radius:
    for dx in -radius .. radius:
      # Rotate the sample position into the keypoint's canonical frame.
      let rotX = float64(dx) * cosOri + float64(dy) * sinOri
      let rotY = -float64(dx) * sinOri + float64(dy) * cosOri

      if abs(rotX) > halfWindow or abs(rotY) > halfWindow:
        continue

      let sampleX = int(roundHalfEven(kpX + float64(dx)))
      let sampleY = int(roundHalfEven(kpY + float64(dy)))
      if sampleX < 0 or sampleX >= gaussianImage.w or
         sampleY < 0 or sampleY >= gaussianImage.h:
        continue

      let mag = magnitude[sampleY, sampleX]
      let ori = orientation[sampleY, sampleX]
      let relOri = wrap2Pi(ori - kpOri)

      let weight = exp(-(rotX * rotX + rotY * rotY) /
                       (2.0 * weightSigma * weightSigma))

      let cellX = (rotX + halfWindow) / cellSize
      let cellY = (rotY + halfWindow) / cellSize

      let cellXLow = int(floor(cellX - 0.5))
      let cellYLow = int(floor(cellY - 0.5))
      let cellXFrac = cellX - 0.5 - float64(cellXLow)
      let cellYFrac = cellY - 0.5 - float64(cellYLow)

      let binFloat = relOri / binWidth
      let binLow = int(floor(binFloat)) mod numBins
      let binFrac = binFloat - floor(binFloat)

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
            let idx = (cy * gridSize + cx) * numBins + b
            result[idx] += contribution * cellWeight * bWeight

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
): seq[seq[float64]] =
  ## Compute descriptors for all keypoints.
  if keypoints.len == 0:
    return @[]

  result = @[]
  var gradientCache = initTable[(int, int), Gradients]()

  for kp in keypoints:
    let octaveIdx = kp.octave
    let octave = gaussianPyramid[octaveIdx]

    var sigmas = newSeq[float64](octave.len)
    for i in 0 ..< octave.len:
      sigmas[i] = config.sigmaInitial *
                  pow(2.0, float64(i) / float64(config.scalesPerOctave))

    let scaleFactor =
      if config.upscaleFirstOctave:
        pow(2.0, float64(octaveIdx - 1))
      else:
        pow(2.0, float64(octaveIdx))

    let kpSigmaInOctave = kp.scale / scaleFactor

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

    let localKp = Keypoint(
      x: kp.x / scaleFactor,
      y: kp.y / scaleFactor,
      octave: kp.octave,
      scale: kpSigmaInOctave,
      orientation: kp.orientation,
      response: kp.response,
    )

    result.add computeDescriptor(
      localKp, octave[scaleIdx], gradients.magnitude, gradients.orientation, config)
