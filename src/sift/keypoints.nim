## Keypoint detection and sub-pixel localization.
##
## 1. find local extrema in the 3x3x3 DoG neighbourhood
## 2. refine with a second-order Taylor expansion
## 3. reject low-contrast responses
## 4. reject edge-like responses using the 2D Hessian curvature ratio

import std/[math, options, algorithm]
import ./core
import ./config
import ./gaussian

const
  MAX_LOCALIZATION_ITERATIONS* = 5
  LOCALIZATION_CONVERGENCE_THRESHOLD* = 0.5

type
  LocalizedKeypoint* = tuple[x, y, scale, response: float64]

proc findExtremaLocations*(dogOctave: seq[GrayImage], scaleIdx: int): seq[tuple[y, x: int]] =
  ## Candidate extrema: strictly larger (or smaller) than all 26 neighbours.
  ##
  ## The comparison strictness matches the reference implementation exactly:
  ## strict inequality against the scale above/below, non-strict against the
  ## current scale (which includes the centre).
  result = @[]
  let current = dogOctave[scaleIdx]
  let below = dogOctave[scaleIdx - 1]
  let above = dogOctave[scaleIdx + 1]

  for y in 1 ..< current.h - 1:
    for x in 1 ..< current.w - 1:
      let value = current[y, x]

      var belowMax = -Inf
      var belowMin = Inf
      var currentMax = -Inf
      var currentMin = Inf
      var aboveMax = -Inf
      var aboveMin = Inf

      for dy in -1 .. 1:
        for dx in -1 .. 1:
          let vb = below[y + dy, x + dx]
          let vc = current[y + dy, x + dx]
          let va = above[y + dy, x + dx]
          if vb > belowMax: belowMax = vb
          if vb < belowMin: belowMin = vb
          if vc > currentMax: currentMax = vc
          if vc < currentMin: currentMin = vc
          if va > aboveMax: aboveMax = va
          if va < aboveMin: aboveMin = va

      let isMax = value > belowMax and value > aboveMax and value >= currentMax
      let isMin = value < belowMin and value < aboveMin and value <= currentMin
      if isMax or isMin:
        result.add (y, x)

proc computeGradient*(
  dogOctave: seq[GrayImage],
  scaleIdx, y, x: int,
): Vec3 =
  ## Central differences `[dD/dx, dD/dy, dD/ds]`.
  let current = dogOctave[scaleIdx]
  let below = dogOctave[scaleIdx - 1]
  let above = dogOctave[scaleIdx + 1]

  result[0] = (current[y, x + 1] - current[y, x - 1]) / 2.0
  result[1] = (current[y + 1, x] - current[y - 1, x]) / 2.0
  result[2] = (above[y, x] - below[y, x]) / 2.0

proc computeHessian*(
  dogOctave: seq[GrayImage],
  scaleIdx, y, x: int,
): Mat3 =
  ## 3x3 Hessian with finite-difference second derivatives.
  let current = dogOctave[scaleIdx]
  let below = dogOctave[scaleIdx - 1]
  let above = dogOctave[scaleIdx + 1]
  let center = current[y, x]

  let dxx = current[y, x + 1] + current[y, x - 1] - 2.0 * center
  let dyy = current[y + 1, x] + current[y - 1, x] - 2.0 * center
  let dss = above[y, x] + below[y, x] - 2.0 * center

  let dxy = (current[y + 1, x + 1] - current[y + 1, x - 1] -
             current[y - 1, x + 1] + current[y - 1, x - 1]) / 4.0
  let dxs = (above[y, x + 1] - above[y, x - 1] -
             below[y, x + 1] + below[y, x - 1]) / 4.0
  let dys = (above[y + 1, x] - above[y - 1, x] -
             below[y + 1, x] + below[y - 1, x]) / 4.0

  result = [
    [dxx, dxy, dxs],
    [dxy, dyy, dys],
    [dxs, dys, dss],
  ]

proc checkEdgeResponse*(
  dogOctave: seq[GrayImage],
  scaleIdx, y, x: int,
  edgeThreshold: float64,
): bool =
  ## Reject points where one principal curvature dominates (edges).
  ##
  ## `trace² / det = (r + 1)² / r` for a curvature ratio `r`; the check avoids
  ## computing eigenvalues explicitly.
  let current = dogOctave[scaleIdx]
  let center = current[y, x]

  let dxx = current[y, x + 1] + current[y, x - 1] - 2.0 * center
  let dyy = current[y + 1, x] + current[y - 1, x] - 2.0 * center
  let dxy = (current[y + 1, x + 1] - current[y + 1, x - 1] -
             current[y - 1, x + 1] + current[y - 1, x - 1]) / 4.0

  let trace = dxx + dyy
  let det = dxx * dyy - dxy * dxy
  if det <= 0.0:
    return false

  let r = edgeThreshold
  let threshold = (r + 1.0) * (r + 1.0) / r
  (trace * trace / det) < threshold

proc localizeKeypoint*(
  dogOctave: seq[GrayImage],
  scaleIdx, y, x: int,
  contrastThreshold, edgeThreshold: float64,
): Option[LocalizedKeypoint] =
  ## Refine a candidate to sub-pixel accuracy.
  ##
  ## `Δx = -H⁻¹ g`; if the step exceeds half a pixel the keypoint is
  ## re-centred and the process repeats (at most 5 times).
  let numScales = dogOctave.len
  let height = dogOctave[0].h
  let width = dogOctave[0].w

  var si = scaleIdx
  var yy = y
  var xx = x
  var gradient: Vec3
  var offset: Vec3
  var converged = false

  for _ in 0 ..< MAX_LOCALIZATION_ITERATIONS:
    if si < 1 or si >= numScales - 1 or
       yy < 1 or yy >= height - 1 or
       xx < 1 or xx >= width - 1:
      return none(LocalizedKeypoint)

    gradient = computeGradient(dogOctave, si, yy, xx)
    let hessian = computeHessian(dogOctave, si, yy, xx)

    var negativeGradient: Vec3
    for i in 0 .. 2:
      negativeGradient[i] = -gradient[i]

    if not solve3(hessian, negativeGradient, offset):
      return none(LocalizedKeypoint)

    if not (offset[0].isFinite and offset[1].isFinite and offset[2].isFinite):
      return none(LocalizedKeypoint)

    if abs(offset[0]) < LOCALIZATION_CONVERGENCE_THRESHOLD and
       abs(offset[1]) < LOCALIZATION_CONVERGENCE_THRESHOLD and
       abs(offset[2]) < LOCALIZATION_CONVERGENCE_THRESHOLD:
      converged = true
      break

    xx += int(roundHalfEven(offset[0]))
    yy += int(roundHalfEven(offset[1]))
    si += int(roundHalfEven(offset[2]))

  if not converged:
    return none(LocalizedKeypoint)

  if si < 1 or si >= numScales - 1 or
     yy < 1 or yy >= height - 1 or
     xx < 1 or xx >= width - 1:
    return none(LocalizedKeypoint)

  # Contrast at the refined location: D(x̂) = D + ½ gᵀ Δx.
  let dogValue = dogOctave[si][yy, xx]
  let response = dogValue + 0.5 * dot(gradient, offset)
  if abs(response) < contrastThreshold:
    return none(LocalizedKeypoint)

  if not checkEdgeResponse(dogOctave, si, yy, xx, edgeThreshold):
    return none(LocalizedKeypoint)

  some((
    x: float64(xx) + offset[0],
    y: float64(yy) + offset[1],
    scale: float64(si) + offset[2],
    response: abs(response),
  ))

proc detectKeypointsInOctave*(
  dogOctave: seq[GrayImage],
  gaussianOctave: seq[GrayImage],
  octaveIdx: int,
  sigmas: seq[float64],
  config: SIFTConfig,
  contrastThreshold: float64,
): seq[Keypoint] =
  ## Detect keypoints in one octave (orientation is assigned later).
  discard gaussianOctave # kept for API parity with the reference

  result = @[]
  let numScales = dogOctave.len

  for scaleIdx in 1 ..< numScales - 1:
    let candidates = findExtremaLocations(dogOctave, scaleIdx)
    for (y, x) in candidates:
      let localized = localizeKeypoint(
        dogOctave, scaleIdx, y, x, contrastThreshold, config.edgeThreshold)
      if localized.isNone:
        continue

      let refined = localized.get
      let scaleFactor =
        if config.upscaleFirstOctave:
          pow(2.0, float64(octaveIdx - 1))
        else:
          pow(2.0, float64(octaveIdx))

      var sigmaIdx = int(roundHalfEven(refined.scale))
      sigmaIdx = max(0, min(sigmaIdx, sigmas.len - 1))
      let absoluteSigma = getScaleAtOctave(
        octaveIdx, sigmaIdx, sigmas, config.upscaleFirstOctave)

      result.add Keypoint(
        x: refined.x * scaleFactor,
        y: refined.y * scaleFactor,
        octave: octaveIdx,
        scale: absoluteSigma,
        orientation: 0.0,
        response: refined.response,
      )

proc detectKeypoints*(
  dogPyramid: seq[seq[GrayImage]],
  gaussianPyramid: seq[seq[GrayImage]],
  sigmasPerOctave: seq[seq[float64]],
  config: SIFTConfig,
  imageStd: float64 = NaN,
): seq[Keypoint] =
  ## Detect keypoints across the whole DoG pyramid.
  var contrastThreshold = config.contrastThreshold
  if config.adaptiveContrast and not imageStd.isNaN:
    contrastThreshold = config.computeAdaptiveContrastThreshold(imageStd)

  result = @[]
  for octaveIdx in 0 ..< dogPyramid.len:
    result.add detectKeypointsInOctave(
      dogPyramid[octaveIdx],
      gaussianPyramid[octaveIdx],
      octaveIdx,
      sigmasPerOctave[octaveIdx],
      config,
      contrastThreshold,
    )

  if config.maxKeypoints.isSome and result.len > config.maxKeypoints.get:
    result.sort(proc(a, b: Keypoint): int = cmp(b.response, a.response))
    result.setLen(config.maxKeypoints.get)
