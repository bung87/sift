## Keypoint detection and sub-pixel localization.
##
## 1. find local extrema in the 3x3x3 DoG neighbourhood
## 2. refine with a second-order Taylor expansion
## 3. reject low-contrast responses
## 4. reject edge-like responses using the 2D Hessian curvature ratio

import std/[math, options, algorithm, typedthreads]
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
  let w = dogOctave[scaleIdx].w
  let h = dogOctave[scaleIdx].h
  let cur = cast[ptr UncheckedArray[float64]](
      unsafeAddr dogOctave[scaleIdx].data[0])
  let prev = cast[ptr UncheckedArray[float64]](
      unsafeAddr dogOctave[scaleIdx - 1].data[0])
  let next = cast[ptr UncheckedArray[float64]](
      unsafeAddr dogOctave[scaleIdx + 1].data[0])

  template lo3(a, b, c: float64): float64 =
    min(a, min(b, c))
  template hi3(a, b, c: float64): float64 =
    max(a, max(b, c))

  for y in 1 ..< h - 1:
    let row = y * w
    for x in 1 ..< w - 1:
      let idx = row + x
      let value = cur[idx]

      let up = idx - w
      let dn = idx + w

      template planeMax(p: ptr UncheckedArray[float64]): float64 =
        hi3(hi3(p[up - 1], p[up], p[up + 1]),
            hi3(p[idx - 1], p[idx], p[idx + 1]),
            hi3(p[dn - 1], p[dn], p[dn + 1]))
      template planeMin(p: ptr UncheckedArray[float64]): float64 =
        lo3(lo3(p[up - 1], p[up], p[up + 1]),
            lo3(p[idx - 1], p[idx], p[idx + 1]),
            lo3(p[dn - 1], p[dn], p[dn + 1]))

      # The centre must already be a 3x3 extremum in its own scale plane;
      # only those rare pixels need the neighbouring DoG planes checked.
      var isExtremum = false
      if value >= planeMax(cur):
        if value > planeMax(prev) and value > planeMax(next):
          isExtremum = true
      if not isExtremum and value <= planeMin(cur):
        if value < planeMin(prev) and value < planeMin(next):
          isExtremum = true
      if isExtremum:
        result.add (y, x)

proc computeGradient*(
  dogOctave: seq[GrayImage],
  scaleIdx, y, x: int,
): Vec3 =
  ## Central differences `[dD/dx, dD/dy, dD/ds]`.
  let w = dogOctave[scaleIdx].w
  let idx = y * w + x
  let cur = dogOctave[scaleIdx].data
  let prev = dogOctave[scaleIdx - 1].data
  let next = dogOctave[scaleIdx + 1].data

  result[0] = (cur[idx + 1] - cur[idx - 1]) / 2.0
  result[1] = (cur[idx + w] - cur[idx - w]) / 2.0
  result[2] = (next[idx] - prev[idx]) / 2.0

proc computeHessian*(
  dogOctave: seq[GrayImage],
  scaleIdx, y, x: int,
): Mat3 =
  ## 3x3 Hessian with finite-difference second derivatives.
  let w = dogOctave[scaleIdx].w
  let idx = y * w + x
  let cur = dogOctave[scaleIdx].data
  let prev = dogOctave[scaleIdx - 1].data
  let next = dogOctave[scaleIdx + 1].data
  let center = cur[idx]

  let dxx = cur[idx + 1] + cur[idx - 1] - 2.0 * center
  let dyy = cur[idx + w] + cur[idx - w] - 2.0 * center
  let dss = next[idx] + prev[idx] - 2.0 * center

  let dxy = (cur[idx + w + 1] - cur[idx + w - 1] -
             cur[idx - w + 1] + cur[idx - w - 1]) / 4.0
  let dxs = (next[idx + 1] - next[idx - 1] -
             prev[idx + 1] + prev[idx - 1]) / 4.0
  let dys = (next[idx + w] - next[idx - w] -
             prev[idx + w] + prev[idx - w]) / 4.0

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
  let w = dogOctave[scaleIdx].w
  let idx = y * w + x
  let cur = dogOctave[scaleIdx].data
  let center = cur[idx]

  let dxx = cur[idx + 1] + cur[idx - 1] - 2.0 * center
  let dyy = cur[idx + w] + cur[idx - w] - 2.0 * center
  let dxy = (cur[idx + w + 1] - cur[idx + w - 1] -
             cur[idx - w + 1] + cur[idx - w - 1]) / 4.0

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

type
  DetectOctaveArg = object
    dogPyramid: ptr seq[seq[GrayImage]]
    gaussianPyramid: ptr seq[seq[GrayImage]]
    sigmasPerOctave: ptr seq[seq[float64]]
    config: SIFTConfig
    contrastThreshold: float64
    startOctave, endOctave: int
    results: ptr UncheckedArray[seq[Keypoint]]

proc detectOctaveWorker(arg: DetectOctaveArg) {.thread.} =
  for octaveIdx in arg.startOctave ..< arg.endOctave:
    arg.results[octaveIdx] = detectKeypointsInOctave(
      arg.dogPyramid[][octaveIdx],
      arg.gaussianPyramid[][octaveIdx],
      octaveIdx,
      arg.sigmasPerOctave[][octaveIdx],
      arg.config,
      arg.contrastThreshold,
    )

proc detectKeypoints*(
  dogPyramid: seq[seq[GrayImage]],
  gaussianPyramid: seq[seq[GrayImage]],
  sigmasPerOctave: seq[seq[float64]],
  config: SIFTConfig,
  imageStd: float64 = NaN,
  threads = 1,
): seq[Keypoint] =
  ## Detect keypoints across the whole DoG pyramid. With `threads > 1` the
  ## octaves are processed in parallel while the result order is preserved.
  var contrastThreshold = config.contrastThreshold
  if config.adaptiveContrast and not imageStd.isNaN:
    contrastThreshold = config.computeAdaptiveContrastThreshold(imageStd)

  result = @[]
  let octaveCount = dogPyramid.len
  if threads <= 1 or octaveCount <= 1:
    for octaveIdx in 0 ..< octaveCount:
      result.add detectKeypointsInOctave(
        dogPyramid[octaveIdx],
        gaussianPyramid[octaveIdx],
        octaveIdx,
        sigmasPerOctave[octaveIdx],
        config,
        contrastThreshold,
      )
  else:
    let workerCount = min(threads, octaveCount)
    var results = newSeq[seq[Keypoint]](octaveCount)
    let resultsPtr = cast[ptr UncheckedArray[seq[Keypoint]]](addr results[0])
    let dogPtr = unsafeAddr dogPyramid
    let gaussPtr = unsafeAddr gaussianPyramid
    let sigmasPtr = unsafeAddr sigmasPerOctave
    var workers = newSeq[Thread[DetectOctaveArg]](workerCount)
    for w in 0 ..< workerCount:
      createThread(workers[w], detectOctaveWorker, DetectOctaveArg(
        dogPyramid: dogPtr,
        gaussianPyramid: gaussPtr,
        sigmasPerOctave: sigmasPtr,
        config: config,
        contrastThreshold: contrastThreshold,
        startOctave: w * octaveCount div workerCount,
        endOctave: (w + 1) * octaveCount div workerCount,
        results: resultsPtr,
      ))
    joinThreads(workers)
    for octaveIdx in 0 ..< octaveCount:
      result.add results[octaveIdx]

  if config.maxKeypoints.isSome and result.len > config.maxKeypoints.get:
    result.sort(proc(a, b: Keypoint): int = cmp(b.response, a.response))
    result.setLen(config.maxKeypoints.get)
