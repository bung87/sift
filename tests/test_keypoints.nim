## Keypoint detection and localization tests.
##
## The Python project does not have a dedicated `test_keypoints.py`; these
## tests cover the same behaviour (extrema, sub-pixel refinement, contrast and
## edge rejection) that `tests/test_sift.py` exercises indirectly.

import std/[unittest, options]
import sift
import ./testutils

proc quadraticDog(): seq[GrayImage] =
  ## Smooth 3D quadratic with a maximum at (scale 1, y 2, x 2).
  for s in 0 .. 2:
    var image = initGrayImage(5, 5)
    for y in 0 .. 4:
      for x in 0 .. 4:
        let dx = float64(x - 2)
        let dy = float64(y - 2)
        let ds = float64(s - 1)
        image[y, x] = 1.0 - dx * dx - dy * dy - 0.5 * ds * ds
    result.add image

proc ridgeDog(): seq[GrayImage] =
  ## Strongly anisotropic peak: a valid maximum but edge-like.
  for s in 0 .. 2:
    var image = initGrayImage(5, 5)
    for y in 0 .. 4:
      for x in 0 .. 4:
        let dx = float64(x - 2)
        let dy = float64(y - 2)
        let ds = float64(s - 1)
        image[y, x] = 1.0 - 10.0 * dx * dx - 0.01 * dy * dy - 0.5 * ds * ds
    result.add image

suite "Extrema detection":
  test "finds a lone maximum":
    var middle = initGrayImage(5, 5)
    middle[2, 2] = 1.0
    let octave = @[initGrayImage(5, 5), middle, initGrayImage(5, 5)]
    let extrema = findExtremaLocations(octave, 1)
    check extrema.len == 1
    check extrema[0].y == 2
    check extrema[0].x == 2

  test "finds a lone minimum":
    var middle = initGrayImage(5, 5)
    middle[3, 3] = -1.0
    let octave = @[initGrayImage(5, 5), middle, initGrayImage(5, 5)]
    let extrema = findExtremaLocations(octave, 1)
    check extrema.len == 1
    check extrema[0].y == 3
    check extrema[0].x == 3

  test "ignores flat regions":
    let flat = initGrayImage(5, 5)
    let octave = @[flat, flat, flat]
    check findExtremaLocations(octave, 1).len == 0

suite "Localization":
  test "converges to the exact quadratic peak":
    let localized = localizeKeypoint(
      quadraticDog(), 1, 2, 2, contrastThreshold = 0.01, edgeThreshold = 10.0)
    check localized.isSome
    let kp = localized.get
    check abs(kp.x - 2.0) < 1e-9
    check abs(kp.y - 2.0) < 1e-9
    check abs(kp.scale - 1.0) < 1e-9
    check abs(kp.response - 1.0) < 1e-9

  test "rejects low-contrast candidates":
    let localized = localizeKeypoint(
      quadraticDog(), 1, 2, 2, contrastThreshold = 2.0, edgeThreshold = 10.0)
    check localized.isNone

  test "rejects edge-like candidates":
    let localized = localizeKeypoint(
      ridgeDog(), 1, 2, 2, contrastThreshold = 0.01, edgeThreshold = 10.0)
    check localized.isNone

  test "rejects candidates on the border":
    check localizeKeypoint(
      quadraticDog(), 1, 0, 2, 0.01, 10.0).isNone

suite "Edge response":
  test "accepts a symmetric blob":
    var blob = initGrayImage(3, 3)
    blob[1, 1] = 1.0
    check checkEdgeResponse(@[blob], 0, 1, 1, 10.0)

  test "rejects a straight edge":
    var edge = initGrayImage(3, 3)
    edge[1, 0] = 1.0
    edge[1, 2] = 1.0
    check not checkEdgeResponse(@[edge], 0, 1, 1, 10.0)

  test "stricter edge thresholds reject more":
    # Curvature ratio is 4: accepted with r=10, rejected with r=1.
    var blob = initGrayImage(3, 3)
    blob[1, 1] = 1.0
    check checkEdgeResponse(@[blob], 0, 1, 1, 10.0)
    check not checkEdgeResponse(@[blob], 0, 1, 1, 1.0)

suite "End-to-end detection":
  let image = blobImage(96)
  let config = newSIFTConfig()
  let preprocessed = preprocess(image)
  let stats = computeImageStats(preprocessed)
  let (pyramid, sigmas) = buildGaussianPyramid(preprocessed, config)
  let dog = buildDogPyramid(pyramid)
  let detected = detectKeypoints(dog, pyramid, sigmas, config, stats.stdDev)

  test "finds keypoints in the blob image":
    check detected.len > 0

  test "keypoints lie inside the image with valid parameters":
    for kp in detected:
      check kp.x >= 0.0 and kp.x < float64(image.w)
      check kp.y >= 0.0 and kp.y < float64(image.h)
      check kp.scale > 0.0
      check kp.response > 0.0
      check kp.orientation == 0.0

  test "orientation assignment keeps every keypoint in range":
    let oriented = assignOrientations(detected, pyramid, config)
    check oriented.len > 0
    for kp in oriented:
      check kp.orientation >= 0.0
      check kp.orientation < TwoPi
      check kp.x >= 0.0 and kp.x < float64(image.w)
      check kp.y >= 0.0 and kp.y < float64(image.h)

  test "maxKeypoints keeps the strongest responses":
    var limitedConfig = config
    limitedConfig.maxKeypoints = some(3)
    let limited = detectKeypoints(
      dog, pyramid, sigmas, limitedConfig, stats.stdDev)
    check limited.len <= 3
    for i in 0 ..< limited.len - 1:
      check limited[i].response >= limited[i + 1].response

  test "a higher contrast threshold does not increase the count":
    var strictConfig = config
    strictConfig.contrastThreshold = 0.3
    let strict = detectKeypoints(dog, pyramid, sigmas, strictConfig, stats.stdDev)
    check strict.len <= detected.len

  test "detectKeypointsInOctave matches the per-octave pass":
    var perOctave: seq[Keypoint] = @[]
    for octaveIdx in 0 ..< dog.len:
      perOctave.add detectKeypointsInOctave(
        dog[octaveIdx], pyramid[octaveIdx], octaveIdx,
        sigmas[octaveIdx], config, config.contrastThreshold)
    check perOctave.len == detected.len
