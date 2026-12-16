## Port of `tests/test_sift.py`.

import std/[unittest, math, options, random, strutils]
import sift
import ./testutils

suite "SIFT detector":
  test "default initialization":
    let detector = initSIFT()
    check detector.config.sigmaInitial == 1.6
    check detector.config.descriptorSize == 128

  test "custom configuration":
    let detector = initSIFT(newSIFTConfig(contrastThreshold = 0.05))
    check detector.config.contrastThreshold == 0.05

  test "detect keypoints":
    let detector = initSIFT()
    let image = blobImage(128)
    let keypoints = detector.detect(image)

    check keypoints.len >= 0
    for kp in keypoints:
      check kp.x >= 0.0 and kp.x < float64(image.w)
      check kp.y >= 0.0 and kp.y < float64(image.h)
      check kp.scale > 0.0
      check kp.orientation >= 0.0 and kp.orientation < TwoPi

  test "compute descriptors after detect":
    let detector = initSIFT()
    let image = blobImage(128)
    let keypoints = detector.detect(image)
    let descriptors = detector.compute(image, keypoints)

    check descriptors.len == keypoints.len
    for descriptor in descriptors:
      check descriptor.len == detector.config.descriptorSize
      var norm = 0.0
      for value in descriptor: norm += value * value
      norm = sqrt(norm)
      check norm >= 0.9 and norm <= 1.1

  test "detectAndCompute":
    let detector = initSIFT()
    let image = blobImage(128)
    let (keypoints, descriptors) = detector.detectAndCompute(image)
    check descriptors.len == keypoints.len

  test "uniform image produces no keypoints":
    let detector = initSIFT()
    var image = initGrayImage(100, 100)
    image.fill(0.5)
    let (keypoints, descriptors) = detector.detectAndCompute(image)
    check keypoints.len == 0
    check descriptors.len == 0

  test "RGB image buffer":
    let detector = initSIFT()
    let gray = blobImage(64)
    let rgb = rgbFromGray(gray)
    let (keypoints, _) = detector.detectAndCompute(rgb, gray.h, gray.w, 3)
    check keypoints.len >= 0
    for kp in keypoints:
      check kp.x >= 0.0 and kp.x < float64(gray.w)
      check kp.y >= 0.0 and kp.y < float64(gray.h)

  test "8-bit RGB buffer":
    let detector = initSIFT()
    let gray = blobImage(64)
    var rgb = newSeq[uint8](gray.w * gray.h * 3)
    for i in 0 ..< gray.data.len:
      let v = uint8(clampf(gray.data[i], 0.0, 1.0) * 255.0)
      rgb[i * 3] = v
      rgb[i * 3 + 1] = v
      rgb[i * 3 + 2] = v
    let (keypoints, _) = detector.detectAndCompute(rgb, gray.h, gray.w, 3)
    check keypoints.len >= 0

  test "maxKeypoints limit":
    # The cap is applied when candidates are detected; assigning orientations
    # can still duplicate a keypoint (one per dominant direction), exactly as
    # in the reference implementation.  So check unique positions.
    let detector = initSIFT(newSIFTConfig(maxKeypoints = some(10)))
    let image = blobImage(256)
    let keypoints = detector.detect(image)
    var positions: seq[tuple[x, y, octave: float64]] = @[]
    for kp in keypoints:
      let position = (kp.x, kp.y, float64(kp.octave))
      if position notin positions:
        positions.add position
    check positions.len <= 10

  test "withConfig creates an independent detector":
    let detector = initSIFT()
    let modified = detector.withConfig(newSIFTConfig(contrastThreshold = 0.1))
    check detector.config.contrastThreshold == 0.03
    check modified.config.contrastThreshold == 0.1

suite "SIFT matching":
  test "matching an image with itself":
    let detector = initSIFT()
    let image = blobImage(128)
    let (keypoints, descriptors) = detector.detectAndCompute(image)
    if keypoints.len > 1:
      let matches = detector.match(descriptors, descriptors)
      check matches.len > 0
      for match in matches:
        check match.queryIdx == match.trainIdx or match.distance < 0.01

  test "matching similar images":
    let detector = initSIFT()
    let image1 = blobImage(128)
    var image2 = image1.clone()
    var rng = initRand(21)
    for i in 0 ..< image2.data.len:
      image2.data[i] = clampf(image2.data[i] + (rng.rand(1.0) - 0.5) * 0.05, 0.0, 1.0)

    let (keypoints1, descriptors1) = detector.detectAndCompute(image1)
    let (keypoints2, descriptors2) = detector.detectAndCompute(image2)
    if keypoints1.len > 0 and keypoints2.len > 0:
      let matches = detector.match(descriptors1, descriptors2)
      check matches.len >= 0

  test "ratio threshold affects the match count":
    let detector = initSIFT()
    let image = blobImage(128)
    let (_, descriptors1) = detector.detectAndCompute(image)
    let (_, descriptors2) = detector.detectAndCompute(image)
    let loose = detector.match(descriptors1, descriptors2, ratioThreshold = 0.9)
    let strict = detector.match(descriptors1, descriptors2, ratioThreshold = 0.5)
    check strict.len <= loose.len

  test "cross-check keeps a subset":
    let detector = initSIFT()
    let image = blobImage(128)
    let (_, descriptors) = detector.detectAndCompute(image)
    let plain = detector.match(descriptors, descriptors)
    let checked = detector.match(descriptors, descriptors, crossCheck = true)
    check checked.len <= plain.len

  test "matchImages pipeline":
    let detector = initSIFT()
    let image1 = blobImage(128)
    let image2 = image1.clone()
    let (keypoints1, keypoints2, matches) = detector.matchImages(image1, image2)
    check keypoints1.len == keypoints2.len
    check matches.len >= 0

  test "getMatchedPoints":
    let detector = initSIFT()
    let image = blobImage(128)
    let (keypoints, descriptors) = detector.detectAndCompute(image)
    let matches = detector.match(descriptors, descriptors)
    let (points1, points2) = detector.getMatchedPoints(keypoints, keypoints, matches)
    check points1.len == matches.len
    check points2.len == matches.len

  test "string representation":
    let detector = initSIFT()
    check ($detector).startsWith("SIFT(")

suite "SIFT presets":
  test "realtime preset produces results":
    let (keypoints, _) = initSIFT(forRealtime()).detectAndCompute(blobImage(128))
    check keypoints.len >= 0

  test "small objects preset produces results":
    let (keypoints, _) = initSIFT(forSmallObjects()).detectAndCompute(blobImage(128))
    check keypoints.len >= 0

  test "noisy preset produces results":
    let (keypoints, _) = initSIFT(forNoisyImages()).detectAndCompute(blobImage(128))
    check keypoints.len >= 0

  test "high precision preset produces results":
    let (keypoints, _) = initSIFT(forHighPrecision()).detectAndCompute(blobImage(128))
    check keypoints.len >= 0
