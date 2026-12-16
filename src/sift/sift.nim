## High-level SIFT API.
##
## Integrates preprocessing, scale space, keypoint detection, orientation,
## descriptors and matching behind a single `SIFT` object, mirroring
## `sift/sift.py` in the reference project.

import std/cpuinfo

import ./core
import ./config
import ./preprocessing
import ./gaussian
import ./dog
import ./keypoints
import ./orientation
import ./descriptors
import ./matching

type
  SIFT* = ref object
    ## SIFT detector/descriptor with an internal pyramid cache.
    ##
    ## `detect` followed by `compute` on the same image reuses the scale-space
    ## pyramid; `detectAndCompute` always starts fresh.
    config*: SIFTConfig
    gaussianPyramidCache: seq[seq[GrayImage]]
    preprocessedCache: GrayImage
    hasPyramidCache: bool

proc initSIFT*(config = newSIFTConfig()): SIFT =
  ## Create a detector.  The configuration is validated here.
  config.validate()
  SIFT(config: config, hasPyramidCache: false)

proc withConfig*(sift: SIFT, config: SIFTConfig): SIFT =
  ## New detector with a different configuration.
  initSIFT(config)

proc detect*(sift: SIFT, image: GrayImage): seq[Keypoint] =
  ## Detect keypoints and assign orientations.
  let preprocessed = preprocess(
    image, sift.config.normalizeInput, sift.config.denoiseSigma)
  let stats = computeImageStats(preprocessed)

  let (gaussianPyramid, sigmasPerOctave) =
    buildGaussianPyramid(preprocessed, sift.config)
  let dogPyramid = buildDogPyramid(gaussianPyramid)

  var keypoints = detectKeypoints(
    dogPyramid, gaussianPyramid, sigmasPerOctave, sift.config, stats.stdDev)
  keypoints = assignOrientations(keypoints, gaussianPyramid, sift.config)

  sift.gaussianPyramidCache = gaussianPyramid
  sift.preprocessedCache = preprocessed
  sift.hasPyramidCache = true

  keypoints

proc detect*(
  sift: SIFT,
  samples: openArray[float64], height, width, channels: int,
): seq[Keypoint] =
  ## Detect on an interleaved RGB/RGBA/gray sample buffer.
  sift.detect(toGrayscale(samples, height, width, channels))

proc detect*(
  sift: SIFT,
  samples: openArray[uint8], height, width, channels: int,
): seq[Keypoint] =
  ## Detect on an 8-bit interleaved sample buffer.
  sift.detect(toGrayscale(samples, height, width, channels))

proc compute*(
  sift: SIFT,
  image: GrayImage,
  keypoints: seq[Keypoint],
): DescriptorSet =
  ## Descriptors for the given keypoints.
  ##
  ## Uses the cached pyramid when `detect` was called first, otherwise builds
  ## one from `image`.
  if keypoints.len == 0:
    return @[]

  var gaussianPyramid: seq[seq[GrayImage]]
  if sift.hasPyramidCache:
    gaussianPyramid = sift.gaussianPyramidCache
  else:
    let preprocessed = preprocess(
      image, sift.config.normalizeInput, sift.config.denoiseSigma)
    gaussianPyramid = buildGaussianPyramid(preprocessed, sift.config).pyramid

  computeDescriptors(keypoints, gaussianPyramid, sift.config)

proc detectAndCompute*(
  sift: SIFT,
  image: GrayImage,
  threaded = false,
): tuple[keypoints: seq[Keypoint], descriptors: DescriptorSet] =
  ## Full pipeline in one call. With `threaded = true` the Gaussian blur
  ## passes, gradient computation and octave keypoint detection use worker
  ## threads (GCD on Apple platforms, octave threads are portable).
  let threads = if threaded: countProcessors() else: 1
  let preprocessed = preprocess(
    image, sift.config.normalizeInput, sift.config.denoiseSigma)
  let stats = computeImageStats(preprocessed)

  let (gaussianPyramid, sigmasPerOctave) =
    buildGaussianPyramid(preprocessed, sift.config, threaded = threaded)
  let dogPyramid = buildDogPyramid(gaussianPyramid)

  var keypoints = detectKeypoints(
    dogPyramid, gaussianPyramid, sigmasPerOctave, sift.config, stats.stdDev,
    threads)
  var gradientCache = initGradientCache(gaussianPyramid, threads)
  keypoints = assignOrientations(keypoints, gaussianPyramid, sift.config,
      gradientCache)

  let descriptors = computeDescriptors(keypoints, gaussianPyramid,
      sift.config, gradientCache)

  sift.gaussianPyramidCache = @[]
  sift.hasPyramidCache = false

  (keypoints, descriptors)

proc detectAndCompute*(
  sift: SIFT,
  samples: openArray[float64], height, width, channels: int,
  threaded = false,
): tuple[keypoints: seq[Keypoint], descriptors: DescriptorSet] =
  ## Full pipeline on an interleaved RGB/RGBA/gray sample buffer.
  sift.detectAndCompute(toGrayscale(samples, height, width, channels), threaded)

proc detectAndCompute*(
  sift: SIFT,
  samples: openArray[uint8], height, width, channels: int,
  threaded = false,
): tuple[keypoints: seq[Keypoint], descriptors: DescriptorSet] =
  ## Full pipeline on an 8-bit interleaved sample buffer.
  sift.detectAndCompute(toGrayscale(samples, height, width, channels), threaded)

proc match*(
  sift: SIFT,
  descriptors1, descriptors2: DescriptorSet,
  ratioThreshold = 0.75,
  crossCheck = false,
): seq[Match] =
  ## Match two descriptor sets with Lowe's ratio test.
  matchDescriptors(descriptors1, descriptors2, ratioThreshold, crossCheck)

proc matchImages*(
  sift: SIFT,
  image1, image2: GrayImage,
  ratioThreshold = 0.75,
  crossCheck = false,
): tuple[keypoints1: seq[Keypoint], keypoints2: seq[Keypoint], matches: seq[Match]] =
  ## Detect, describe and match two images in one call.
  let (keypoints1, descriptors1) = sift.detectAndCompute(image1)
  let (keypoints2, descriptors2) = sift.detectAndCompute(image2)
  let matches = sift.match(descriptors1, descriptors2, ratioThreshold, crossCheck)
  (keypoints1, keypoints2, matches)

proc getMatchedPoints*(
  sift: SIFT,
  keypoints1, keypoints2: seq[Keypoint],
  matches: seq[Match],
): tuple[points1, points2: seq[tuple[x, y: float64]]] =
  ## Matched coordinates, ready for a homography or similar estimator.
  discard sift
  result.points1 = @[]
  result.points2 = @[]
  for m in matches:
    result.points1.add (keypoints1[m.queryIdx].x, keypoints1[m.queryIdx].y)
    result.points2.add (keypoints2[m.trainIdx].x, keypoints2[m.trainIdx].y)

proc `$`*(sift: SIFT): string =
  ## Short description, like `SIFT.__repr__`.
  "SIFT(sigmaInitial=" & $sift.config.sigmaInitial &
    ", scalesPerOctave=" & $sift.config.scalesPerOctave & ")"
