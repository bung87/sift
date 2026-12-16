## Gaussian scale-space pyramid.
##
## `L(x, y, σ) = G(x, y, σ) * I(x, y)`
##
## Each octave samples `scalesPerOctave + 3` blur levels so that DoG extrema
## detection has neighbours above and below.  Levels are produced
## incrementally: blurring from σ_a to σ_b only needs
## `sqrt(σ_b² - σ_a²)` because Gaussians are closed under convolution.

import std/math
import ./core
import ./config
import ./filtering
import ./preprocessing

export filtering

proc gaussianBlur*(image: GrayImage, sigma: float64, threaded = false): GrayImage =
  ## Gaussian blur used throughout the scale space.
  if sigma < 0.01:
    return image.clone()
  gaussianFilter(image, sigma, threaded)

proc computeSigmaDiff*(targetSigma, currentSigma: float64): float64 =
  ## `sqrt(target² - current²)`, or zero when no extra blur is needed.
  if targetSigma <= currentSigma:
    return 0.0
  sqrt(targetSigma * targetSigma - currentSigma * currentSigma)

proc computeScaleSigmas*(sigmaInitial: float64, scalesPerOctave: int): seq[float64] =
  ## Sigma values sampled within one octave.
  ##
  ## `σ_s = σ_0 * k^s`, `k = 2^(1 / scalesPerOctave)`, for `s = 0 .. S + 2`.
  let k = pow(2.0, 1.0 / float64(scalesPerOctave))
  let numScales = scalesPerOctave + 3

  result = newSeq[float64](numScales)
  result[0] = sigmaInitial
  for i in 1 ..< numScales:
    result[i] = sigmaInitial * pow(k, float64(i))

proc buildGaussianOctave*(
  image: GrayImage,
  sigmas: openArray[float64],
  sigmaBase: float64,
  threaded = false,
): seq[GrayImage] =
  ## Build one octave by blurring the previous level incrementally.
  result = @[image]
  var currentSigma = sigmaBase

  for i in 1 ..< sigmas.len:
    let targetSigma = sigmas[i]
    let sigmaDiff = computeSigmaDiff(targetSigma, currentSigma)
    if sigmaDiff > 0.0:
      result.add gaussianBlur(result[^1], sigmaDiff, threaded)
    else:
      result.add result[^1].clone()
    currentSigma = targetSigma

proc buildGaussianPyramid*(
  image: GrayImage,
  config: SIFTConfig,
  threaded = false,
): tuple[pyramid: seq[seq[GrayImage]], sigmasPerOctave: seq[seq[float64]]] =
  ## Build the complete Gaussian pyramid.
  ##
  ## Octave 0 may be at double resolution (`upscaleFirstOctave`), in which
  ## case its assumed input blur is halved.  Subsequent octaves are obtained
  ## by down-sampling the level two steps before the end of the previous
  ## octave, which carries exactly `2 * sigmaInitial` of blur.
  let numOctaves = config.computeNumOctaves(image.h, image.w)
  let scaleSigmas = computeScaleSigmas(config.sigmaInitial, config.scalesPerOctave)

  var pyramid: seq[seq[GrayImage]] = @[]
  var sigmasPerOctave: seq[seq[float64]] = @[]

  var baseImage: GrayImage
  var assumedSigma: float64
  if config.upscaleFirstOctave:
    baseImage = upscaleImage(image, factor = 2)
    assumedSigma = config.sigmaMin / 2.0
  else:
    baseImage = image.clone()
    assumedSigma = config.sigmaMin

  # Initial blur to reach sigmaInitial.
  let initialDiff = computeSigmaDiff(config.sigmaInitial, assumedSigma)
  if initialDiff > 0.0:
    baseImage = gaussianBlur(baseImage, initialDiff, threaded)

  for octaveIdx in 0 ..< numOctaves:
    var octaveBase: GrayImage
    if octaveIdx == 0:
      octaveBase = baseImage
    else:
      let prevOctave = pyramid[octaveIdx - 1]
      octaveBase = downscaleImage(prevOctave[^3], factor = 2)

    let octaveImages = buildGaussianOctave(
      octaveBase, scaleSigmas, sigmaBase = config.sigmaInitial, threaded = threaded)
    pyramid.add octaveImages
    sigmasPerOctave.add scaleSigmas

  (pyramid, sigmasPerOctave)

proc getScaleAtOctave*(
  octaveIdx: int,
  scaleIdx: int,
  sigmas: openArray[float64],
  upscaleFirstOctave: bool,
): float64 =
  ## Absolute sigma in original-image coordinates.
  ##
  ## With an upscaled first octave, octave 0 is at 2x resolution, octave 1 at
  ## 1x, octave 2 at 0.5x, and so on.
  let sigmaInOctave = sigmas[scaleIdx]
  if upscaleFirstOctave:
    sigmaInOctave * pow(2.0, float64(octaveIdx - 1))
  else:
    sigmaInOctave * pow(2.0, float64(octaveIdx))
