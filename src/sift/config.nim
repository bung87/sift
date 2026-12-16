## SIFT configuration and result types.
##
## Mirrors `sift/config.py`: every algorithm parameter is configurable and
## presets bundle the trade-offs used in the reference project.

import std/[math, options]
import ./core

type
  SIFTConfig* = object
    ## All tunable SIFT parameters.
    ##
    ## Scale space:
    ##   sigmaInitial      base Gaussian sigma (1.6 in Lowe's paper)
    ##   sigmaMin          assumed blur already present in the input
    ##   numOctaves        `none` lets the pyramid size be derived from the image
    ##   scalesPerOctave   samples per octave (3 is Lowe's recommendation)
    ##
    ## Keypoint filtering:
    ##   contrastThreshold minimum |D(x)| (0.03)
    ##   edgeThreshold     maximum principal-curvature ratio (10.0)
    ##   adaptiveContrast  scale the contrast threshold by image statistics
    ##   maxKeypoints      keep only the strongest N keypoints
    ##
    ## Descriptor:
    ##   descriptorWindowSize    sampled patch size (16)
    ##   descriptorNumBins       orientation bins per cell (8)
    ##   descriptorGridSize      cells per side (4 -> 4x4)
    ##   descriptorClipThreshold normalization clip (0.2)
    ##
    ## Orientation:
    ##   orientationBins      36 bins = 10 degrees each
    ##   orientationPeakRatio secondary peak threshold (0.8)
    ##
    ## Preprocessing:
    ##   normalizeInput   scale pixel values to [0, 1]
    ##   denoiseSigma     optional pre-blur for noisy inputs
    ##
    ## Performance:
    ##   upscaleFirstOctave double the image before building the pyramid
    sigmaInitial*: float64
    sigmaMin*: float64
    numOctaves*: Option[int]
    scalesPerOctave*: int
    contrastThreshold*: float64
    edgeThreshold*: float64
    adaptiveContrast*: bool
    maxKeypoints*: Option[int]
    descriptorWindowSize*: int
    descriptorNumBins*: int
    descriptorGridSize*: int
    descriptorClipThreshold*: float64
    orientationBins*: int
    orientationPeakRatio*: float64
    normalizeInput*: bool
    denoiseSigma*: Option[float64]
    upscaleFirstOctave*: bool

  Keypoint* = object
    ## A detected SIFT keypoint.
    ##
    ## `x`/`y` are in the original image, `scale` is the absolute sigma and
    ## `orientation` is the dominant gradient direction in radians [0, 2π).
    x*: float64
    y*: float64
    octave*: int
    scale*: float64
    orientation*: float64
    response*: float64

  Match* = object
    ## A descriptor match between two images.
    queryIdx*: int
    trainIdx*: int
    distance*: float64

proc validate*(config: SIFTConfig) =
  ## Validate all parameters, raising `ValueError` like the Python version.
  if config.sigmaInitial <= 0:
    raise newException(ValueError, "sigmaInitial must be positive")
  if config.sigmaMin < 0:
    raise newException(ValueError, "sigmaMin must be non-negative")
  if config.numOctaves.isSome and config.numOctaves.get < 1:
    raise newException(ValueError, "numOctaves must be at least 1")
  if config.scalesPerOctave < 1:
    raise newException(ValueError, "scalesPerOctave must be at least 1")
  if config.contrastThreshold < 0:
    raise newException(ValueError, "contrastThreshold must be non-negative")
  if config.edgeThreshold <= 0:
    raise newException(ValueError, "edgeThreshold must be positive")
  if config.maxKeypoints.isSome and config.maxKeypoints.get < 1:
    raise newException(ValueError, "maxKeypoints must be at least 1")
  if config.descriptorWindowSize < 4:
    raise newException(ValueError, "descriptorWindowSize must be at least 4")
  if config.descriptorNumBins < 1:
    raise newException(ValueError, "descriptorNumBins must be at least 1")
  if config.descriptorGridSize < 1:
    raise newException(ValueError, "descriptorGridSize must be at least 1")
  if not (0.0 < config.descriptorClipThreshold and config.descriptorClipThreshold < 1.0):
    raise newException(ValueError, "descriptorClipThreshold must be between 0 and 1")
  if config.orientationBins < 1:
    raise newException(ValueError, "orientationBins must be at least 1")
  if not (0.0 < config.orientationPeakRatio and config.orientationPeakRatio <= 1.0):
    raise newException(ValueError, "orientationPeakRatio must be between 0 and 1")
  if config.denoiseSigma.isSome and config.denoiseSigma.get <= 0:
    raise newException(ValueError, "denoiseSigma must be positive when specified")

proc newSIFTConfig*(
  sigmaInitial = 1.6,
  sigmaMin = 0.5,
  numOctaves = none(int),
  scalesPerOctave = 3,
  contrastThreshold = 0.03,
  edgeThreshold = 10.0,
  adaptiveContrast = false,
  maxKeypoints = none(int),
  descriptorWindowSize = 16,
  descriptorNumBins = 8,
  descriptorGridSize = 4,
  descriptorClipThreshold = 0.2,
  orientationBins = 36,
  orientationPeakRatio = 0.8,
  normalizeInput = true,
  denoiseSigma = none(float64),
  upscaleFirstOctave = true,
): SIFTConfig =
  ## Build a configuration with the reference implementation's defaults.
  result = SIFTConfig(
    sigmaInitial: sigmaInitial,
    sigmaMin: sigmaMin,
    numOctaves: numOctaves,
    scalesPerOctave: scalesPerOctave,
    contrastThreshold: contrastThreshold,
    edgeThreshold: edgeThreshold,
    adaptiveContrast: adaptiveContrast,
    maxKeypoints: maxKeypoints,
    descriptorWindowSize: descriptorWindowSize,
    descriptorNumBins: descriptorNumBins,
    descriptorGridSize: descriptorGridSize,
    descriptorClipThreshold: descriptorClipThreshold,
    orientationBins: orientationBins,
    orientationPeakRatio: orientationPeakRatio,
    normalizeInput: normalizeInput,
    denoiseSigma: denoiseSigma,
    upscaleFirstOctave: upscaleFirstOctave,
  )
  result.validate()

proc computeNumOctaves*(config: SIFTConfig, imageHeight, imageWidth: int): int =
  ## `floor(log2(min(width, height))) - 3`, ensuring the smallest octave is
  ## still at least 8x8 pixels.
  if config.numOctaves.isSome:
    return config.numOctaves.get

  var minDim = float64(min(imageHeight, imageWidth))
  if config.upscaleFirstOctave:
    minDim *= 2.0

  max(1, int(floor(log2(minDim))) - 3)

proc computeAdaptiveContrastThreshold*(config: SIFTConfig, imageStd: float64): float64 =
  ## Adjust the contrast threshold for low/high contrast images.
  ##
  ## Reference: a well-exposed natural image has std ~= 0.18.
  if not config.adaptiveContrast:
    return config.contrastThreshold

  const referenceStd = 0.18
  let adaptive = config.contrastThreshold * (imageStd / referenceStd)
  clampf(adaptive, 0.01, 0.1)

proc descriptorSize*(config: SIFTConfig): int =
  ## Total descriptor dimensionality (128 by default).
  config.descriptorGridSize * config.descriptorGridSize * config.descriptorNumBins

proc forRealtime*(): SIFTConfig =
  ## Faster, fewer keypoints.
  newSIFTConfig(
    scalesPerOctave = 2,
    maxKeypoints = some(500),
    contrastThreshold = 0.04,
    upscaleFirstOctave = false,
  )

proc forSmallObjects*(): SIFTConfig =
  ## More scales, finer sampling, upscaled first octave.
  newSIFTConfig(
    scalesPerOctave = 5,
    sigmaInitial = 1.2,
    upscaleFirstOctave = true,
    contrastThreshold = 0.02,
  )

proc forNoisyImages*(): SIFTConfig =
  ## Higher thresholds plus a pre-blur.
  newSIFTConfig(
    contrastThreshold = 0.05,
    sigmaInitial = 1.8,
    denoiseSigma = some(0.5),
    adaptiveContrast = true,
  )

proc forHighPrecision*(): SIFTConfig =
  ## More scales and stricter edge rejection.
  newSIFTConfig(
    scalesPerOctave = 4,
    edgeThreshold = 5.0,
    contrastThreshold = 0.02,
  )

proc pt*(kp: Keypoint): tuple[x, y: float64] =
  ## `(x, y)` convenience accessor.
  (kp.x, kp.y)

proc size*(kp: Keypoint): float64 =
  ## Keypoint diameter, matching `Keypoint.size` in the reference.
  kp.scale * 2.0
