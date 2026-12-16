## GrayImage preprocessing for SIFT.
##
## The pipeline is intentionally identical to `sift/preprocessing.py`:
##   1. grayscale conversion using Rec. 709 luminosity weights
##   2. normalization to [0, 1] by inspecting the value range
##   3. optional denoising blur
##
## The scale-space blur is *not* preprocessing; it lives in `gaussian.nim`.

import std/[math, options]
import ./core
import ./filtering

const
  redWeight* = 0.2126
  greenWeight* = 0.7152
  blueWeight* = 0.0722

proc toGrayscale*(image: GrayImage): GrayImage =
  ## Images are already stored as float64 grayscale.
  image.clone()

proc toGrayscale*(samples: openArray[float64], height, width, channels: int): GrayImage =
  ## Convert an interleaved RGB/RGBA/gray buffer to grayscale.
  doAssert channels in {1, 3, 4}, "channels must be 1, 3 or 4"
  doAssert samples.len == height * width * channels,
    "pixel buffer length does not match dimensions"

  result = initGrayImage(height, width)
  case channels
  of 1:
    for i in 0 ..< height * width:
      result.data[i] = samples[i]
  of 3, 4:
    for i in 0 ..< height * width:
      let base = i * channels
      result.data[i] = redWeight * samples[base] +
                       greenWeight * samples[base + 1] +
                       blueWeight * samples[base + 2]
  else:
    discard

proc toGrayscale*(samples: openArray[uint8], height, width, channels: int): GrayImage =
  ## Same as above for 8-bit buffers; values are *not* rescaled, so run
  ## `normalize`/`preprocess` afterwards just like with the Python version.
  doAssert channels in {1, 3, 4}, "channels must be 1, 3 or 4"
  doAssert samples.len == height * width * channels,
    "pixel buffer length does not match dimensions"

  result = initGrayImage(height, width)
  case channels
  of 1:
    for i in 0 ..< height * width:
      result.data[i] = float64(samples[i])
  of 3, 4:
    for i in 0 ..< height * width:
      let base = i * channels
      result.data[i] = redWeight * float64(samples[base]) +
                       greenWeight * float64(samples[base + 1]) +
                       blueWeight * float64(samples[base + 2])
  else:
    discard

proc normalize*(image: GrayImage): GrayImage =
  ## Scale values to [0, 1] based on the observed maximum.
  ##
  ## Handles uint8-like [0, 255], uint16-like [0, 65535], already-normalized
  ## floats and arbitrary positive ranges.
  var maxVal = -Inf
  for v in image.data:
    if v > maxVal: maxVal = v

  if maxVal <= 0.0:
    result = initGrayImage(image.h, image.w)
    return

  var scale = 1.0
  if maxVal <= 1.0:
    scale = 1.0
  elif maxVal <= 255.0:
    scale = 1.0 / 255.0
  elif maxVal <= 65535.0:
    scale = 1.0 / 65535.0
  else:
    scale = 1.0 / maxVal

  result = initGrayImage(image.h, image.w)
  for i in 0 ..< image.data.len:
    result.data[i] = image.data[i] * scale

proc denoise*(image: GrayImage, sigma: float64): GrayImage =
  ## Optional Gaussian pre-blur for noisy inputs.
  if sigma <= 0.0:
    return image.clone()
  gaussianFilter(image, sigma)

proc preprocess*(
  image: GrayImage,
  normalizeInput = true,
  denoiseSigma = none(float64),
): GrayImage =
  ## Complete preprocessing pipeline for SIFT.
  result = toGrayscale(image)
  if normalizeInput:
    result = normalize(result)
  if denoiseSigma.isSome and denoiseSigma.get > 0.0:
    result = denoise(result, denoiseSigma.get)

proc preprocess*(
  samples: openArray[float64],
  height, width, channels: int,
  normalizeInput = true,
  denoiseSigma = none(float64),
): GrayImage =
  ## Preprocess an interleaved RGB/RGBA/gray buffer directly.
  preprocess(toGrayscale(samples, height, width, channels), normalizeInput, denoiseSigma)

proc preprocess*(
  samples: openArray[uint8],
  height, width, channels: int,
  normalizeInput = true,
  denoiseSigma = none(float64),
): GrayImage =
  ## Preprocess an 8-bit interleaved buffer directly.
  preprocess(toGrayscale(samples, height, width, channels), normalizeInput, denoiseSigma)

type
  ImageStats* = object
    ## First-order statistics used for adaptive thresholding.
    mean*: float64
    stdDev*: float64
    minVal*: float64
    maxVal*: float64

proc computeImageStats*(image: GrayImage): ImageStats =
  let (lo, hi) = image.minMax()
  ImageStats(
    mean: image.mean,
    stdDev: image.stdDev,
    minVal: lo,
    maxVal: hi,
  )

proc upscaleImage*(image: GrayImage, factor: int = 2): GrayImage =
  ## Bilinear upscale compatible with `scipy.ndimage.zoom(..., order=1)`.
  ##
  ## SciPy's non-grid mode aligns the image corners: output index `i` maps to
  ## input `i * (n - 1) / (m - 1)`, where `n` and `m` are the input and output
  ## sizes.  (Note that this is *not* a pixel-centre mapping.)
  doAssert factor >= 1, "upscale factor must be at least 1"

  let outH = int(roundHalfEven(float64(image.h * factor)))
  let outW = int(roundHalfEven(float64(image.w * factor)))
  result = initGrayImage(outH, outW)

  let yScale = if outH > 1: float64(image.h - 1) / float64(outH - 1) else: 0.0
  let xScale = if outW > 1: float64(image.w - 1) / float64(outW - 1) else: 0.0

  for oy in 0 ..< outH:
    let sy = float64(oy) * yScale
    let y0 = int(floor(sy))
    let fy = sy - float64(y0)
    for ox in 0 ..< outW:
      let sx = float64(ox) * xScale
      let x0 = int(floor(sx))
      let fx = sx - float64(x0)

      var value = 0.0
      for dy in 0 .. 1:
        let yy = y0 + dy
        if yy < 0 or yy >= image.h: continue
        let wy = if dy == 0: 1.0 - fy else: fy
        for dx in 0 .. 1:
          let xx = x0 + dx
          if xx < 0 or xx >= image.w: continue
          let wx = if dx == 0: 1.0 - fx else: fx
          value += wy * wx * image[yy, xx]
      result[oy, ox] = value

proc downscaleImage*(image: GrayImage, factor: int = 2): GrayImage =
  ## Sub-sample an image (`image[::factor, ::factor]`).
  doAssert factor >= 1, "downscale factor must be at least 1"
  let outH = (image.h + factor - 1) div factor
  let outW = (image.w + factor - 1) div factor
  result = initGrayImage(outH, outW)
  for y in 0 ..< outH:
    let sy = y * factor
    for x in 0 ..< outW:
      result[y, x] = image[sy, x * factor]
