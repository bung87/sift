## Separable Gaussian filtering.
##
## `scipy.ndimage.gaussian_filter` is the only SciPy function the SIFT
## pipeline depends on, so it is reimplemented here with the same conventions:
##
## * kernel radius `int(truncate * sigma + 0.5)` with `truncate = 4.0`
## * weights `exp(-0.5 * (x / sigma)^2)`, normalized to sum to one
## * `mode='reflect'` boundary handling: `d c b a | a b c d | d c b a`
##
## Matching these details is what keeps the Nim pyramid numerically close to
## the Python one.

import std/math
import ./core

func reflectIndex*(index, length: int): int =
  ## Half-sample symmetric ("reflect") index mapping used by SciPy.
  if length <= 1:
    return 0
  result = index
  while result < 0 or result >= length:
    if result < 0:
      result = -result - 1
    else:
      result = 2 * length - result - 1

proc gaussianKernel1d*(sigma: float64, size: int = 0): seq[float64] =
  ## Create a normalized 1D Gaussian kernel.
  ##
  ## When `size` is 0 the kernel spans `ceil(6 * sigma)` samples (99.7% of the
  ## distribution) and is forced to an odd length.
  if sigma <= 0.0:
    return @[1.0]

  var n = size
  if n <= 0:
    n = int(ceil(sigma * 6.0))
    if n mod 2 == 0:
      inc n
  if n < 3:
    n = 3

  result = newSeq[float64](n)
  let mid = float64(n - 1) / 2.0
  var total = 0.0
  for i in 0 ..< n:
    let x = float64(i) - mid
    result[i] = exp(-(x * x) / (2.0 * sigma * sigma))
    total += result[i]
  for i in 0 ..< n:
    result[i] /= total

proc gaussianFilter*(image: GrayImage, sigma: float64): GrayImage =
  ## Gaussian blur with separable 1D convolutions and reflect boundaries.
  ##
  ## `O(H * W * K)` instead of `O(H * W * K^2)` for a full 2D convolution.
  if sigma < 0.01:
    return image.clone()

  # SciPy default: truncate = 4.0
  let radius = int(4.0 * sigma + 0.5)
  if radius == 0:
    return image.clone()

  let kernelLen = 2 * radius + 1
  var kernel = newSeq[float64](kernelLen)
  var total = 0.0
  for i in 0 ..< kernelLen:
    let x = float64(i - radius)
    kernel[i] = exp(-0.5 * (x / sigma) * (x / sigma))
    total += kernel[i]
  for i in 0 ..< kernelLen:
    kernel[i] /= total

  var tmp = initGrayImage(image.h, image.w)
  for y in 0 ..< image.h:
    for x in 0 ..< image.w:
      var acc = 0.0
      for k in -radius .. radius:
        acc += kernel[k + radius] * image[y, reflectIndex(x + k, image.w)]
      tmp[y, x] = acc

  result = initGrayImage(image.h, image.w)
  for y in 0 ..< image.h:
    for x in 0 ..< image.w:
      var acc = 0.0
      for k in -radius .. radius:
        acc += kernel[k + radius] * tmp[reflectIndex(y + k, image.h), x]
      result[y, x] = acc
