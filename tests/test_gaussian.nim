## Port of `tests/test_gaussian.py`.

import std/[unittest, math]
import sift
import ./testutils

suite "Gaussian kernel":
  test "sums to one":
    for sigma in [0.5, 1.0, 2.0, 3.0]:
      let kernel = gaussianKernel1d(sigma)
      var total = 0.0
      for value in kernel: total += value
      check abs(total - 1.0) < 1e-6

  test "is symmetric":
    let kernel = gaussianKernel1d(2.0)
    for i in 0 ..< kernel.len:
      check approx(kernel[i], kernel[kernel.len - 1 - i], 1e-12)

  test "has an appropriate odd size":
    let sigma = 2.0
    let kernel = gaussianKernel1d(sigma)
    check kernel.len >= int(6.0 * sigma)
    check kernel.len mod 2 == 1

  test "reflect index mapping":
    check reflectIndex(-1, 5) == 0
    check reflectIndex(-2, 5) == 1
    check reflectIndex(5, 5) == 4
    check reflectIndex(6, 5) == 3
    check reflectIndex(2, 5) == 2

suite "Gaussian blur":
  test "preserves shape":
    let image = randomImage(100, seed = 10)
    check gaussianBlur(image, 2.0).h == 100
    check gaussianBlur(image, 2.0).w == 100

  test "reduces variance":
    let image = randomImage(100, seed = 11)
    let blurred = gaussianBlur(image, 3.0)
    check blurred.stdDev < image.stdDev

  test "zero sigma leaves the image unchanged":
    let image = randomImage(50, seed = 12)
    checkImageClose(gaussianBlur(image, 0.0), image)

  test "smooths a step edge":
    var image = initGrayImage(50, 50)
    for y in 0 ..< 50:
      for x in 25 ..< 50:
        image[y, x] = 1.0
    let blurred = gaussianBlur(image, 2.0)
    check blurred[25, 24] > 0.0
    check blurred[25, 26] < 1.0

  test "constant image stays constant":
    var image = initGrayImage(20, 20)
    image.fill(0.5)
    checkImageClose(gaussianBlur(image, 1.5), image, 1e-12)

suite "Sigma differences":
  test "target larger than current":
    let diff = computeSigmaDiff(2.0, 1.0)
    check abs(diff - sqrt(2.0 * 2.0 - 1.0 * 1.0)) < 1e-6

  test "target equals current":
    check computeSigmaDiff(1.6, 1.6) == 0.0

  test "target smaller than current":
    check computeSigmaDiff(1.0, 2.0) == 0.0

suite "Scale sigmas":
  test "number of scales is S + 3":
    check computeScaleSigmas(1.6, 3).len == 6

  test "first sigma matches the initial sigma":
    check computeScaleSigmas(1.6, 3)[0] == 1.6

  test "sigmas increase monotonically":
    let sigmas = computeScaleSigmas(1.6, 3)
    for i in 0 ..< sigmas.len - 1:
      check sigmas[i + 1] > sigmas[i]

  test "sigma doubles after one octave":
    let sigmas = computeScaleSigmas(1.6, 3)
    check abs(sigmas[3] / sigmas[0] - 2.0) < 0.01

suite "Gaussian pyramid":
  test "structure":
    let image = randomImage(256, seed = 13)
    let (pyramid, sigmas) = buildGaussianPyramid(image, newSIFTConfig())
    check pyramid.len == sigmas.len
    check pyramid.len > 0
    let numScales = pyramid[0].len
    for octave in pyramid:
      check octave.len == numScales

  test "octave resolution halves":
    let image = randomImage(256, seed = 14)
    let config = newSIFTConfig(upscaleFirstOctave = false)
    let (pyramid, _) = buildGaussianPyramid(image, config)
    for i in 0 ..< pyramid.len - 1:
      check pyramid[i + 1][0].h == pyramid[i][0].h div 2
      check pyramid[i + 1][0].w == pyramid[i][0].w div 2

  test "upscaling doubles the first octave":
    let image = randomImage(128, seed = 15)
    let (upscaled, _) = buildGaussianPyramid(
      image, newSIFTConfig(upscaleFirstOctave = true))
    let (plain, _) = buildGaussianPyramid(
      image, newSIFTConfig(upscaleFirstOctave = false))
    check upscaled[0][0].h == 2 * plain[0][0].h
    check upscaled[0][0].w == 2 * plain[0][0].w

  test "blur increases per scale":
    let image = randomImage(256, seed = 16)
    let (pyramid, _) = buildGaussianPyramid(image, newSIFTConfig())
    var variances: seq[float64] = @[]
    for level in pyramid[0]:
      variances.add level.stdDev * level.stdDev
    for i in 0 ..< variances.len - 1:
      check variances[i + 1] <= variances[i] * 1.1

suite "Scale at octave":
  test "first octave without upscaling":
    let sigmas = [1.6, 2.0, 2.5, 3.2]
    check getScaleAtOctave(0, 0, sigmas, upscaleFirstOctave = false) == 1.6

  test "scale doubles between octaves":
    let sigmas = [1.6, 2.0, 2.5, 3.2]
    let octave0 = getScaleAtOctave(0, 0, sigmas, upscaleFirstOctave = false)
    let octave1 = getScaleAtOctave(1, 0, sigmas, upscaleFirstOctave = false)
    check abs(octave1 - 2.0 * octave0) < 0.01

  test "scale with upscaled first octave":
    let sigmas = [1.6, 2.0, 2.5, 3.2]
    let scale = getScaleAtOctave(0, 0, sigmas, upscaleFirstOctave = true)
    check scale == 0.8
