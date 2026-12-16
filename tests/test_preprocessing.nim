## Port of `tests/test_preprocessing.py`.

import std/[unittest, options]
import sift
import ./testutils

suite "Grayscale conversion":
  test "already grayscale passes through":
    let gray = randomImage(100)
    checkImageClose(toGrayscale(gray), gray)

  test "RGB to grayscale uses luminosity weights":
    var rgb = newSeq[float64](10 * 10 * 3)
    for i in 0 ..< 10 * 10:
      rgb[i * 3] = 255.0 # pure red
    let gray = toGrayscale(rgb, 10, 10, 3)
    check gray.w == 10
    check gray.h == 10
    check approx(gray[0, 0], 255.0 * 0.2126, 1e-12)

  test "RGBA ignores alpha":
    var rgba = newSeq[float64](10 * 10 * 4)
    for i in 0 ..< 10 * 10:
      rgba[i * 4 + 1] = 255.0 # green
      rgba[i * 4 + 3] = 128.0 # alpha, must be ignored
    let gray = toGrayscale(rgba, 10, 10, 4)
    check approx(gray[0, 0], 255.0 * 0.7152, 1e-12)

  test "single channel":
    var single = newSeq[float64](10 * 10)
    for i in 0 ..< single.len:
      single[i] = float64(i)
    let gray = toGrayscale(single, 10, 10, 1)
    check gray[3, 2] == 32.0

  test "uint8 buffers":
    var pixels = newSeq[uint8](4 * 4 * 3)
    for i in 0 ..< 4 * 4:
      pixels[i * 3 + 2] = 255
    let gray = toGrayscale(pixels, 4, 4, 3)
    check approx(gray[0, 0], 255.0 * 0.0722, 1e-12)

suite "Normalization":
  test "uint8 range":
    let image = initGrayImage([0'u8, 128, 255], 1, 3)
    let normalized = normalize(image)
    check normalized[0, 0] == 0.0
    check approx(normalized[0, 1], 128.0 / 255.0)
    check normalized[0, 2] == 1.0

  test "already normalized stays unchanged":
    let image = initGrayImage([0.0, 0.5, 1.0], 1, 3)
    checkImageClose(normalize(image), image)

  test "float 0..255 range":
    let image = initGrayImage([0.0, 127.5, 255.0], 1, 3)
    let normalized = normalize(image)
    check normalized[0, 1] == 0.5
    check normalized[0, 2] == 1.0

  test "16-bit range":
    let image = initGrayImage([0.0, 32767.5, 65535.0], 1, 3)
    let normalized = normalize(image)
    check approx(normalized[0, 1], 0.5, 1e-9)

  test "black image":
    let image = initGrayImage(10, 10)
    let normalized = normalize(image)
    for value in normalized.data:
      check value == 0.0

suite "Denoising":
  test "zero sigma returns the input":
    let image = randomImage(10)
    checkImageClose(denoise(image, 0.0), image)

  test "reduces high-frequency noise":
    let noisy = randomImage(50, seed = 1)
    let denoised = denoise(noisy, 1.0)
    check denoised.stdDev < noisy.stdDev

  test "preserves a step edge":
    var image = initGrayImage(50, 50)
    for y in 0 ..< 50:
      for x in 25 ..< 50:
        image[y, x] = 1.0
    let denoised = denoise(image, 1.0)
    check denoised[25, 20] < denoised[25, 30]

suite "Preprocess pipeline":
  test "RGB uint8 input":
    var pixels = newSeq[uint8](50 * 50 * 3)
    for i in 0 ..< pixels.len:
      pixels[i] = uint8((i * 37) mod 256)
    let result = preprocess(pixels, 50, 50, 3)
    check result.h == 50
    check result.w == 50
    let (lo, hi) = result.minMax()
    check lo >= 0.0
    check hi <= 1.0

  test "with denoising":
    let image = randomImage(50, seed = 2)
    let result = preprocess(image, denoiseSigma = some(1.0))
    check result.h == image.h
    check result.w == image.w

  test "without normalization":
    var image = randomImage(50, seed = 3)
    for i in 0 ..< image.data.len:
      image.data[i] *= 255.0
    let result = preprocess(image, normalizeInput = false)
    check result.minMax().max > 1.0

suite "GrayImage statistics":
  test "mean, std, min and max":
    let image = randomImage(100, seed = 4)
    let stats = computeImageStats(image)
    check stats.mean == image.mean
    check stats.stdDev == image.stdDev
    check approx(stats.stdDev, image.stdDev, 1e-12)
    check stats.minVal >= 0.0
    check stats.maxVal <= 1.0

suite "Scaling":
  test "upscale doubles the size":
    let image = randomImage(50, seed = 5)
    let upscaled = upscaleImage(image, factor = 2)
    check upscaled.h == 100
    check upscaled.w == 100

  test "downscale halves the size":
    let image = randomImage(100, seed = 6)
    let downscaled = downscaleImage(image, factor = 2)
    check downscaled.h == 50
    check downscaled.w == 50

  test "upscale then downscale preserves shape":
    let image = randomImage(50, seed = 7)
    let roundtrip = downscaleImage(upscaleImage(image, factor = 2), factor = 2)
    check roundtrip.h == image.h
    check roundtrip.w == image.w

  test "upscaled values stay in the original range":
    let image = randomImage(20, seed = 8)
    let upscaled = upscaleImage(image, factor = 2)
    let source = image.minMax()
    let target = upscaled.minMax()
    check target.min >= source.min - 1e-12
    check target.max <= source.max + 1e-12
