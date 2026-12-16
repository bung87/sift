## Tests for pixie interop (`toPixie`/`toGrayImage`) and keypoint rendering.

import std/[unittest, os]
import pixie
import sift
import ./testutils

proc tempPath(name: string): string =
  getTempDir() / ("nim_sift_pixie_" & name)

proc isGreen(c: ColorRGBA): bool =
  c.g > c.r and c.g > c.b and c.g > 60

proc isRed(c: ColorRGBA): bool =
  c.r > c.g and c.r > c.b and c.r > 60

suite "pixie interoperability":
  test "toPixie and toGrayImage round trip grayscale":
    let image = blobImage(16)
    let bitmap = image.toPixie()

    check bitmap.width == 16
    check bitmap.height == 16

    let back = toGrayImage(bitmap)
    for y in 0 ..< 16:
      for x in 0 ..< 16:
        check abs(back[y, x] - image[y, x]) <= 1.0 / 255.0

  test "color input uses the Rec. 709 weights":
    let bitmap = newImage(1, 1)

    bitmap[0, 0] = rgbx(255, 0, 0, 255)
    check abs(toGrayImage(bitmap)[0, 0] - redWeight) <= 1e-12

    bitmap[0, 0] = rgbx(0, 255, 0, 255)
    check abs(toGrayImage(bitmap)[0, 0] - greenWeight) <= 1e-12

    bitmap[0, 0] = rgbx(0, 0, 255, 255)
    check abs(toGrayImage(bitmap)[0, 0] - blueWeight) <= 1e-12

  test "toPixie honours the normalize flag":
    var image = initGrayImage(1, 2)
    image[0, 0] = 0.0
    image[0, 1] = 1.0

    let normalized = image.toPixie(normalize = true)
    check normalized[0, 0].r == 0
    check normalized[1, 0].r == 255

    let raw = image.toPixie(normalize = false)
    check raw[1, 0].r == 1

  test "toGrayImage keeps the aspect ratio":
    let bitmap = newImage(5, 2)
    let gray = toGrayImage(bitmap)
    check gray.h == 2
    check gray.w == 5


suite "keypoint visualization":
  test "drawKeypoints returns a bitmap of the original size":
    let image = blobImage(64)
    let keypoints = initSIFT().detect(image)
    let rendered = drawKeypoints(image, keypoints, radiusScale = 3.0)

    check keypoints.len > 0
    check rendered.width == 64
    check rendered.height == 64

  test "drawKeypoints copies the input bitmap":
    var bitmap = newImage(32, 32)
    bitmap.fill(rgbx(0, 0, 0, 255))
    let keypoints = @[Keypoint(x: 16.0, y: 16.0, scale: 8.0, orientation: 0.0)]

    let rendered = drawKeypoints(bitmap, keypoints)

    var renderedGreen = false
    for pixel in rendered.data:
      if rgba(pixel).isGreen: renderedGreen = true
    var originalGreen = false
    for pixel in bitmap.data:
      if rgba(pixel).isGreen: originalGreen = true

    check renderedGreen
    check not originalGreen

  test "the overlay contains the green circle and red tick colors":
    let image = blobImage(64)
    let keypoints = initSIFT().detect(image)
    let rendered = drawKeypoints(image, keypoints)

    var foundGreen = false
    var foundRed = false
    for pixel in rendered.data:
      let c = rgba(pixel)
      if c.isGreen: foundGreen = true
      if c.isRed: foundRed = true

    check foundGreen
    check foundRed

  test "saveKeypointsImage writes a readable PNG":
    let image = blobImage(64)
    let keypoints = initSIFT().detect(image)
    let path = tempPath("keypoints.png")

    image.saveKeypointsImage(keypoints, path, radiusScale = 3.0)
    let rendered = readImage(path)
    removeFile(path)

    check rendered.width == 64
    check rendered.height == 64
