## Tests for the pixie-backed image I/O and keypoint rendering.

import std/[unittest, os, strutils]
import pixie except Image
import sift
import ./testutils

proc tempPath(name: string): string =
  getTempDir() / ("nim_sift_pixie_" & name)

suite "pixie round trips":
  test "PNG preserves normalized pixel values":
    var image = initImage(6, 7)
    for y in 0 ..< 6:
      for x in 0 ..< 7:
        image[y, x] = float64(y * 7 + x) / 41.0

    let path = tempPath("roundtrip.png")
    image.saveImage(path)
    let loaded = loadImage(path)
    removeFile(path)

    check loaded.h == 6
    check loaded.w == 7
    for y in 0 ..< 6:
      for x in 0 ..< 7:
        check abs(loaded[y, x] - image[y, x]) <= 1.0 / 255.0

  test "BMP preserves dimensions and values":
    var image = initImage(32, 32)
    for y in 0 ..< 32:
      for x in 0 ..< 32:
        image[y, x] = float64(y * 32 + x) / 1023.0

    let path = tempPath("roundtrip.bmp")
    image.saveImage(path)
    let loaded = loadImage(path)
    removeFile(path)

    check loaded.h == 32
    check loaded.w == 32
    check abs(loaded[16, 16] - image[16, 16]) <= 2.0 / 255.0

  test "PPM is written as binary P6":
    let image = initImage(2, 2)
    let path = tempPath("output.ppm")
    image.saveImage(path)
    let header = readFile(path)[0 ..< 2]
    removeFile(path)
    check header == "P6"

  test "PGM still goes through the dependency-free writer":
    let image = initImage(3, 7)
    let path = tempPath("output.pgm")
    image.saveImage(path)
    let header = readFile(path)[0 ..< 12]
    removeFile(path)
    check header.startsWith("P5\n7 3\n255\n")

  test "loading sniffs content instead of trusting the extension":
    let path = tempPath("actually_pgm.png")
    writeFile(path, "P5\n2 1\n255\n" & "\x00\xFF")
    let image = loadImage(path)
    removeFile(path)

    check image.h == 1
    check image.w == 2
    check image[0, 0] == 0.0
    check abs(image[0, 1] - 1.0) <= 1e-12

  test "missing directories are created":
    let directory = getTempDir() / "nim_sift_pixie_nested" / "deeper"
    let path = directory / "image.png"
    initImage(2, 2).saveImage(path)
    check fileExists(path)
    removeDir(getTempDir() / "nim_sift_pixie_nested")

  test "JPEG output is rejected with a clear error":
    let path = tempPath("output.jpg")
    expect IOError:
      initImage(2, 2).saveImage(path)
    check not fileExists(path)


suite "pixie interoperability":
  test "toPixie and fromPixie round trip grayscale":
    let image = blobImage(16)
    let bitmap = image.toPixie()

    check bitmap.width == 16
    check bitmap.height == 16

    let back = fromPixie(bitmap)
    for y in 0 ..< 16:
      for x in 0 ..< 16:
        check abs(back[y, x] - image[y, x]) <= 1.0 / 255.0

  test "color input uses the Rec. 709 weights":
    let bitmap = newImage(1, 1)
    bitmap[0, 0] = rgbx(255, 0, 0, 255)
    let red = fromPixie(bitmap)
    check abs(red[0, 0] - redWeight) <= 1e-12

    bitmap[0, 0] = rgbx(0, 255, 0, 255)
    let green = fromPixie(bitmap)
    check abs(green[0, 0] - greenWeight) <= 1e-12

    bitmap[0, 0] = rgbx(0, 0, 255, 255)
    let blue = fromPixie(bitmap)
    check abs(blue[0, 0] - blueWeight) <= 1e-12

  test "toPixie honours the normalize flag":
    var image = initImage(1, 2)
    image[0, 0] = 0.0
    image[0, 1] = 1.0

    let normalized = image.toPixie(normalize = true)
    check normalized[0, 0].r == 0
    check normalized[1, 0].r == 255

    let raw = image.toPixie(normalize = false)
    check raw[1, 0].r == 1

  test "decodeImageBytes accepts in-memory PNG data":
    let image = initImage(3, 4)
    let path = tempPath("memory.png")
    image.saveImage(path)
    let bytes = readFile(path)
    removeFile(path)

    let decoded = decodeImageBytes(bytes)
    check decoded.h == 3
    check decoded.w == 4

  test "garbage data raises IOError":
    expect IOError:
      discard decodeImageBytes("not an image at all")


suite "keypoint visualization":
  test "drawKeypoints returns a bitmap of the original size":
    let image = blobImage(64)
    let keypoints = initSIFT().detect(image)
    let rendered = drawKeypoints(image, keypoints, radiusScale = 3.0)

    check keypoints.len > 0
    check rendered.width == 64
    check rendered.height == 64

  test "the overlay contains the green circle and red tick colors":
    let image = blobImage(64)
    let keypoints = initSIFT().detect(image)
    let rendered = drawKeypoints(image, keypoints)

    var foundGreen = false
    var foundRed = false
    for pixel in rendered.data:
      let c = rgba(pixel)
      if c.g > c.r and c.g > c.b and c.g > 60:
        foundGreen = true
      if c.r > c.g and c.r > c.b and c.r > 60:
        foundRed = true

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
