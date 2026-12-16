## Tests for the public image I/O API: pixie `Image` in, pixie `Image` out.

import std/[unittest, os, strutils, math, options]
import pixie
import sift
import ./testutils

proc tempPath(name: string): string =
  getTempDir() / ("nim_sift_io_" & name)

suite "loading images":
  test "PNG round trip keeps 8-bit values":
    var image = initGrayImage(6, 7)
    for y in 0 ..< 6:
      for x in 0 ..< 7:
        image[y, x] = float64(y * 7 + x) / 41.0

    let path = tempPath("roundtrip.png")
    image.saveImage(path)
    let loaded = loadImage(path)
    removeFile(path)

    check loaded.height == 6
    check loaded.width == 7
    for y in 0 ..< 6:
      for x in 0 ..< 7:
        let expected = int(round(image[y, x] * 255.0))
        check abs(int(loaded[x, y].r) - expected) <= 1

  test "PGM is decoded through the built-in codec":
    let path = tempPath("p5.pgm")
    writeFile(path, "P5\n2 1\n255\n" & "\x00\xFF")
    let loaded = loadImage(path)
    removeFile(path)

    check loaded.width == 2
    check loaded.height == 1
    check loaded[0, 0].r == 0
    check loaded[1, 0].r == 255

  test "PPM color is decoded by pixie":
    let path = tempPath("p6.ppm")
    var data = "P6\n2 1\n255\n"
    for value in [255'u8, 0, 0, 0, 0, 255]:
      data.add char(value)
    writeFile(path, data)
    let loaded = loadImage(path)
    removeFile(path)

    check loaded[0, 0].r == 255
    check loaded[1, 0].b == 255

  test "content is sniffed, the extension is ignored":
    let path = tempPath("actually_pgm.png")
    writeFile(path, "P5\n2 1\n255\n" & "\x00\xFF")
    let loaded = loadImage(path)
    removeFile(path)

    check loaded.width == 2
    check loaded[1, 0].r == 255

  test "missing files raise IOError":
    expect IOError:
      discard loadImage(tempPath("does_not_exist.png"))

  test "garbage raises IOError":
    let path = tempPath("garbage.png")
    writeFile(path, "this is definitely not an image")
    expect IOError:
      discard loadImage(path)
    removeFile(path)

  test "decodeImageBytes works in memory":
    let path = tempPath("memory.png")
    initGrayImage(3, 4).saveImage(path)
    let bytes = readFile(path)
    removeFile(path)

    let decoded = decodeImageBytes(bytes)
    check decoded.height == 3
    check decoded.width == 4

    expect IOError:
      discard decodeImageBytes("not an image")


suite "saving images":
  test "pixie bitmaps write binary P6 PPM":
    let path = tempPath("bitmap.ppm")
    var bitmap = newImage(2, 2)
    bitmap.fill(rgbx(10, 20, 30, 255))
    bitmap.saveImage(path)
    let header = readFile(path)[0 ..< 2]
    removeFile(path)
    check header == "P6"

  test "pixie bitmaps write 8-bit P5 PGM":
    var bitmap = newImage(2, 1)
    bitmap[0, 0] = rgbx(0, 0, 0, 255)
    bitmap[1, 0] = rgbx(255, 255, 255, 255)
    let path = tempPath("bitmap.pgm")
    bitmap.saveImage(path)
    let bytes = readFile(path)
    removeFile(path)

    check bytes.startsWith("P5\n2 1\n255\n")
    check bytes[^2] == char(0)
    check bytes[^1] == char(255)

  test "float grayscale images can be written as PNG or PGM":
    let image = blobImage(32)
    let png = tempPath("gray.png")
    let pgm = tempPath("gray.pgm")
    image.saveImage(png)
    image.saveImage(pgm)
    let pngOk = fileExists(png)
    let pgmOk = readFile(pgm).startsWith("P5\n32 32\n255\n")
    removeFile(png)
    removeFile(pgm)
    check pngOk
    check pgmOk

  test "JPEG output is rejected with a clear error":
    let path = tempPath("output.jpg")
    expect IOError:
      newImage(2, 2).saveImage(path)
    check not fileExists(path)

  test "missing directories are created":
    let directory = getTempDir() / "nim_sift_io_nested" / "deeper"
    let path = directory / "image.png"
    newImage(2, 2).saveImage(path)
    check fileExists(path)
    removeDir(getTempDir() / "nim_sift_io_nested")


suite "detection on pixie bitmaps":
  test "the detector accepts a decoded bitmap":
    let image = blobImage(64)
    let path = tempPath("scene.png")
    image.saveImage(path)
    let bitmap = loadImage(path)
    removeFile(path)

    let fromFloat = initSIFT().detect(image)
    let fromBitmap = initSIFT().detect(bitmap)

    check fromFloat.len > 0
    check abs(fromBitmap.len - fromFloat.len) <= 2
    for kp in fromBitmap:
      var best = Inf
      for other in fromFloat:
        best = min(best, sqrt((kp.x - other.x) ^ 2 + (kp.y - other.y) ^ 2))
      check best < 2.0

  test "matchImages accepts two bitmaps":
    let image = blobImage(64)
    let path = tempPath("match.png")
    image.saveImage(path)
    let bitmap = loadImage(path)
    removeFile(path)

    let (kps1, kps2, matches) = initSIFT().matchImages(bitmap, bitmap)
    check kps1.len == kps2.len
    check matches.len > 0

  test "the template library accepts bitmaps":
    let image = templateImage(64)
    let path = tempPath("template.png")
    image.saveImage(path)
    let bitmap = loadImage(path)
    removeFile(path)

    let library = initTemplateLibrary()
    check library.addTemplate(bitmap, "blob") > 0
    check library.findBestMatch(bitmap, minMatches = 1).isSome
