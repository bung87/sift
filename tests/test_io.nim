## Tests for the PNM (PGM/PPM) reader and writer.

import std/[unittest, os, strutils, math]
import sift
import ./testutils

proc tempPath(name: string): string =
  getTempDir() / ("nim_sift_io_" & name)

suite "PGM writing and reading":
  test "binary P5 round trip":
    var image = initImage(4, 5)
    for y in 0 ..< 4:
      for x in 0 ..< 5:
        image[y, x] = float64(y * 5 + x) / 19.0

    let path = tempPath("roundtrip.pgm")
    image.saveImage(path)
    let loaded = loadImage(path)

    check loaded.h == 4
    check loaded.w == 5
    for y in 0 ..< 4:
      for x in 0 ..< 5:
        check abs(loaded[y, x] - image[y, x]) <= 1.0 / 255.0
    removeFile(path)

  test "saved header is P5 with the right dimensions":
    let image = initImage(3, 7)
    let path = tempPath("header.pgm")
    image.saveImage(path)
    let header = readFile(path)[0 ..< 12]
    check header.startsWith("P5\n7 3\n255\n")
    removeFile(path)

  test "ASCII P2 with comments and an arbitrary max value":
    let path = tempPath("ascii.pgm")
    writeFile(path, "P2\n# a comment\n3 2\n# another\n15\n" &
                    "0 5 10\n15 10 5\n")
    let image = loadImage(path)
    check image.h == 2
    check image.w == 3
    check image[0, 0] == 0.0
    check image[0, 1] == 5.0 / 15.0
    check image[0, 2] == 10.0 / 15.0
    check image[1, 0] == 1.0
    check image[1, 2] == 5.0 / 15.0
    removeFile(path)

  test "binary P5 with a comment in the header":
    let path = tempPath("commented.pgm")
    var data = "P5\n# generated\n2 2\n255\n"
    for value in [0'u8, 51, 102, 255]:
      data.add char(value)
    writeFile(path, data)
    let image = loadImage(path)
    check image.h == 2
    check image.w == 2
    check image[0, 0] == 0.0
    check image[0, 1] == 51.0 / 255.0
    check image[1, 0] == 102.0 / 255.0
    check image[1, 1] == 1.0
    removeFile(path)

  test "16-bit P5 uses big-endian samples":
    let path = tempPath("16bit.pgm")
    var data = "P5\n2 1\n65535\n"
    for value in [0x0000'u16, 0x8000'u16]:
      data.add char(value shr 8)
      data.add char(value and 0xFF)
    writeFile(path, data)
    let image = loadImage(path)
    check image[0, 0] == 0.0
    check approx(image[0, 1], 32768.0 / 65535.0, 1e-12)
    removeFile(path)

  test "CRLF header separator":
    let path = tempPath("crlf.pgm")
    var data = "P5\r\n2 1\r\n255\r\n"
    data.add char(10)
    data.add char(20)
    writeFile(path, data)
    let image = loadImage(path)
    check approx(image[0, 0], 10.0 / 255.0, 1e-12)
    check approx(image[0, 1], 20.0 / 255.0, 1e-12)
    removeFile(path)

suite "PPM (color) reading":
  test "ASCII P3 converts to luminosity grayscale":
    let path = tempPath("ascii.ppm")
    writeFile(path, "P3\n2 1\n255\n255 0 0  0 255 0\n")
    let image = loadImage(path)
    check image.w == 2
    check approx(image[0, 0], redWeight, 1e-12)
    check approx(image[0, 1], greenWeight, 1e-12)
    removeFile(path)

  test "binary P6 converts to luminosity grayscale":
    let path = tempPath("binary.ppm")
    var data = "P6\n2 1\n255\n"
    for value in [255'u8, 0, 0, 0, 0, 255]:
      data.add char(value)
    writeFile(path, data)
    let image = loadImage(path)
    check approx(image[0, 0], redWeight, 1e-12)
    check approx(image[0, 1], blueWeight, 1e-12)
    removeFile(path)

  test "16-bit P6":
    let path = tempPath("16bit.ppm")
    var data = "P6\n1 1\n65535\n"
    for value in [0xFFFF'u16, 0'u16, 0'u16]:
      data.add char(value shr 8)
      data.add char(value and 0xFF)
    writeFile(path, data)
    let image = loadImage(path)
    check approx(image[0, 0], redWeight, 1e-12)
    removeFile(path)

suite "I/O errors":
  test "missing file":
    expect IOError:
      discard loadImage(tempPath("does_not_exist.pgm"))

  test "unsupported magic":
    let path = tempPath("bad_magic.pgm")
    writeFile(path, "P9\n1 1\n255\n")
    expect IOError:
      discard loadImage(path)
    removeFile(path)

  test "truncated raster":
    let path = tempPath("truncated.pgm")
    writeFile(path, "P5\n4 4\n255\n" & "abc")
    expect IOError:
      discard loadImage(path)
    removeFile(path)

  test "invalid header dimensions":
    let path = tempPath("bad_header.pgm")
    writeFile(path, "P5\n0 4\n255\n")
    expect IOError:
      discard loadImage(path)
    removeFile(path)

suite "Round trip through detection":
  test "a saved scene still yields the same keypoints":
    let image = blobImage(64)
    let original = initSIFT().detect(image)

    let path = tempPath("scene.pgm")
    image.saveImage(path)
    let reloaded = initSIFT().detect(loadImage(path))
    removeFile(path)

    check original.len > 0
    check abs(reloaded.len - original.len) <= 2
    for kp in reloaded:
      var best = Inf
      for other in original:
        best = min(best, sqrt((kp.x - other.x) ^ 2 + (kp.y - other.y) ^ 2))
      check best < 2.0
