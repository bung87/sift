## Tests for the dependency-free netpbm codec (`sift/pnm`).

import std/[unittest, os, strutils, math]
import sift
import ./testutils

proc tempPath(name: string): string =
  getTempDir() / ("nim_sift_pnm_" & name)

suite "PGM writing and reading":
  test "binary P5 round trip":
    var image = initGrayImage(4, 5)
    for y in 0 ..< 4:
      for x in 0 ..< 5:
        image[y, x] = float64(y * 5 + x) / 19.0

    let path = tempPath("roundtrip.pgm")
    image.savePgm(path)
    let loaded = loadPnm(path)

    check loaded.h == 4
    check loaded.w == 5
    for y in 0 ..< 4:
      for x in 0 ..< 5:
        check abs(loaded[y, x] - image[y, x]) <= 1.0 / 255.0
    removeFile(path)

  test "saved header is P5 with the right dimensions":
    let image = initGrayImage(3, 7)
    let path = tempPath("header.pgm")
    image.savePgm(path)
    let header = readFile(path)[0 ..< 12]
    check header.startsWith("P5\n7 3\n255\n")
    removeFile(path)

  test "ASCII P2 with comments and an arbitrary max value":
    let path = tempPath("ascii.pgm")
    writeFile(path, "P2\n# a comment\n3 2\n# another\n15\n" &
                    "0 5 10\n15 10 5\n")
    let image = loadPnm(path)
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
    let image = parsePnm(readFile(path))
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
    let image = parsePnm(readFile(path))
    check image[0, 0] == 0.0
    check approx(image[0, 1], 32768.0 / 65535.0, 1e-12)
    removeFile(path)

  test "CRLF header separator":
    let path = tempPath("crlf.pgm")
    var data = "P5\r\n2 1\r\n255\r\n"
    data.add char(10)
    data.add char(20)
    writeFile(path, data)
    let image = parsePnm(readFile(path))
    check approx(image[0, 0], 10.0 / 255.0, 1e-12)
    check approx(image[0, 1], 20.0 / 255.0, 1e-12)
    removeFile(path)

  test "saving without normalization passes 0..255 values through":
    var image = initGrayImage(1, 2)
    image[0, 0] = 10.0
    image[0, 1] = 200.0
    let path = tempPath("raw.pgm")
    image.savePgm(path, normalize = false)
    let bytes = readFile(path)
    removeFile(path)
    check bytes[^2] == char(10)
    check bytes[^1] == char(200)

  test "saving without normalization clips out-of-range values":
    var image = initGrayImage(1, 2)
    image[0, 0] = -5.0
    image[0, 1] = 300.0
    let path = tempPath("clipped.pgm")
    image.savePgm(path, normalize = false)
    let bytes = readFile(path)
    removeFile(path)
    check bytes[^2] == char(0)
    check bytes[^1] == char(255)

suite "PPM (color) reading":
  test "ASCII P3 converts to Rec. 709 grayscale":
    let path = tempPath("ascii.ppm")
    writeFile(path, "P3\n2 1\n255\n255 0 0  0 255 0\n")
    let image = parsePnm(readFile(path))
    check image.w == 2
    check approx(image[0, 0], redWeight, 1e-12)
    check approx(image[0, 1], greenWeight, 1e-12)
    removeFile(path)

  test "binary P6 converts to Rec. 709 grayscale":
    let path = tempPath("binary.ppm")
    var data = "P6\n2 1\n255\n"
    for value in [255'u8, 0, 0, 0, 0, 255]:
      data.add char(value)
    writeFile(path, data)
    let image = parsePnm(readFile(path))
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
    let image = parsePnm(readFile(path))
    check approx(image[0, 0], redWeight, 1e-12)
    removeFile(path)

suite "netpbm errors":
  test "missing file":
    expect IOError:
      discard loadPnm(tempPath("does_not_exist.pgm"))

  test "unsupported magic":
    expect IOError:
      discard parsePnm("P9\n1 1\n255\n")

  test "truncated raster":
    expect IOError:
      discard parsePnm("P5\n4 4\n255\nabc")

  test "truncated 16-bit raster":
    expect IOError:
      discard parsePnm("P5\n2 2\n65535\n\x00\x01")

  test "invalid header dimensions":
    expect IOError:
      discard parsePnm("P5\n0 4\n255\n")

  test "invalid max value":
    expect IOError:
      discard parsePnm("P5\n2 2\n0\n")

  test "empty header":
    expect IOError:
      discard parsePnm("")

suite "PNM round trip through detection":
  test "a saved scene still yields the same keypoints":
    let image = blobImage(64)
    let original = initSIFT().detect(image)

    let path = tempPath("scene.pgm")
    image.savePgm(path)
    let reloaded = initSIFT().detect(loadPnm(path))
    removeFile(path)

    check original.len > 0
    check abs(reloaded.len - original.len) <= 2
    for kp in reloaded:
      var best = Inf
      for other in original:
        best = min(best, sqrt((kp.x - other.x) ^ 2 + (kp.y - other.y) ^ 2))
      check best < 2.0
