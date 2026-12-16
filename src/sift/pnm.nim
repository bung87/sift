## Dependency-free netpbm (PGM/PPM) codec.
##
## `sift/io` delegates PNG/JPEG/BMP/GIF/QOI decoding to pixie, but pixie has
## no PGM support and only handles the binary `P3`/`P6` PPM variants.  This
## module keeps the full netpbm family working without any dependency:
## `P2`/`P5` grayscale, `P3`/`P6` color, ASCII and binary, 8- and 16-bit.

import std/[os, strutils]
import ./core
import ./preprocessing

proc skipSpaceAndComments(data: string, pos: var int) =
  while pos < data.len:
    if data[pos] in {' ', '\t', '\r', '\n', '\v', '\f'}:
      inc pos
    elif data[pos] == '#':
      while pos < data.len and data[pos] != '\n':
        inc pos
    else:
      break

proc readToken(data: string, pos: var int): string =
  skipSpaceAndComments(data, pos)
  let start = pos
  while pos < data.len and data[pos] notin {' ', '\t', '\r', '\n', '\v', '\f', '#'}:
    inc pos
  data[start ..< pos]

proc readInt(data: string, pos: var int): int =
  let token = readToken(data, pos)
  if token.len == 0:
    raise newException(IOError, "unexpected end of PNM header")
  parseInt(token)

proc parsePnm*(data: string): GrayImage =
  ## Decode a PGM (P2/P5) or PPM (P3/P6) raster into normalized grayscale.
  var pos = 0
  let magic = readToken(data, pos)
  if magic notin ["P2", "P3", "P5", "P6"]:
    raise newException(IOError, "unsupported PNM magic: " & magic)

  let width = readInt(data, pos)
  let height = readInt(data, pos)
  let maxVal = readInt(data, pos)
  if width <= 0 or height <= 0 or maxVal <= 0:
    raise newException(IOError, "invalid PNM header")

  let isColor = magic in ["P3", "P6"]
  let isBinary = magic in ["P5", "P6"]
  let channels = if isColor: 3 else: 1
  let count = width * height * channels
  var samples = newSeq[float64](count)

  if isBinary:
    # Exactly one whitespace character separates the header from the raster.
    if pos < data.len and data[pos] == '\r' and pos + 1 < data.len and data[pos + 1] == '\n':
      pos += 2
    elif pos < data.len and data[pos] in {' ', '\t', '\r', '\n'}:
      inc pos

    if maxVal < 256:
      if pos + count > data.len:
        raise newException(IOError, "truncated PNM raster")
      for i in 0 ..< count:
        samples[i] = float64(uint8(data[pos + i]))
      pos += count
    else:
      if pos + count * 2 > data.len:
        raise newException(IOError, "truncated 16-bit PNM raster")
      for i in 0 ..< count:
        let hi = uint16(uint8(data[pos + i * 2]))
        let lo = uint16(uint8(data[pos + i * 2 + 1]))
        samples[i] = float64((hi shl 8) or lo)
      pos += count * 2
  else:
    for i in 0 ..< count:
      samples[i] = float64(readInt(data, pos))

  let scale = 1.0 / float64(maxVal)
  result = initGrayImage(height, width)
  if channels == 1:
    for i in 0 ..< width * height:
      result.data[i] = samples[i] * scale
  else:
    for i in 0 ..< width * height:
      result.data[i] = (redWeight * samples[i * 3] +
                        greenWeight * samples[i * 3 + 1] +
                        blueWeight * samples[i * 3 + 2]) * scale

proc loadPnm*(path: string): GrayImage =
  ## Load a PGM (P2/P5) or PPM (P3/P6) file as normalized grayscale.
  if not fileExists(path):
    raise newException(IOError, "image not found: " & path)
  parsePnm(readFile(path))

proc quantize8*(image: GrayImage, normalize = true): seq[uint8] =
  ## Quantize float samples to 8-bit values.
  ##
  ## With `normalize = true`, values in [0, 1] are scaled to 0..255; values
  ## already in 0..255 are passed through.  Anything narrower is stretched to
  ## the full range, and other ranges are clipped.
  var scale = 1.0
  var shift = 0.0
  if normalize:
    let (lo, hi) = image.minMax()
    if hi <= 1.0 and lo >= 0.0:
      scale = 255.0
    elif hi > 255.0 or lo < 0.0:
      shift = -lo
      scale = 255.0 / max(hi - lo, 1e-12)

  result = newSeq[uint8](image.data.len)
  for i in 0 ..< image.data.len:
    let v = (image.data[i] + shift) * scale
    result[i] = uint8(int(clampf(roundHalfEven(v), 0.0, 255.0)))

proc savePgm*(image: GrayImage, path: string, normalize = true) =
  ## Write a grayscale PGM (P5) file.
  let parent = parentDir(path)
  if parent.len > 0 and not dirExists(parent):
    createDir(parent)

  let samples = quantize8(image, normalize)
  var outData = newString(samples.len)
  for i in 0 ..< samples.len:
    outData[i] = char(samples[i])

  writeFile(path, "P5\n" & $image.w & " " & $image.h & "\n255\n" & outData)
