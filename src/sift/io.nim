## Image I/O and visualization.
##
## `loadImage` and `decodeImageBytes` return pixie's `Image` directly, so a
## bitmap can go straight into other pixie-based code (drawing, scaling,
## texture upload) without a conversion step.  The numerical pipeline works on
## `GrayImage` (float64 grayscale); `toGrayImage` and `toPixie` bridge the two.
##
## Decoding and PNG/BMP/QOI/PPM encoding are handled by
## [pixie](https://github.com/treeform/pixie).  PGM (`P2`/`P5`), which pixie
## does not support, is served by `sift/pnm`; the same module provides the PGM
## writer.

import std/[math, os, strutils]
import pixie except Image
from pixie import Image
import ./core
import ./config
import ./pnm
import ./preprocessing

export Image

proc ensureParentDir(path: string) =
  let parent = parentDir(path)
  if parent.len > 0 and not dirExists(parent):
    createDir(parent)

proc toGrayImage*(image: Image): GrayImage =
  ## Convert a pixie bitmap to normalized grayscale.
  ##
  ## Channels are read as straight (non-premultiplied) alpha, and alpha itself
  ## is ignored, matching Pillow's `convert("L")` behaviour.
  result = initGrayImage(image.height, image.width)
  for i in 0 ..< result.data.len:
    let c = pixie.rgba(image.data[i])
    result.data[i] = (redWeight * float64(c.r) +
                      greenWeight * float64(c.g) +
                      blueWeight * float64(c.b)) / 255.0

proc toPixie*(image: GrayImage, normalize = true): Image =
  ## Convert to an 8-bit grayscale pixie bitmap.
  ##
  ## Quantization is identical to `saveImage`/`savePgm`.
  let samples = quantize8(image, normalize)
  result = newImage(image.w, image.h)
  for i in 0 ..< samples.len:
    let v = samples[i]
    result.data[i] = rgbx(v, v, v, 255)

proc decodeImageBytes*(data: string, name = ""): Image =
  ## Decode an in-memory image (netpbm or any pixie-supported format).
  ##
  ## PGM (`P2`/`P5`) is decoded by the built-in codec, because pixie has no
  ## PGM support.  PPM (`P3`/`P6`) goes through pixie so color is preserved.
  if data.len >= 2 and data[0] == 'P' and data[1] in {'2', '5'}:
    result = toPixie(parsePnm(data))
  else:
    try:
      result = decodeImage(data)
    except PixieError as e:
      let prefix = if name.len > 0: name & ": " else: ""
      raise newException(IOError, prefix & e.msg, e)

proc loadImage*(path: string): Image =
  ## Load an image file.
  ##
  ## Supported formats: PGM (`P2`/`P5`, 8- and 16-bit), PPM (`P3`/`P6`),
  ## PNG, JPEG, BMP, GIF, QOI and SVG.  The extension is not consulted; the
  ## content is sniffed.  PGM becomes a grayscale bitmap, PPM keeps its color.
  if not fileExists(path):
    raise newException(IOError, "image not found: " & path)
  decodeImageBytes(readFile(path), path)

proc saveImage*(image: Image, path: string) =
  ## Write a pixie bitmap, choosing the encoder from the file extension.
  ##
  ## - `.pgm`, `.pnm`: 8-bit binary PGM through the built-in writer
  ## - `.png`, `.bmp`, `.qoi`, `.ppm`: pixie encoders
  ##
  ## pixie decodes JPEG and GIF but cannot encode them, so those extensions
  ## raise `IOError`.
  ensureParentDir(path)

  case splitFile(path).ext.toLowerAscii
  of ".pgm", ".pnm":
    savePgm(image.toGrayImage, path)
  of ".png", ".bmp", ".qoi", ".ppm":
    try:
      pixie.writeFile(image, path)
    except PixieError as e:
      raise newException(IOError, path & ": " & e.msg, e)
  else:
    raise newException(IOError,
      "unsupported image extension for writing: \"" &
      splitFile(path).ext & "\" (use .png, .bmp, .qoi, .ppm or .pgm)")

proc saveImage*(image: GrayImage, path: string, normalize = true) =
  ## Write a float grayscale image, choosing the encoder from the extension.
  ##
  ## See the pixie overload for the format list; `.pgm` skips pixie entirely.
  ensureParentDir(path)

  case splitFile(path).ext.toLowerAscii
  of ".pgm", ".pnm":
    savePgm(image, path, normalize)
  of ".png", ".bmp", ".qoi", ".ppm":
    try:
      pixie.writeFile(toPixie(image, normalize), path)
    except PixieError as e:
      raise newException(IOError, path & ": " & e.msg, e)
  else:
    raise newException(IOError,
      "unsupported image extension for writing: \"" &
      splitFile(path).ext & "\" (use .png, .bmp, .qoi, .ppm or .pgm)")

proc drawKeypointsOn(
  bitmap: Image,
  keypoints: openArray[Keypoint],
  radiusScale: float64,
) =
  let ctx = newContext(bitmap)
  ctx.lineWidth = 1.5
  for kp in keypoints:
    let radius = max(1.0, kp.scale * radiusScale)
    let cx = float32(kp.x)
    let cy = float32(kp.y)
    let r = float32(radius)

    ctx.strokeStyle = rgb(0, 220, 0)
    ctx.strokeCircle(Circle(pos: vec2(cx, cy), radius: r))

    ctx.strokeStyle = rgb(255, 70, 70)
    ctx.strokeSegment(
      cx,
      cy,
      cx + r * float32(cos(kp.orientation)),
      cy + r * float32(sin(kp.orientation)),
    )

proc drawKeypoints*(
  image: Image,
  keypoints: openArray[Keypoint],
  radiusScale = 1.0,
): Image =
  ## Render keypoints over a pixie bitmap: a green circle of radius
  ## `keypoint.scale * radiusScale` plus a red orientation tick.
  ##
  ## The input is copied, not modified.
  result = pixie.copy(image)
  drawKeypointsOn(result, keypoints, radiusScale)

proc drawKeypoints*(
  image: GrayImage,
  keypoints: openArray[Keypoint],
  normalize = true,
  radiusScale = 1.0,
): Image =
  ## Render keypoints over a float grayscale image.
  result = toPixie(image, normalize)
  drawKeypointsOn(result, keypoints, radiusScale)

proc saveKeypointsImage*(
  image: Image,
  keypoints: openArray[Keypoint],
  path: string,
  radiusScale = 1.0,
) =
  ## Write a keypoint visualization to `path` (see `drawKeypoints`).
  ensureParentDir(path)
  let rendered = drawKeypoints(image, keypoints, radiusScale)
  try:
    pixie.writeFile(rendered, path)
  except PixieError as e:
    raise newException(IOError, path & ": " & e.msg, e)

proc saveKeypointsImage*(
  image: GrayImage,
  keypoints: openArray[Keypoint],
  path: string,
  normalize = true,
  radiusScale = 1.0,
) =
  ## Write a keypoint visualization of a float grayscale image.
  ensureParentDir(path)
  let rendered = drawKeypoints(image, keypoints, normalize, radiusScale)
  try:
    pixie.writeFile(rendered, path)
  except PixieError as e:
    raise newException(IOError, path & ": " & e.msg, e)
