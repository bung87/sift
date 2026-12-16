## Image I/O and visualization.
##
## Decoding and PNG/BMP/QOI/PPM encoding are handled by
## [pixie](https://github.com/treeform/pixie); the numerical core of the
## library stays dependency-free.  Netpbm input (`P2`/`P3`/`P5`/`P6`, ASCII
## and 16-bit) is served by `sift/pnm`, which also provides the PGM writer.
##
## `loadImage` always returns a normalized grayscale `Image` (values in
## [0, 1]); color input is converted with the same Rec. 709 weights used by
## preprocessing.

import std/[math, os, strutils]
import pixie except Image
import ./core
import ./config
import ./pnm
import ./preprocessing

proc ensureParentDir(path: string) =
  let parent = parentDir(path)
  if parent.len > 0 and not dirExists(parent):
    createDir(parent)

proc fromPixie*(image: pixie.Image): Image =
  ## Convert a pixie bitmap to normalized grayscale.
  ##
  ## Channels are read as straight (non-premultiplied) alpha, and alpha itself
  ## is ignored, matching Pillow's `convert("L")` behaviour.
  result = initImage(image.height, image.width)
  for i in 0 ..< result.data.len:
    let c = pixie.rgba(image.data[i])
    result.data[i] = (redWeight * float64(c.r) +
                      greenWeight * float64(c.g) +
                      blueWeight * float64(c.b)) / 255.0

proc toPixie*(image: Image, normalize = true): pixie.Image =
  ## Convert to an 8-bit grayscale pixie bitmap.
  ##
  ## Quantization is identical to `saveImage`/`savePgm`.
  let samples = quantize8(image, normalize)
  result = pixie.newImage(image.w, image.h)
  for i in 0 ..< samples.len:
    let v = samples[i]
    result.data[i] = pixie.rgbx(v, v, v, 255)

proc decodeImageBytes*(data: string, name = ""): Image =
  ## Decode an in-memory image (netpbm or any pixie-supported format).
  if data.len >= 2 and data[0] == 'P' and data[1] in {'2', '3', '5', '6'}:
    result = parsePnm(data)
  else:
    try:
      result = fromPixie(pixie.decodeImage(data))
    except pixie.PixieError as e:
      let prefix = if name.len > 0: name & ": " else: ""
      raise newException(IOError, prefix & e.msg, e)

proc loadImage*(path: string): Image =
  ## Load an image as normalized grayscale.
  ##
  ## Supported formats: PGM (`P2`/`P5`, 8- and 16-bit), PPM (`P3`/`P6`,
  ## 8- and 16-bit), PNG, JPEG, BMP, GIF and QOI.  The extension is not
  ## consulted; the content is sniffed.
  if not fileExists(path):
    raise newException(IOError, "image not found: " & path)
  decodeImageBytes(readFile(path), path)

proc saveImage*(image: Image, path: string, normalize = true) =
  ## Write an image, choosing the encoder from the file extension.
  ##
  ## - `.pgm`, `.pnm`: 8-bit binary PGM, written without pixie
  ## - `.png`, `.bmp`, `.qoi`, `.ppm`: pixie encoders
  ##
  ## pixie decodes JPEG and GIF but cannot encode them, so those extensions
  ## raise `IOError` (write a PNG instead).
  ensureParentDir(path)

  case splitFile(path).ext.toLowerAscii
  of ".pgm", ".pnm":
    savePgm(image, path, normalize)
  of ".png", ".bmp", ".qoi", ".ppm":
    try:
      pixie.writeFile(toPixie(image, normalize), path)
    except pixie.PixieError as e:
      raise newException(IOError, path & ": " & e.msg, e)
  else:
    raise newException(IOError,
      "unsupported image extension for writing: \"" &
      splitFile(path).ext & "\" (use .png, .bmp, .qoi, .ppm or .pgm)")

proc drawKeypoints*(
  image: Image,
  keypoints: openArray[Keypoint],
  normalize = true,
  radiusScale = 1.0,
): pixie.Image =
  ## Render keypoints over `image`: a green circle of radius
  ## `keypoint.scale * radiusScale` plus a red orientation tick.
  ##
  ## This replaces the hand-rolled raster loop from the Python example.
  result = toPixie(image, normalize)
  let ctx = pixie.newContext(result)
  ctx.lineWidth = 1.5
  for kp in keypoints:
    let radius = max(1.0, kp.scale * radiusScale)
    let cx = float32(kp.x)
    let cy = float32(kp.y)
    let r = float32(radius)

    ctx.strokeStyle = pixie.rgb(0, 220, 0)
    ctx.strokeCircle(pixie.Circle(pos: pixie.vec2(cx, cy), radius: r))

    ctx.strokeStyle = pixie.rgb(255, 70, 70)
    ctx.strokeSegment(
      cx,
      cy,
      cx + r * float32(cos(kp.orientation)),
      cy + r * float32(sin(kp.orientation)),
    )

proc saveKeypointsImage*(
  image: Image,
  keypoints: openArray[Keypoint],
  path: string,
  normalize = true,
  radiusScale = 1.0,
) =
  ## Write a keypoint visualization to `path` (see `drawKeypoints`).
  ensureParentDir(path)
  let rendered = drawKeypoints(image, keypoints, normalize, radiusScale)
  try:
    pixie.writeFile(rendered, path)
  except pixie.PixieError as e:
    raise newException(IOError, path & ": " & e.msg, e)
