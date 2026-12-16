## Basic SIFT keypoint detection example.
##
## Port of `examples/basic_detection.py`.  Builds a synthetic image with
## blobs and corners, runs SIFT and prints keypoint statistics.
##
## Run with:  nimble example
##        or: nim c -r --path:src examples/basic_detection.nim

import std/[math, strformat]
import sift

proc createTestImage(size = 256): Image =
  ## Blobs at several scales plus a checkerboard corner region.
  result = initImage(size, size)
  let quarter = size div 4
  let threeQuarters = 3 * size div 4
  let half = size div 2

  for y in 0 ..< size:
    for x in 0 ..< size:
      let fx = float64(x)
      let fy = float64(y)

      # Large, medium and small Gaussian blobs.
      let d1x = fx - float64(quarter)
      let d1y = fy - float64(quarter)
      let d2x = fx - float64(threeQuarters)
      let d2y = fy - float64(quarter)
      let d3x = fx - float64(half)
      let d3y = fy - float64(threeQuarters)

      var value = exp(-(d1x * d1x + d1y * d1y) / (2.0 * 30.0 * 30.0))
      value += 0.8 * exp(-(d2x * d2x + d2y * d2y) / (2.0 * 15.0 * 15.0))
      value += 0.6 * exp(-(d3x * d3x + d3y * d3y) / (2.0 * 8.0 * 8.0))

      # Checkerboard region (strong corners).
      let checkerSize = 20
      for i in 0 .. 2:
        for j in 0 .. 2:
          if (i + j) mod 2 == 0:
            let xStart = half - 30 + i * checkerSize
            let yStart = quarter - 30 + j * checkerSize
            if x >= xStart and x < xStart + checkerSize and
               y >= yStart and y < yStart + checkerSize:
              value += 0.5
      result[y, x] = value

  let (lo, hi) = result.minMax()
  let range = max(hi - lo, 1e-12)
  for i in 0 ..< result.data.len:
    result.data[i] = (result.data[i] - lo) / range

proc drawKeypoints(image: Image, keypoints: seq[Keypoint]): Image =
  ## Cheap raster visualization: white circles + orientation ticks.
  result = image.clone()
  for kp in keypoints:
    let cx = int(kp.x)
    let cy = int(kp.y)
    let radius = max(1, int(kp.scale))
    for angleStep in 0 ..< 360:
      let angle = float64(angleStep) * PI / 180.0
      let x = cx + int(round(float64(radius) * cos(angle)))
      let y = cy + int(round(float64(radius) * sin(angle)))
      if x >= 0 and x < result.w and y >= 0 and y < result.h:
        result[y, x] = 1.0
    let tipX = cx + int(round(float64(radius) * cos(kp.orientation)))
    let tipY = cy + int(round(float64(radius) * sin(kp.orientation)))
    if tipX >= 0 and tipX < result.w and tipY >= 0 and tipY < result.h:
      result[tipY, tipX] = 0.0

proc report(name: string, keypoints: seq[Keypoint]) =
  if keypoints.len == 0:
    echo &"   {name}: no keypoints"
    return
  var minScale = Inf
  var maxScale = -Inf
  var minResponse = Inf
  var maxResponse = -Inf
  for kp in keypoints:
    minScale = min(minScale, kp.scale)
    maxScale = max(maxScale, kp.scale)
    minResponse = min(minResponse, kp.response)
    maxResponse = max(maxResponse, kp.response)
  echo &"   {name}: {keypoints.len} keypoints"
  echo &"      scale:    [{minScale:.2f}, {maxScale:.2f}]"
  echo &"      response: [{minResponse:.4f}, {maxResponse:.4f}]"

proc main() =
  echo "============================================================"
  echo "SIFT keypoint detection example (Nim)"
  echo "============================================================"

  echo "\n1. Creating test image..."
  let image = createTestImage(256)
  echo &"   Image: {image.w}x{image.h}"

  echo "\n2. Detecting with the default configuration..."
  let detector = initSIFT()
  let (keypoints, descriptors) = detector.detectAndCompute(image)
  let dim = if descriptors.len > 0: descriptors[0].len else: 0
  echo &"   {keypoints.len} keypoints, descriptors: {descriptors.len}x{dim}"
  report("default", keypoints)

  echo "\n3. Presets..."
  let (realtime, _) = initSIFT(forRealtime()).detectAndCompute(image)
  report("realtime", realtime)
  let (precise, _) = initSIFT(forHighPrecision()).detectAndCompute(image)
  report("high precision", precise)
  let (smallObjects, _) = initSIFT(forSmallObjects()).detectAndCompute(image)
  report("small objects", smallObjects)

  echo "\n4. Self-matching..."
  let selfMatches = detector.match(descriptors, descriptors)
  echo &"   {selfMatches.len} matches"
  if selfMatches.len > 0:
    var allIdentical = true
    for m in selfMatches:
      if m.queryIdx != m.trainIdx and m.distance > 0.01:
        allIdentical = false
    echo &"   all matches are self-matches: {allIdentical}"

  echo "\n5. Writing visualization..."
  saveImage(drawKeypoints(image, keypoints), "keypoints_output.pgm")
  echo "   wrote keypoints_output.pgm"

  echo "\nDone."

when isMainModule:
  main()
