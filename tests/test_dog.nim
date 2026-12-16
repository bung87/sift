## Port of `tests/test_dog.py` (DoG pyramid behaviour).

import std/[unittest]
import sift
import ./testutils

suite "DoG octave":
  test "differences adjacent Gaussian levels":
    let a = initGrayImage([1.0, 2.0, 3.0, 4.0], 2, 2)
    let b = initGrayImage([2.0, 4.0, 6.0, 8.0], 2, 2)
    let c = initGrayImage([4.0, 8.0, 12.0, 16.0], 2, 2)

    let dog = buildDogOctave(@[a, b, c])
    check dog.len == 2
    check dog[0][0, 0] == 1.0
    check dog[0][1, 1] == 4.0
    check dog[1][0, 0] == 2.0
    check dog[1][1, 1] == 8.0

  test "single Gaussian image yields no DoG images":
    let image = initGrayImage(4, 4)
    check buildDogOctave(@[image]).len == 0

suite "DoG pyramid":
  test "one DoG octave per Gaussian octave":
    let image = blobImage(64)
    let (gaussian, _) = buildGaussianPyramid(image, newSIFTConfig())
    let dog = buildDogPyramid(gaussian)
    check dog.len == gaussian.len
    for i in 0 ..< gaussian.len:
      check dog[i].len == gaussian[i].len - 1

  test "values are Gaussian differences":
    let image = blobImage(64)
    let (gaussian, _) = buildGaussianPyramid(image, newSIFTConfig())
    let dog = buildDogPyramid(gaussian)
    for y in 0 ..< 8:
      for x in 0 ..< 8:
        let expected = gaussian[0][1][y, x] - gaussian[0][0][y, x]
        check approx(dog[0][0][y, x], expected, 1e-12)

suite "DoG accessors":
  test "getDogValue":
    var a = initGrayImage(3, 3)
    var b = initGrayImage(3, 3)
    b.fill(0.5)
    let pyramid = @[@[a, b]]
    check getDogValue(pyramid, 0, 1, 1, 1) == 0.5

  test "getDogNeighborhood includes 27 samples":
    let image = initGrayImage(4, 4)
    let pyramid = @[@[image, image, image]]
    let neighbourhood = getDogNeighborhood(pyramid, 0, 1, 2, 2)
    check neighbourhood.len == 27

  test "getDogNeighborhood excludes the centre when asked":
    let image = initGrayImage(4, 4)
    let pyramid = @[@[image, image, image]]
    let neighbourhood = getDogNeighborhood(
      pyramid, 0, 1, 2, 2, includeCenter = false)
    check neighbourhood.len == 26

  test "neighbourhood values follow scale/y/x order":
    var below = initGrayImage(3, 3)
    var centre = initGrayImage(3, 3)
    var above = initGrayImage(3, 3)
    below.fill(1.0)
    centre.fill(2.0)
    above.fill(3.0)
    let pyramid = @[@[below, centre, above]]
    let values = getDogNeighborhood(pyramid, 0, 1, 1, 1)
    check values[0] == 1.0
    check values[9] == 2.0
    check values[18] == 3.0

suite "DoG statistics":
  test "summarizes every octave and scale":
    let image = blobImage(32)
    let (gaussian, _) = buildGaussianPyramid(image, newSIFTConfig())
    let dog = buildDogPyramid(gaussian)
    let stats = computeDogStats(dog)
    check stats.numOctaves == dog.len
    check stats.octaves.len == dog.len
    for i in 0 ..< dog.len:
      check stats.octaves[i].numScales == dog[i].len
      check stats.octaves[i].scales.len == dog[i].len
      for j in 0 ..< dog[i].len:
        check stats.octaves[i].scales[j].shape.h == dog[i][j].h
        check stats.octaves[i].scales[j].shape.w == dog[i][j].w
