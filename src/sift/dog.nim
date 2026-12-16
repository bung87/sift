## Difference of Gaussians (DoG) pyramid.
##
## `D(x, y, σ) = L(x, y, kσ) - L(x, y, σ)`, a cheap and accurate
## approximation of the scale-normalized Laplacian of Gaussian.

import ./core

type
  DogScaleStats* = object
    shape*: tuple[h, w: int]
    minVal*, maxVal*, mean*, stdDev*: float64

  DogOctaveStats* = object
    numScales*: int
    scales*: seq[DogScaleStats]

  DogStats* = object
    numOctaves*: int
    octaves*: seq[DogOctaveStats]

proc buildDogOctave*(gaussianOctave: seq[GrayImage]): seq[GrayImage] =
  ## `n` Gaussian images produce `n - 1` DoG images.
  result = @[]
  for i in 0 ..< gaussianOctave.len - 1:
    var dog = initGrayImage(gaussianOctave[i].h, gaussianOctave[i].w)
    for p in 0 ..< dog.data.len:
      dog.data[p] = gaussianOctave[i + 1].data[p] - gaussianOctave[i].data[p]
    result.add dog

proc buildDogPyramid*(gaussianPyramid: seq[seq[GrayImage]]): seq[seq[GrayImage]] =
  ## Build the DoG pyramid from the Gaussian pyramid.
  result = @[]
  for octave in gaussianPyramid:
    result.add buildDogOctave(octave)

proc getDogValue*(
  dogPyramid: seq[seq[GrayImage]],
  octaveIdx, scaleIdx, y, x: int,
): float64 =
  dogPyramid[octaveIdx][scaleIdx][y, x]

proc getDogNeighborhood*(
  dogPyramid: seq[seq[GrayImage]],
  octaveIdx, scaleIdx, y, x: int,
  includeCenter = true,
): seq[float64] =
  ## The 3x3x3 neighbourhood around a DoG sample (27 values, or 26 without
  ## the centre).
  result = @[]
  let octave = dogPyramid[octaveIdx]
  for s in scaleIdx - 1 .. scaleIdx + 1:
    for dy in -1 .. 1:
      for dx in -1 .. 1:
        if not includeCenter and s == scaleIdx and dy == 0 and dx == 0:
          continue
        result.add octave[s][y + dy, x + dx]

proc computeDogStats*(dogPyramid: seq[seq[GrayImage]]): DogStats =
  ## Statistics for debugging/analysis.
  result.numOctaves = dogPyramid.len
  result.octaves = @[]
  for octave in dogPyramid:
    var octaveStats = DogOctaveStats(numScales: octave.len, scales: @[])
    for dog in octave:
      let (lo, hi) = dog.minMax()
      octaveStats.scales.add DogScaleStats(
        shape: (dog.h, dog.w),
        minVal: lo,
        maxVal: hi,
        mean: dog.mean,
        stdDev: dog.stdDev,
      )
    result.octaves.add octaveStats
