## SIFT — Scale-Invariant Feature Transform.
##
## A Nim port of https://github.com/DataEdd/SIFT (pure NumPy/SciPy
## implementation).  The numerical pipeline is dependency-free and works on
## `GrayImage` (float64) or raw pixel buffers; image decoding and encoding are
## left to the caller.
##
## Quick start:
##
## ```nim
## import sift
##
## let detector = initSIFT()
## let (keypoints, descriptors) = detector.detectAndCompute(image)
## ```
##
## `image` is a `sift.GrayImage` (float64 grayscale, indexed `image[y, x]`).
## `toGrayscale` converts interleaved RGB buffers and `preprocess` normalizes
## pixel values.

import sift/[
  core,
  config,
  filtering,
  preprocessing,
  gaussian,
  dog,
  keypoints,
  orientation,
  descriptors,
  matching,
  sift,
  template_library,
]

export
  core,
  config,
  filtering,
  preprocessing,
  gaussian,
  dog,
  keypoints,
  orientation,
  descriptors,
  matching,
  sift,
  template_library
