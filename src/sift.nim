## SIFT — Scale-Invariant Feature Transform.
##
## A dependency-free Nim port of
## https://github.com/DataEdd/SIFT (pure NumPy/SciPy implementation).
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
## `image` is a `sift.Image` (float64 grayscale, indexed `image[y, x]`).
## Use `loadImage` for PGM/PPM files, `toGrayscale` for interleaved RGB
## buffers, and `preprocess` to normalize pixel values.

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
  io,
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
  template_library,
  io
