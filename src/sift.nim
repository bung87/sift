## SIFT — Scale-Invariant Feature Transform.
##
## A Nim port of https://github.com/DataEdd/SIFT (pure NumPy/SciPy
## implementation).  The numerical pipeline is dependency-free; image
## decoding/encoding is delegated to pixie, with a netpbm fallback.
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
## Use `loadImage` for image files (netpbm/PNG/JPEG/BMP/GIF/QOI),
## `toGrayscale` for interleaved RGB buffers, and `preprocess` to normalize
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
  pnm,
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
  pnm,
  io
