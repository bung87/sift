## Shared numeric primitives for the SIFT implementation.
##
## The original Python project relies on NumPy arrays.  This port keeps a
## deliberately small, dependency-free image type instead: a flat
## `seq[float64]` plus width/height, indexed as `image[y, x]`.
##
## Keeping this layer explicit (instead of pulling in a tensor library) makes
## the algorithm itself as readable as the reference implementation.

import std/math

type
  GrayImage* = object
    ## Dense grayscale image in row-major order, `data[y * w + x]`.
    h*, w*: int
    data*: seq[float64]

  Vec3* = array[3, float64]
  Mat3* = array[3, array[3, float64]]

const
  TwoPi* = 2.0 * PI

proc initGrayImage*(height, width: int): GrayImage =
  doAssert height > 0 and width > 0, "image dimensions must be positive"
  GrayImage(h: height, w: width, data: newSeq[float64](height * width))

proc initGrayImage*(data: openArray[float64], height, width: int): GrayImage =
  doAssert data.len == height * width, "data length does not match dimensions"
  GrayImage(h: height, w: width, data: @data)

proc initGrayImage*(data: openArray[uint8], height, width: int): GrayImage =
  doAssert data.len == height * width, "data length does not match dimensions"
  result = initGrayImage(height, width)
  for i in 0 ..< data.len:
    result.data[i] = float64(data[i])

proc initGrayImage*(data: openArray[int], height, width: int): GrayImage =
  doAssert data.len == height * width, "data length does not match dimensions"
  result = initGrayImage(height, width)
  for i in 0 ..< data.len:
    result.data[i] = float64(data[i])

proc width*(img: GrayImage): int {.inline.} = img.w
proc height*(img: GrayImage): int {.inline.} = img.h

proc `[]`*(img: GrayImage, y, x: int): float64 {.inline.} =
  img.data[y * img.w + x]

proc `[]=`*(img: var GrayImage, y, x: int, value: float64) {.inline.} =
  img.data[y * img.w + x] = value

proc clone*(img: GrayImage): GrayImage =
  GrayImage(h: img.h, w: img.w, data: img.data)

proc fill*(img: var GrayImage, value: float64) =
  for i in 0 ..< img.data.len:
    img.data[i] = value

proc minMax*(img: GrayImage): tuple[min, max: float64] =
  result = (Inf, -Inf)
  for v in img.data:
    if v < result.min: result.min = v
    if v > result.max: result.max = v

proc mean*(img: GrayImage): float64 =
  var total = 0.0
  for v in img.data: total += v
  total / float64(img.data.len)

proc stdDev*(img: GrayImage): float64 =
  ## Population standard deviation (matches NumPy's default, `ddof=0`).
  if img.data.len == 0: return 0.0
  let mu = img.mean
  var total = 0.0
  for v in img.data:
    let d = v - mu
    total += d * d
  sqrt(total / float64(img.data.len))

proc dot*(a, b: Vec3): float64 {.inline.} =
  a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

proc norm*(a: Vec3): float64 {.inline.} = sqrt(a.dot(a))

proc solve3*(a: Mat3, b: Vec3, x: var Vec3): bool =
  ## Solve `a * x = b` with partial pivoting.
  ##
  ## Returns false when the system is singular (the NumPy reference raises
  ## `LinAlgError` in that case and the keypoint is rejected).
  var m = a
  var rhs = b

  for col in 0 ..< 3:
    var pivot = col
    for row in col + 1 ..< 3:
      if abs(m[row][col]) > abs(m[pivot][col]):
        pivot = row

    if m[pivot][col] == 0.0:
      return false

    if pivot != col:
      swap(m[pivot], m[col])
      swap(rhs[pivot], rhs[col])

    for row in col + 1 ..< 3:
      let factor = m[row][col] / m[col][col]
      for k in col ..< 3:
        m[row][k] -= factor * m[col][k]
      rhs[row] -= factor * rhs[col]

  for row in countdown(2, 0):
    var s = rhs[row]
    for k in row + 1 ..< 3:
      s -= m[row][k] * x[k]
    x[row] = s / m[row][row]

  true

func roundHalfEven*(x: float64): float64 =
  ## Round half to even, matching `np.round` / Python's `round`.
  ##
  ## The reference implementation uses `np.round` for sub-pixel offsets and
  ## image sampling; matching its tie-breaking keeps coordinates in sync.
  let f = floor(x)
  let diff = x - f
  if diff < 0.5: return f
  if diff > 0.5: return f + 1.0
  if (int64(f) and 1'i64) == 0: f else: f + 1.0

func wrap2Pi*(x: float64): float64 =
  ## Reduce an angle to `[0, 2π)`.
  result = x - floor(x / TwoPi) * TwoPi
  if result < 0.0: result += TwoPi
  if result >= TwoPi: result = 0.0

func clampf*(x, lo, hi: float64): float64 {.inline.} =
  min(max(x, lo), hi)

func isFinite*(x: float64): bool {.inline.} =
  x.classify in {fcNormal, fcSubnormal, fcZero}

proc argMin*(values: openArray[float64]): int =
  ## Index of the first smallest value (`np.argmin` semantics).
  doAssert values.len > 0
  result = 0
  for i in 1 ..< values.len:
    if values[i] < values[result]:
      result = i

iterator flatIndex*(img: GrayImage): int {.inline.} =
  for i in 0 ..< img.data.len:
    yield i
