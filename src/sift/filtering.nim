## Separable Gaussian filtering.
##
## `scipy.ndimage.gaussian_filter` is the only SciPy function the SIFT
## pipeline depends on, so it is reimplemented here with the same conventions:
##
## * kernel radius `int(truncate * sigma + 0.5)` with `truncate = 4.0`
## * weights `exp(-0.5 * (x / sigma)^2)`, normalized to sum to one
## * `mode='reflect'` boundary handling: `d c b a | a b c d | d c b a`
##
## Matching these details is what keeps the Nim pyramid numerically close to
## the Python one.

import std/math
import ./core

{.emit: """
#include <stddef.h>
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#define FS_HAVE_GCD 1
#else
#define FS_HAVE_GCD 0
#endif
#if defined(_MSC_VER)
#define FS_RESTRICT __restrict
#elif defined(__cplusplus)
#define FS_RESTRICT __restrict
#else
#define FS_RESTRICT restrict
#endif

static void fs_blur_h_row(const double *FS_RESTRICT src,
                          double *FS_RESTRICT dst, int w, int y,
                          int startX, int endX,
                          const double *FS_RESTRICT kern,
                          int kernelLen, int radius) {
  const double *FS_RESTRICT row = src + (size_t)y * (size_t)w;
  double *FS_RESTRICT out = dst + (size_t)y * (size_t)w;
  for (int x = startX; x < endX; x++) {
    double acc = 0.0;
    const double *p = row + x - radius;
    for (int ki = 0; ki < kernelLen; ki++) {
      acc += kern[ki] * p[ki];
    }
    out[x] = acc;
  }
}

/* Horizontal convolution for interior columns. `restrict` lets the C compiler
   auto-vectorise across x; the accumulation order per pixel (kernel taps
   ascending) is unchanged. When `threaded` is non-zero on Apple platforms the
   rows are spread over GCD's worker pool. */
static void fs_blur_h_interior(const double *FS_RESTRICT src,
                               double *FS_RESTRICT dst,
                               int w, int h, int startX, int endX,
                               const double *FS_RESTRICT kern,
                               int kernelLen, int radius, int threaded) {
#if FS_HAVE_GCD
  if (threaded) {
    dispatch_apply((size_t)h, DISPATCH_APPLY_AUTO, ^(size_t y) {
      fs_blur_h_row(src, dst, w, (int)y, startX, endX, kern, kernelLen, radius);
    });
    return;
  }
#else
  (void)threaded;
#endif
  for (int y = 0; y < h; y++) {
    fs_blur_h_row(src, dst, w, y, startX, endX, kern, kernelLen, radius);
  }
}

static void fs_blur_v_row(const double *FS_RESTRICT tmp,
                          double *FS_RESTRICT out, int w, int y,
                          const double *FS_RESTRICT kern, int kernelLen,
                          const int *FS_RESTRICT rowOff) {
  double *FS_RESTRICT dst = out + (size_t)y * (size_t)w;
  const int *ro = rowOff + (size_t)y * (size_t)kernelLen;
  for (int x = 0; x < w; x++) {
    dst[x] = 0.0;
  }
  for (int ki = 0; ki < kernelLen; ki++) {
    const double kw = kern[ki];
    const double *FS_RESTRICT srcRow = tmp + ro[ki];
    for (int x = 0; x < w; x++) {
      dst[x] += kw * srcRow[x];
    }
  }
}

/* Vertical convolution using per-row reflected source offsets. */
static void fs_blur_vertical(const double *FS_RESTRICT tmp,
                             double *FS_RESTRICT out,
                             int w, int h,
                             const double *FS_RESTRICT kern, int kernelLen,
                             const int *FS_RESTRICT rowOff, int threaded) {
#if FS_HAVE_GCD
  if (threaded) {
    dispatch_apply((size_t)h, DISPATCH_APPLY_AUTO, ^(size_t y) {
      fs_blur_v_row(tmp, out, w, (int)y, kern, kernelLen, rowOff);
    });
    return;
  }
#else
  (void)threaded;
#endif
  for (int y = 0; y < h; y++) {
    fs_blur_v_row(tmp, out, w, y, kern, kernelLen, rowOff);
  }
}
""".}

proc fsBlurHInterior(src, dst: ptr UncheckedArray[float64], w, h, startX, endX: cint,
    kern: ptr UncheckedArray[float64], kernelLen, radius, threaded: cint)
    {.importc: "fs_blur_h_interior", nodecl.}
proc fsBlurVertical(tmp, dst: ptr UncheckedArray[float64], w, h: cint,
    kern: ptr UncheckedArray[float64], kernelLen: cint,
    rowOff: ptr int32, threaded: cint)
    {.importc: "fs_blur_vertical", nodecl.}

func reflectIndex*(index, length: int): int =
  ## Half-sample symmetric ("reflect") index mapping used by SciPy.
  if length <= 1:
    return 0
  result = index
  while result < 0 or result >= length:
    if result < 0:
      result = -result - 1
    else:
      result = 2 * length - result - 1

proc gaussianKernel1d*(sigma: float64, size: int = 0): seq[float64] =
  ## Create a normalized 1D Gaussian kernel.
  ##
  ## When `size` is 0 the kernel spans `ceil(6 * sigma)` samples (99.7% of the
  ## distribution) and is forced to an odd length.
  if sigma <= 0.0:
    return @[1.0]

  var n = size
  if n <= 0:
    n = int(ceil(sigma * 6.0))
    if n mod 2 == 0:
      inc n
  if n < 3:
    n = 3

  result = newSeq[float64](n)
  let mid = float64(n - 1) / 2.0
  var total = 0.0
  for i in 0 ..< n:
    let x = float64(i) - mid
    result[i] = exp(-(x * x) / (2.0 * sigma * sigma))
    total += result[i]
  for i in 0 ..< n:
    result[i] /= total

proc gaussianFilter*(image: GrayImage, sigma: float64, threaded = false): GrayImage =
  ## Gaussian blur with separable 1D convolutions and reflect boundaries.
  ##
  ## `O(H * W * K)` instead of `O(H * W * K^2)` for a full 2D convolution.
  if sigma < 0.01:
    return image.clone()

  # SciPy default: truncate = 4.0
  let radius = int(4.0 * sigma + 0.5)
  if radius == 0:
    return image.clone()

  let kernelLen = 2 * radius + 1
  var kernel = newSeq[float64](kernelLen)
  var total = 0.0
  for i in 0 ..< kernelLen:
    let x = float64(i - radius)
    kernel[i] = exp(-0.5 * (x / sigma) * (x / sigma))
    total += kernel[i]
  for i in 0 ..< kernelLen:
    kernel[i] /= total

  let w = image.w
  let h = image.h
  let srcData = image.data
  let src = cast[ptr UncheckedArray[float64]](unsafeAddr srcData[0])
  let kern = cast[ptr UncheckedArray[float64]](unsafeAddr kernel[0])

  var tmp = newSeqUninit[float64](w * h)
  let tmpPtr = cast[ptr UncheckedArray[float64]](addr tmp[0])

  # Reflected indices are only needed for border columns/rows. Each pixel
  # accumulates kernel taps in ascending order over a small register block,
  # keeping the result bit-identical to the straightforward scalar loop.
  var reflX = newSeq[int32](kernelLen * w)
  for ki in 0 ..< kernelLen:
    let k = ki - radius
    for x in 0 ..< w:
      reflX[ki * w + x] = int32(reflectIndex(x + k, w))
  let reflXPtr = cast[ptr UncheckedArray[int32]](unsafeAddr reflX[0])
  let startX = min(radius, w)
  let endX = max(startX, w - radius)
  let useThreads = cint(if threaded: 1 else: 0)

  # Interior columns are convolved in one vectorised C pass; the reflected
  # borders stay in Nim.
  if startX < endX:
    fsBlurHInterior(src, tmpPtr, cint(w), cint(h), cint(startX), cint(endX),
        kern, cint(kernelLen), cint(radius), useThreads)
  for y in 0 ..< h:
    let row = y * w
    for x in 0 ..< startX:
      var acc = 0.0
      for ki in 0 ..< kernelLen:
        acc += kern[ki] * src[row + reflXPtr[ki * w + x]]
      tmpPtr[row + x] = acc
    for x in endX ..< w:
      var acc = 0.0
      for ki in 0 ..< kernelLen:
        acc += kern[ki] * src[row + reflXPtr[ki * w + x]]
      tmpPtr[row + x] = acc

  result = GrayImage(h: h, w: w, data: newSeqUninit[float64](w * h))
  let outPtr = cast[ptr UncheckedArray[float64]](addr result.data[0])
  var rowOff = newSeq[int32](h * kernelLen)
  for y in 0 ..< h:
    for ki in 0 ..< kernelLen:
      rowOff[y * kernelLen + ki] =
        int32(reflectIndex(y + ki - radius, h) * w)
  fsBlurVertical(tmpPtr, outPtr, cint(w), cint(h), kern, cint(kernelLen),
      addr rowOff[0], useThreads)
