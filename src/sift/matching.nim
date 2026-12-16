## Descriptor matching.
##
## * brute-force L2 nearest neighbours
## * Lowe's ratio test (`d1 / d2 < τ`) to reject ambiguous matches
## * optional mutual-best cross-check
##
## Brute force is O(N * M * D), exactly like the reference implementation.
## It stays readable; production systems would use a KD-tree or LSH.

import std/[math, algorithm, tables]
import ./config

type
  DescriptorSet* = seq[seq[float64]]
  RawMatch* = tuple[queryIdx, trainIdx: int, distance: float64]

proc computeDistances*(descriptors1, descriptors2: DescriptorSet): seq[seq[float64]] =
  ## Full L2 distance matrix, shape (N, M).
  ##
  ## Uses `||a - b||² = ||a||² + ||b||² - 2<a,b>` for speed.
  if descriptors1.len == 0 or descriptors2.len == 0:
    return @[]

  let dim = descriptors1[0].len
  doAssert descriptors2[0].len == dim, "descriptor dimensions do not match"

  var norm1 = newSeq[float64](descriptors1.len)
  for i in 0 ..< descriptors1.len:
    var s = 0.0
    for v in descriptors1[i]: s += v * v
    norm1[i] = s

  var norm2 = newSeq[float64](descriptors2.len)
  for j in 0 ..< descriptors2.len:
    var s = 0.0
    for v in descriptors2[j]: s += v * v
    norm2[j] = s

  result = newSeq[seq[float64]](descriptors1.len)
  for i in 0 ..< descriptors1.len:
    result[i] = newSeq[float64](descriptors2.len)
    for j in 0 ..< descriptors2.len:
      var dotProduct = 0.0
      let a = descriptors1[i]
      let b = descriptors2[j]
      for k in 0 ..< dim:
        dotProduct += a[k] * b[k]
      let sq = max(norm1[i] + norm2[j] - 2.0 * dotProduct, 0.0)
      result[i][j] = sqrt(sq)

proc bruteForceMatch*(descriptors1, descriptors2: DescriptorSet): seq[RawMatch] =
  ## Best match for each query descriptor.
  if descriptors1.len == 0 or descriptors2.len == 0:
    return @[]

  let distances = computeDistances(descriptors1, descriptors2)
  result = @[]
  for i in 0 ..< descriptors1.len:
    var bestIdx = 0
    var bestDist = distances[i][0]
    for j in 1 ..< descriptors2.len:
      if distances[i][j] < bestDist:
        bestDist = distances[i][j]
        bestIdx = j
    result.add (i, bestIdx, bestDist)

proc knnMatch*(
  descriptors1, descriptors2: DescriptorSet,
  k = 2,
): seq[seq[RawMatch]] =
  ## The `k` best matches for every query descriptor, sorted by distance.
  if descriptors1.len == 0 or descriptors2.len == 0:
    return @[]

  let distances = computeDistances(descriptors1, descriptors2)
  let kk = min(k, descriptors2.len)

  result = @[]
  for i in 0 ..< descriptors1.len:
    var bestIdx = newSeq[int](kk)
    var bestDist = newSeq[float64](kk)
    for j in 0 ..< kk:
      bestDist[j] = Inf

    for j in 0 ..< descriptors2.len:
      let dist = distances[i][j]
      if dist < bestDist[kk - 1]:
        var pos = kk - 1
        while pos > 0 and bestDist[pos - 1] > dist:
          bestDist[pos] = bestDist[pos - 1]
          bestIdx[pos] = bestIdx[pos - 1]
          dec pos
        bestDist[pos] = dist
        bestIdx[pos] = j

    var row: seq[RawMatch] = @[]
    for j in 0 ..< kk:
      row.add (i, bestIdx[j], bestDist[j])
    result.add row

proc ratioTest*(
  knnMatches: seq[seq[RawMatch]],
  ratioThreshold = 0.75,
): seq[RawMatch] =
  ## Lowe's ratio test: keep `d1 / d2 < ratioThreshold`.
  result = @[]
  for queryMatches in knnMatches:
    if queryMatches.len < 2:
      continue
    let best = queryMatches[0]
    let secondBest = queryMatches[1]
    if secondBest.distance < 1e-10:
      continue
    if best.distance / secondBest.distance < ratioThreshold:
      result.add best

proc crossCheckMatches*(
  matches12, matches21: seq[RawMatch],
): seq[RawMatch] =
  ## Keep only mutually best matches.
  var reverseLookup = initTable[int, int]()
  for m in matches21:
    reverseLookup[m.queryIdx] = m.trainIdx

  result = @[]
  for m in matches12:
    if reverseLookup.hasKey(m.trainIdx) and
       reverseLookup[m.trainIdx] == m.queryIdx:
      result.add m

proc matchDescriptors*(
  descriptors1, descriptors2: DescriptorSet,
  ratioThreshold = 0.75,
  crossCheck = false,
): seq[Match] =
  ## Ratio-tested matching, optionally cross-checked.
  if descriptors1.len == 0 or descriptors2.len == 0:
    return @[]

  let knn = knnMatch(descriptors1, descriptors2, k = 2)
  var good = ratioTest(knn, ratioThreshold)

  if crossCheck:
    let knn21 = knnMatch(descriptors2, descriptors1, k = 2)
    let good21 = ratioTest(knn21, ratioThreshold)
    good = crossCheckMatches(good, good21)

  result = @[]
  for m in good:
    result.add Match(queryIdx: m.queryIdx, trainIdx: m.trainIdx, distance: m.distance)

proc filterMatchesByDistance*(matches: seq[Match], maxDistance: float64): seq[Match] =
  ## Keep matches no farther than `maxDistance`.
  result = @[]
  for m in matches:
    if m.distance <= maxDistance:
      result.add m

proc sortMatchesByDistance*(matches: seq[Match]): seq[Match] =
  ## Best (smallest distance) first.
  result = matches
  result.sort(proc(a, b: Match): int = cmp(a.distance, b.distance))

proc computeMatchScore*(matches: seq[Match]): float64 =
  ## Mean of `1 / (distance + ε)`; higher is better.
  if matches.len == 0:
    return 0.0

  var inverseSum = 0.0
  for m in matches:
    inverseSum += 1.0 / (m.distance + 1e-6)
  inverseSum / float64(matches.len)
