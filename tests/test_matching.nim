## Descriptor matching tests (brute force, ratio test, cross-check).

import std/[unittest, math]
import sift

suite "Distance computation":
  test "distance matrix shape and properties":
    let a = @[@[1.0, 0.0], @[0.0, 1.0]]
    let b = @[@[1.0, 0.0], @[0.0, 1.0], @[2.0, 2.0]]
    let distances = computeDistances(a, b)
    check distances.len == 2
    check distances[0].len == 3
    check distances[0][0] == 0.0
    check distances[1][1] == 0.0
    check abs(distances[0][1] - sqrt(2.0)) < 1e-12

  test "empty inputs":
    check computeDistances(@[], @[@[1.0]]).len == 0
    check computeDistances(@[@[1.0]], @[]).len == 0

suite "Brute-force matching":
  test "finds the nearest descriptor":
    let query = @[@[1.0, 0.0, 0.0]]
    let train = @[@[0.0, 1.0, 0.0], @[1.0, 0.0, 0.0], @[0.0, 0.0, 1.0]]
    let matches = bruteForceMatch(query, train)
    check matches.len == 1
    check matches[0].queryIdx == 0
    check matches[0].trainIdx == 1
    check matches[0].distance == 0.0

  test "empty train set":
    check bruteForceMatch(@[@[1.0]], @[]).len == 0

suite "KNN matching":
  test "returns the k best sorted by distance":
    let query = @[@[0.0, 0.0]]
    let train = @[@[5.0, 0.0], @[1.0, 0.0], @[2.0, 0.0]]
    let matches = knnMatch(query, train, k = 2)
    check matches.len == 1
    check matches[0].len == 2
    check matches[0][0].trainIdx == 1
    check matches[0][0].distance == 1.0
    check matches[0][1].trainIdx == 2
    check matches[0][1].distance == 2.0

  test "k is capped by the number of training descriptors":
    let query = @[@[0.0]]
    let train = @[@[1.0]]
    check knnMatch(query, train, k = 5)[0].len == 1

suite "Ratio test":
  test "accepts a distinctive match":
    let knn = @[@[(queryIdx: 0, trainIdx: 0, distance: 0.1),
                  (queryIdx: 0, trainIdx: 1, distance: 1.0)]]
    let kept = ratioTest(knn, 0.75)
    check kept.len == 1
    check kept[0].trainIdx == 0

  test "rejects an ambiguous match":
    let knn = @[@[(queryIdx: 0, trainIdx: 0, distance: 1.0),
                  (queryIdx: 0, trainIdx: 1, distance: 1.1)]]
    check ratioTest(knn, 0.75).len == 0

  test "ignores rows with fewer than two candidates":
    let knn = @[@[(queryIdx: 0, trainIdx: 0, distance: 0.1)]]
    check ratioTest(knn, 0.75).len == 0

  test "handles zero second-best distance":
    let knn = @[@[(queryIdx: 0, trainIdx: 0, distance: 0.0),
                  (queryIdx: 0, trainIdx: 1, distance: 0.0)]]
    check ratioTest(knn, 0.75).len == 0

suite "Cross-check":
  test "keeps mutual matches":
    let forward = @[(queryIdx: 0, trainIdx: 1, distance: 0.1)]
    let reverse = @[(queryIdx: 1, trainIdx: 0, distance: 0.1)]
    let checked = crossCheckMatches(forward, reverse)
    check checked.len == 1
    check checked[0].trainIdx == 1

  test "drops one-sided matches":
    let forward = @[(queryIdx: 0, trainIdx: 1, distance: 0.1)]
    let reverse = @[(queryIdx: 1, trainIdx: 2, distance: 0.1)]
    check crossCheckMatches(forward, reverse).len == 0

suite "Descriptor matching":
  test "matches an identical set to itself":
    let descriptors = @[
      @[1.0, 0.0, 0.0],
      @[0.0, 1.0, 0.0],
      @[0.0, 0.0, 1.0],
    ]
    let matches = matchDescriptors(descriptors, descriptors)
    check matches.len == 3
    for match in matches:
      check match.queryIdx == match.trainIdx
      check match.distance < 1e-9

  test "cross-checked self matching":
    let descriptors = @[
      @[1.0, 0.0, 0.0],
      @[0.0, 1.0, 0.0],
      @[0.0, 0.0, 1.0],
    ]
    let matches = matchDescriptors(descriptors, descriptors, crossCheck = true)
    check matches.len == 3
    for match in matches:
      check match.queryIdx == match.trainIdx

  test "a stricter ratio yields fewer matches":
    let query = @[@[1.0, 0.0], @[0.0, 1.0]]
    let train = @[@[1.0, 0.1], @[0.9, 0.2], @[0.0, 1.0]]
    let loose = matchDescriptors(query, train, ratioThreshold = 0.9)
    let strict = matchDescriptors(query, train, ratioThreshold = 0.5)
    check strict.len <= loose.len

  test "empty inputs":
    check matchDescriptors(@[], @[@[1.0]]).len == 0
    check matchDescriptors(@[@[1.0]], @[]).len == 0

suite "Match utilities":
  test "filter by distance":
    let matches = @[
      Match(queryIdx: 0, trainIdx: 0, distance: 0.1),
      Match(queryIdx: 1, trainIdx: 1, distance: 0.5),
      Match(queryIdx: 2, trainIdx: 2, distance: 0.9),
    ]
    let filtered = filterMatchesByDistance(matches, 0.5)
    check filtered.len == 2

  test "sort by distance":
    let matches = @[
      Match(queryIdx: 0, trainIdx: 0, distance: 0.9),
      Match(queryIdx: 1, trainIdx: 1, distance: 0.1),
      Match(queryIdx: 2, trainIdx: 2, distance: 0.5),
    ]
    let sorted = sortMatchesByDistance(matches)
    check sorted[0].distance == 0.1
    check sorted[1].distance == 0.5
    check sorted[2].distance == 0.9

  test "match score":
    check computeMatchScore(@[]) == 0.0
    let good = @[Match(queryIdx: 0, trainIdx: 0, distance: 0.1)]
    let bad = @[Match(queryIdx: 0, trainIdx: 0, distance: 1.0)]
    check computeMatchScore(good) > computeMatchScore(bad)
