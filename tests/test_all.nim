## Complete test suite.  Run with `nimble test`.

{.push warning[UnusedImport]: off.}
import ./[
  testutils,
  test_config,
  test_preprocessing,
  test_gaussian,
  test_dog,
  test_keypoints,
  test_matching,
  test_sift,
  test_template_library,
  test_pnm,
  test_io,
  test_pixie_io,
  test_parity,
]

{.pop.}
