## Port of `tests/test_config.py`.

import std/[unittest, options]
import sift

suite "SIFTConfig":
  test "default configuration values":
    let config = newSIFTConfig()
    check config.sigmaInitial == 1.6
    check config.sigmaMin == 0.5
    check config.numOctaves.isNone
    check config.scalesPerOctave == 3
    check config.contrastThreshold == 0.03
    check config.edgeThreshold == 10.0
    check config.adaptiveContrast == false
    check config.maxKeypoints.isNone
    check config.descriptorSize == 128

  test "custom configuration":
    let config = newSIFTConfig(
      sigmaInitial = 2.0, contrastThreshold = 0.05, maxKeypoints = some(500))
    check config.sigmaInitial == 2.0
    check config.contrastThreshold == 0.05
    check config.maxKeypoints.get == 500

  test "validation rejects invalid parameters":
    expect ValueError:
      discard newSIFTConfig(sigmaInitial = -1.0)
    expect ValueError:
      discard newSIFTConfig(contrastThreshold = -0.01)
    expect ValueError:
      discard newSIFTConfig(edgeThreshold = 0.0)
    expect ValueError:
      discard newSIFTConfig(maxKeypoints = some(0))
    expect ValueError:
      discard newSIFTConfig(descriptorClipThreshold = 1.5)
    expect ValueError:
      discard newSIFTConfig(orientationPeakRatio = 0.0)

  test "automatic octave computation":
    let config = newSIFTConfig()
    let octaves512 = config.computeNumOctaves(512, 512)
    let octavesSmall = config.computeNumOctaves(64, 64)
    check octaves512 >= 1
    check octavesSmall < octaves512

    let upscaled = newSIFTConfig(upscaleFirstOctave = true)
    let plain = newSIFTConfig(upscaleFirstOctave = false)
    check upscaled.computeNumOctaves(256, 256) >= plain.computeNumOctaves(256, 256)

  test "explicit numOctaves overrides the image size":
    let config = newSIFTConfig(numOctaves = some(4))
    check config.computeNumOctaves(64, 64) == 4

  test "adaptive contrast threshold":
    let config = newSIFTConfig(contrastThreshold = 0.03, adaptiveContrast = true)
    check abs(config.computeAdaptiveContrastThreshold(0.18) - 0.03) < 0.001
    check config.computeAdaptiveContrastThreshold(0.09) < 0.03
    check config.computeAdaptiveContrastThreshold(0.36) > 0.03
    check config.computeAdaptiveContrastThreshold(0.01) >= 0.01
    check config.computeAdaptiveContrastThreshold(1.0) <= 0.1

  test "non-adaptive threshold is returned unchanged":
    let config = newSIFTConfig(contrastThreshold = 0.07)
    check config.computeAdaptiveContrastThreshold(0.01) == 0.07

  test "configuration copying is value-based":
    var original = newSIFTConfig(sigmaInitial = 1.6, contrastThreshold = 0.03)
    var copy = original
    copy.sigmaInitial = 2.0
    check original.sigmaInitial == 1.6
    check copy.sigmaInitial == 2.0
    check original.contrastThreshold == copy.contrastThreshold

  test "presets":
    let realtime = forRealtime()
    check realtime.maxKeypoints.isSome
    check realtime.scalesPerOctave == 2

    let smallObjects = forSmallObjects()
    check smallObjects.scalesPerOctave > 3
    check smallObjects.upscaleFirstOctave

    let noisy = forNoisyImages()
    check noisy.contrastThreshold > 0.03
    check noisy.denoiseSigma.isSome

    let highPrecision = forHighPrecision()
    check highPrecision.edgeThreshold < 10.0

  test "descriptor size":
    check newSIFTConfig(
      descriptorGridSize = 4, descriptorNumBins = 8).descriptorSize == 128
    check newSIFTConfig(
      descriptorGridSize = 2, descriptorNumBins = 8).descriptorSize == 32

suite "Keypoint and Match":
  test "keypoint creation and accessors":
    let kp = Keypoint(
      x: 100.5, y: 200.3, octave: 1, scale: 3.2,
      orientation: 1.57, response: 0.05)
    check kp.x == 100.5
    check kp.y == 200.3
    check kp.octave == 1
    check kp.scale == 3.2
    check abs(kp.orientation - 1.57) < 0.001
    check kp.response == 0.05

  test "keypoint pt and size":
    let kp = Keypoint(x: 100, y: 200, octave: 0, scale: 1.6,
                      orientation: 0, response: 0.1)
    check kp.pt.x == 100.0
    check kp.pt.y == 200.0
    check kp.size == 3.2

    let kp2 = Keypoint(x: 0, y: 0, octave: 0, scale: 3.0,
                       orientation: 0, response: 0.1)
    check kp2.size == 6.0

  test "match creation":
    let match = Match(queryIdx: 5, trainIdx: 10, distance: 0.5)
    check match.queryIdx == 5
    check match.trainIdx == 10
    check match.distance == 0.5
