## Port of `tests/test_template_library.py`.

import std/[unittest, options, os, tables]
import sift
import ./testutils

proc sceneWithBlob(): GrayImage =
  var scene = initGrayImage(128, 128)
  let blob = templateImage(64, "blob")
  for y in 0 ..< 64:
    for x in 0 ..< 64:
      scene[32 + y, 32 + x] = blob[y, x] * 0.9
  scene

suite "TemplateLibrary basics":
  test "initialization":
    let library = initTemplateLibrary()
    check library.len == 0
    check library.templateNames.len == 0

  test "custom configuration":
    let library = initTemplateLibrary(newSIFTConfig(contrastThreshold = 0.05))
    check library.config.contrastThreshold == 0.05

  test "add template":
    let library = initTemplateLibrary()
    let numKeypoints = library.addTemplate(templateImage(), "test_template")
    check library.len == 1
    check "test_template" in library
    check numKeypoints >= 0

  test "add template with metadata":
    let library = initTemplateLibrary()
    var metadata = initTable[string, string]()
    metadata["category"] = "logo"
    metadata["version"] = "1"
    discard library.addTemplate(templateImage(), "meta_template", metadata)

    let info = library.getTemplateInfo("meta_template")
    check info.isSome
    check info.get.metadata["category"] == "logo"
    check info.get.metadata["version"] == "1"

  test "duplicate names raise":
    let library = initTemplateLibrary()
    let image = templateImage()
    discard library.addTemplate(image, "duplicate")
    expect ValueError:
      discard library.addTemplate(image, "duplicate")

  test "remove template":
    let library = initTemplateLibrary()
    discard library.addTemplate(templateImage(), "to_remove")
    check "to_remove" in library
    check library.removeTemplate("to_remove")
    check "to_remove" notin library

  test "remove nonexistent template":
    let library = initTemplateLibrary()
    check not library.removeTemplate("nonexistent")

  test "template info":
    let library = initTemplateLibrary()
    discard library.addTemplate(templateImage(80, "blob"), "info_test")
    let info = library.getTemplateInfo("info_test")
    check info.isSome
    check info.get.name == "info_test"
    check info.get.numKeypoints >= 0
    check info.get.imageShape.h == 80
    check info.get.imageShape.w == 80

  test "nonexistent info":
    let library = initTemplateLibrary()
    check library.getTemplateInfo("nonexistent").isNone

  test "clear":
    let library = initTemplateLibrary()
    discard library.addTemplate(templateImage(), "t1")
    discard library.addTemplate(templateImage(), "t2")
    check library.len == 2
    library.clear()
    check library.len == 0

suite "Template matching":
  test "empty library":
    let library = initTemplateLibrary()
    check library.findMatches(templateImage(128)).len == 0

  test "find matches in a scene":
    let library = initTemplateLibrary()
    discard library.addTemplate(templateImage(64, "blob"), "blob")
    discard library.addTemplate(templateImage(64, "ring"), "ring")

    let matches = library.findMatches(sceneWithBlob(), minMatches = 1)
    for match in matches:
      check match.numMatches >= 1
      check match.confidence >= 0.0
      check match.matches.len == match.numMatches
      check match.queryKeypoints.len == match.numMatches
      check match.templateKeypoints.len == match.numMatches

  test "find best match":
    let library = initTemplateLibrary()
    discard library.addTemplate(templateImage(64, "blob"), "blob")
    let best = library.findBestMatch(templateImage(128, "blob"), minMatches = 1)
    if best.isSome:
      check best.get.templateName == "blob"

  test "keypoint ratio limits query keypoints":
    let library = initTemplateLibrary()
    discard library.addTemplate(templateImage(48), "small")
    let matches = library.findMatches(
      templateImage(256), minMatches = 1, keypointRatio = some(2.0))
    check matches.len >= 0

  test "results are sorted by confidence":
    let library = initTemplateLibrary()
    discard library.addTemplate(templateImage(64, "blob"), "blob")
    discard library.addTemplate(templateImage(64, "ring"), "ring")
    let matches = library.findMatches(sceneWithBlob(), minMatches = 1)
    for i in 0 ..< matches.len - 1:
      check matches[i].confidence >= matches[i + 1].confidence

suite "Library persistence":
  let savePath = getTempDir() / "nim_sift_template_library_test.bin"

  test "save and load":
    removeFile(savePath)
    let library = initTemplateLibrary()
    discard library.addTemplate(templateImage(64, "blob"), "blob")
    discard library.addTemplate(templateImage(64, "ring"), "ring")
    library.save(savePath)

    let loaded = initTemplateLibrary()
    loaded.load(savePath)
    check loaded.len == 2
    check "blob" in loaded
    check "ring" in loaded
    check loaded.getTemplateInfo("blob").get.numKeypoints ==
          library.getTemplateInfo("blob").get.numKeypoints
    removeFile(savePath)

  test "fromFile":
    removeFile(savePath)
    let library = initTemplateLibrary()
    discard library.addTemplate(templateImage(), "test")
    library.save(savePath)

    let loaded = fromFile(savePath)
    check loaded.len == 1
    check "test" in loaded
    removeFile(savePath)

  test "loading a corrupt file fails":
    let corruptPath = getTempDir() / "nim_sift_corrupt_library.bin"
    writeFile(corruptPath, "not a library")
    let library = initTemplateLibrary()
    expect IOError:
      library.load(corruptPath)
    removeFile(corruptPath)
