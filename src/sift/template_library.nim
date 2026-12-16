## Multi-template matching library.
##
## Mirrors `sift/template_library.py`: store descriptors for several template
## images, then search a query image against all of them.
##
## Persistence uses a small self-describing binary format instead of Python's
## pickle (which would not be portable to Nim).

import std/[tables, options, os, strutils, algorithm]
import ./core
import ./config
import ./matching
import ./sift
import ./io

const
  LibraryMagic = "NIMSIFT1"
  DefaultImageExtensions = @[".pgm", ".ppm", ".pnm", ".png", ".jpg",
                             ".jpeg", ".bmp", ".gif", ".qoi"]

type
  TemplateMatch* = object
    ## Result of matching a query image against one template.
    templateName*: string
    numMatches*: int
    confidence*: float64
    matches*: seq[Match]
    queryKeypoints*: seq[Keypoint]
    templateKeypoints*: seq[Keypoint]
    metadata*: Table[string, string]

  Template* = object
    ## Internal stored template.
    name*: string
    keypoints*: seq[Keypoint]
    descriptors*: DescriptorSet
    imageShape*: tuple[h, w: int]
    metadata*: Table[string, string]

  TemplateInfo* = object
    ## Summary returned by `getTemplateInfo`.
    name*: string
    numKeypoints*: int
    imageShape*: tuple[h, w: int]
    metadata*: Table[string, string]

  TemplateLibrary* = ref object
    ## A database of template descriptors.
    config*: SIFTConfig
    siftDetector: SIFT
    templates: OrderedTable[string, Template]

proc initTemplateLibrary*(config = newSIFTConfig()): TemplateLibrary =
  ## Create an empty library.
  TemplateLibrary(
    config: config,
    siftDetector: initSIFT(config),
    templates: initOrderedTable[string, Template](),
  )

proc len*(library: TemplateLibrary): int =
  ## Number of stored templates.
  library.templates.len

proc templateNames*(library: TemplateLibrary): seq[string] =
  ## Names in insertion order.
  result = @[]
  for name in library.templates.keys:
    result.add name

proc contains*(library: TemplateLibrary, name: string): bool =
  ## `name in library`.
  library.templates.hasKey(name)

proc addTemplate*(
  library: TemplateLibrary,
  image: GrayImage,
  name: string,
  metadata = initTable[string, string](),
): int =
  ## Add a template and return its keypoint count.
  ##
  ## Raises `ValueError` if the name already exists.
  if library.templates.hasKey(name):
    raise newException(ValueError,
      "template '" & name & "' already exists; remove it first")

  let (keypoints, descriptors) = library.siftDetector.detectAndCompute(image)

  library.templates[name] = Template(
    name: name,
    keypoints: keypoints,
    descriptors: descriptors,
    imageShape: (image.h, image.w),
    metadata: metadata,
  )
  keypoints.len

proc removeTemplate*(library: TemplateLibrary, name: string): bool =
  ## Remove a template; returns false when it was not present.
  if library.templates.hasKey(name):
    library.templates.del(name)
    return true
  false

proc getTemplateInfo*(library: TemplateLibrary, name: string): Option[TemplateInfo] =
  ## Summary for one template, or `none` if absent.
  if not library.templates.hasKey(name):
    return none(TemplateInfo)

  let tmpl = library.templates[name]
  some(TemplateInfo(
    name: tmpl.name,
    numKeypoints: tmpl.keypoints.len,
    imageShape: tmpl.imageShape,
    metadata: tmpl.metadata,
  ))

proc clear*(library: TemplateLibrary) =
  ## Remove every template.
  library.templates.clear()

proc findMatches*(
  library: TemplateLibrary,
  queryImage: GrayImage,
  minMatches = 10,
  ratioThreshold = 0.75,
  keypointRatio = none(float64),
): seq[TemplateMatch] =
  ## Match a query image against every template, best confidence first.
  ##
  ## `keypointRatio` caps query keypoints at `ratio * maxTemplateKeypoints`.
  if library.templates.len == 0:
    return @[]

  var maxQueryKeypoints = none(int)
  if keypointRatio.isSome:
    var maxTemplateKps = 0
    for tmpl in library.templates.values:
      maxTemplateKps = max(maxTemplateKps, tmpl.keypoints.len)
    let limit = int(float64(maxTemplateKps) * keypointRatio.get)
    # Templates without keypoints are skipped during matching, so a zero limit
    # would only produce an empty query; leave the detector untouched instead.
    if limit >= 1:
      maxQueryKeypoints = some(limit)

  var queryDetector = library.siftDetector
  if maxQueryKeypoints.isSome:
    var config = library.config
    config.maxKeypoints = maxQueryKeypoints
    queryDetector = initSIFT(config)

  let (queryKeypoints, queryDescriptors) =
    queryDetector.detectAndCompute(queryImage)
  if queryKeypoints.len == 0:
    return @[]

  result = @[]
  for tmpl in library.templates.values:
    if tmpl.keypoints.len == 0:
      continue

    let matches = matchDescriptors(
      queryDescriptors, tmpl.descriptors, ratioThreshold, crossCheck = false)
    if matches.len < minMatches:
      continue

    var matchedQuery: seq[Keypoint] = @[]
    var matchedTemplate: seq[Keypoint] = @[]
    for m in matches:
      matchedQuery.add queryKeypoints[m.queryIdx]
      matchedTemplate.add tmpl.keypoints[m.trainIdx]

    result.add TemplateMatch(
      templateName: tmpl.name,
      numMatches: matches.len,
      confidence: computeMatchScore(matches),
      matches: matches,
      queryKeypoints: matchedQuery,
      templateKeypoints: matchedTemplate,
      metadata: tmpl.metadata,
    )

  result.sort(proc(a, b: TemplateMatch): int = cmp(b.confidence, a.confidence))

proc findBestMatch*(
  library: TemplateLibrary,
  queryImage: GrayImage,
  minMatches = 10,
  ratioThreshold = 0.75,
  keypointRatio = none(float64),
): Option[TemplateMatch] =
  ## Best template match, or `none`.
  let matches = library.findMatches(
    queryImage, minMatches, ratioThreshold, keypointRatio)
  if matches.len == 0: none(TemplateMatch) else: some(matches[0])

proc addTemplate*(
  library: TemplateLibrary,
  image: Image,
  name: string,
  metadata = initTable[string, string](),
): int =
  ## Add a pixie bitmap as a template; see the `GrayImage` overload.
  library.addTemplate(image.toGrayImage, name, metadata)

proc findMatches*(
  library: TemplateLibrary,
  queryImage: Image,
  minMatches = 10,
  ratioThreshold = 0.75,
  keypointRatio = none(float64),
): seq[TemplateMatch] =
  ## Match a pixie bitmap against every template.
  library.findMatches(
    queryImage.toGrayImage, minMatches, ratioThreshold, keypointRatio)

proc findBestMatch*(
  library: TemplateLibrary,
  queryImage: Image,
  minMatches = 10,
  ratioThreshold = 0.75,
  keypointRatio = none(float64),
): Option[TemplateMatch] =
  ## Best template match for a pixie bitmap, or `none`.
  library.findBestMatch(
    queryImage.toGrayImage, minMatches, ratioThreshold, keypointRatio)

proc tryAddTemplate(
  library: TemplateLibrary,
  path, name: string,
  results: var Table[string, int],
) =
  try:
    let image = loadImage(path)
    var metadata = initTable[string, string]()
    metadata["sourcePath"] = path
    results[name] = library.addTemplate(image, name, metadata)
  except CatchableError as error:
    stderr.writeLine("Warning: failed to load " & path & ": " & error.msg)

proc addTemplatesFromFolder*(
  library: TemplateLibrary,
  folderPath: string,
  extensions = DefaultImageExtensions,
  recursive = false,
): Table[string, int] =
  ## Add every matching image in a folder.
  ##
  ## Template names come from file names (relative paths when recursive).
  ## Returns a table of name -> keypoint count.  Files that fail to load are
  ## reported on stderr and skipped.
  if not dirExists(folderPath):
    raise newException(ValueError, "not a directory: " & folderPath)

  result = initTable[string, int]()

  if recursive:
    for path in walkDirRec(folderPath):
      let ext = splitFile(path).ext.toLowerAscii
      if ext in extensions:
        let relative = relativePath(path, folderPath)
        tryAddTemplate(library, path, changeFileExt(relative, ""), result)
  else:
    for kind, path in walkDir(folderPath):
      if kind != pcFile:
        continue
      let (_, name, ext) = splitFile(path)
      if ext.toLowerAscii in extensions:
        tryAddTemplate(library, path, name, result)

# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

proc putInt64(f: File, value: int64) =
  discard f.writeBuffer(unsafeAddr value, sizeof(int64))

proc getInt64(f: File): int64 =
  discard f.readBuffer(addr result, sizeof(int64))

proc putInt8(f: File, value: int8) =
  discard f.writeBuffer(unsafeAddr value, sizeof(int8))

proc getInt8(f: File): int8 =
  discard f.readBuffer(addr result, sizeof(int8))

proc putFloat64(f: File, value: float64) =
  discard f.writeBuffer(unsafeAddr value, sizeof(float64))

proc getFloat64(f: File): float64 =
  discard f.readBuffer(addr result, sizeof(float64))

proc writeStr(f: File, value: string) =
  putInt64(f, int64(value.len))
  if value.len > 0:
    discard f.writeBuffer(unsafeAddr value[0], value.len)

proc readStr(f: File): string =
  let length = getInt64(f)
  if length < 0:
    raise newException(IOError, "corrupt template library")
  result = newString(int(length))
  if length > 0:
    discard f.readBuffer(addr result[0], int(length))

proc writeOptionInt(f: File, value: Option[int]) =
  putInt8(f, int8(if value.isSome: 1 else: 0))
  if value.isSome:
    putInt64(f, int64(value.get))

proc readOptionInt(f: File): Option[int] =
  let present = getInt8(f)
  if present == 1: some(int(getInt64(f))) else: none(int)

proc writeOptionFloat(f: File, value: Option[float64]) =
  putInt8(f, int8(if value.isSome: 1 else: 0))
  if value.isSome:
    putFloat64(f, value.get)

proc readOptionFloat(f: File): Option[float64] =
  let present = getInt8(f)
  if present == 1: some(getFloat64(f)) else: none(float64)

proc writeConfig(f: File, config: SIFTConfig) =
  putFloat64(f, config.sigmaInitial)
  putFloat64(f, config.sigmaMin)
  writeOptionInt(f, config.numOctaves)
  putInt64(f, int64(config.scalesPerOctave))
  putFloat64(f, config.contrastThreshold)
  putFloat64(f, config.edgeThreshold)
  putInt8(f, int8(if config.adaptiveContrast: 1 else: 0))
  writeOptionInt(f, config.maxKeypoints)
  putInt64(f, int64(config.descriptorWindowSize))
  putInt64(f, int64(config.descriptorNumBins))
  putInt64(f, int64(config.descriptorGridSize))
  putFloat64(f, config.descriptorClipThreshold)
  putInt64(f, int64(config.orientationBins))
  putFloat64(f, config.orientationPeakRatio)
  putInt8(f, int8(if config.normalizeInput: 1 else: 0))
  writeOptionFloat(f, config.denoiseSigma)
  putInt8(f, int8(if config.upscaleFirstOctave: 1 else: 0))

proc readConfig(f: File): SIFTConfig =
  result.sigmaInitial = getFloat64(f)
  result.sigmaMin = getFloat64(f)
  result.numOctaves = readOptionInt(f)
  result.scalesPerOctave = int(getInt64(f))
  result.contrastThreshold = getFloat64(f)
  result.edgeThreshold = getFloat64(f)
  result.adaptiveContrast = getInt8(f) == 1
  result.maxKeypoints = readOptionInt(f)
  result.descriptorWindowSize = int(getInt64(f))
  result.descriptorNumBins = int(getInt64(f))
  result.descriptorGridSize = int(getInt64(f))
  result.descriptorClipThreshold = getFloat64(f)
  result.orientationBins = int(getInt64(f))
  result.orientationPeakRatio = getFloat64(f)
  result.normalizeInput = getInt8(f) == 1
  result.denoiseSigma = readOptionFloat(f)
  result.upscaleFirstOctave = getInt8(f) == 1
  result.validate()

proc save*(library: TemplateLibrary, filepath: string) =
  ## Persist the library (config, templates, descriptors).
  let f = open(filepath, fmWrite)
  try:
    f.write(LibraryMagic)
    writeConfig(f, library.config)
    putInt64(f, int64(library.templates.len))
    for tmpl in library.templates.values:
      writeStr(f, tmpl.name)
      putInt64(f, int64(tmpl.imageShape.h))
      putInt64(f, int64(tmpl.imageShape.w))

      putInt64(f, int64(tmpl.metadata.len))
      for key, value in tmpl.metadata:
        writeStr(f, key)
        writeStr(f, value)

      putInt64(f, int64(tmpl.keypoints.len))
      for kp in tmpl.keypoints:
        putFloat64(f, kp.x)
        putFloat64(f, kp.y)
        putInt64(f, int64(kp.octave))
        putFloat64(f, kp.scale)
        putFloat64(f, kp.orientation)
        putFloat64(f, kp.response)

      putInt64(f, int64(tmpl.descriptors.len))
      if tmpl.descriptors.len > 0:
        putInt64(f, int64(tmpl.descriptors[0].len))
      for descriptor in tmpl.descriptors:
        for value in descriptor:
          putFloat64(f, value)
  finally:
    f.close()

proc load*(library: TemplateLibrary, filepath: string) =
  ## Replace the library contents from a saved file.
  let f = open(filepath, fmRead)
  try:
    var magic = newString(LibraryMagic.len)
    discard f.readBuffer(addr magic[0], LibraryMagic.len)
    if magic != LibraryMagic:
      raise newException(IOError, "not a Nim SIFT tmpl library")

    library.config = readConfig(f)
    library.siftDetector = initSIFT(library.config)
    library.templates = initOrderedTable[string, Template]()

    let numTemplates = int(getInt64(f))
    for _ in 0 ..< numTemplates:
      var tmpl: Template
      tmpl.name = f.readStr()
      tmpl.imageShape.h = int(getInt64(f))
      tmpl.imageShape.w = int(getInt64(f))

      let numMetadata = int(getInt64(f))
      tmpl.metadata = initTable[string, string]()
      for _ in 0 ..< numMetadata:
        let key = f.readStr()
        let value = f.readStr()
        tmpl.metadata[key] = value

      let numKeypoints = int(getInt64(f))
      tmpl.keypoints = @[]
      for _ in 0 ..< numKeypoints:
        var kp: Keypoint
        kp.x = getFloat64(f)
        kp.y = getFloat64(f)
        kp.octave = int(getInt64(f))
        kp.scale = getFloat64(f)
        kp.orientation = getFloat64(f)
        kp.response = getFloat64(f)
        tmpl.keypoints.add kp

      let numDescriptors = int(getInt64(f))
      var dim = 0
      if numDescriptors > 0:
        dim = int(getInt64(f))
      tmpl.descriptors = @[]
      for _ in 0 ..< numDescriptors:
        var descriptor = newSeq[float64](dim)
        for i in 0 ..< dim:
          descriptor[i] = getFloat64(f)
        tmpl.descriptors.add descriptor

      library.templates[tmpl.name] = tmpl
  finally:
    f.close()

proc fromFile*(filepath: string): TemplateLibrary =
  ## Create a library by loading a saved file.
  result = initTemplateLibrary()
  result.load(filepath)
