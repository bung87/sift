# Package

version       = "2.0.0"
author        = "bung87"
description   = "Scale-Invariant Feature Transform (SIFT) implemented from scratch in Nim, using pixie images at the I/O boundary"
license       = "MIT"
srcDir        = "src"
bin           = @[]
skipDirs      = @["upstream", ".venv", ".git", ".github"]

requires "nim >= 2.0.0"
requires "pixie >= 6.0.0"

task test, "Run the test suite":
  exec "nim c -r --hints:off -d:release --path:src tests/test_all.nim"

task example, "Run the basic detection example":
  exec "nim c -r --hints:off -d:release --path:src examples/basic_detection.nim"
