# Package

version       = "3.0.0"
author        = "bung87"
description   = "Scale-Invariant Feature Transform (SIFT) implemented from scratch in pure Nim, with no graphics-library dependency"
license       = "MIT"
srcDir        = "src"
bin           = @[]
skipDirs      = @["upstream", ".venv", ".git", ".github"]

requires "nim >= 2.0.0"

task test, "Run the test suite":
  exec "nim c -r --hints:off -d:release --path:src tests/test_all.nim"

task example, "Run the basic detection example":
  exec "nim c -r --hints:off -d:release --path:src examples/basic_detection.nim"
