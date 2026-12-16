# Project-wide compiler configuration.
#
# Lets `nim c path/to/file.nim` find the `sift` package without an explicit
# `--path:src`, which matters for editors, ad-hoc checks and git hooks.
switch("path", "src")
