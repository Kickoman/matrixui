# Vendored pybind11

The headers and CMake helpers are from [pybind11 v3.1.0](https://github.com/pybind/pybind11/releases/tag/v3.1.0)
at commit `97bf890db679505a14dfe547a5e77bb2bd05dc90`.
The upstream license is in [LICENSE](LICENSE).

To update, copy `include/`, `CMakeLists.txt`, `LICENSE`, and the corresponding
files in `tools/` from the new release. MatrixUI uses these files to build its
extension. The upstream tests and standalone installation are disabled.
