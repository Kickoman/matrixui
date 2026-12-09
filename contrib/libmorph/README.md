# Vendored Russian morphology

- [libmorph](https://github.com/big-keva/libmorph/commit/90a5a1a95d0edf693855f6b66759c8b66821865f) at `90a5a1a95d0edf693855f6b66759c8b66821865f`, API 4.1, Russian dictionary 2026.03. [MIT license](LICENSE).
- [MoonyCode](https://github.com/big-keva/moonycode/commit/639553712ab068315ba9726d56989956962048b3) at `639553712ab068315ba9726d56989956962048b3`, encoding conversion sources. [MIT license](moonycode/LICENSE).
- [MTC](https://github.com/big-keva/mtc/commit/cb2c4deb1f6d02e24b54eea827f5688c64b6879f) at `cb2c4deb1f6d02e24b54eea827f5688c64b6879f`, serialization header for dictionary generators. [MIT license](mtc/LICENSE).

To update, copy the Russian dictionary sources and runtime, shared libmorph
headers and runtime, and generator sources listed in this directory's
CMakeLists. Refresh the MoonyCode and MTC subsets and preserve all three
licenses. Keep the MatrixUI build integration and remove the upstream empty
`__stack_chk_fail` definition from `mlmamain.cpp` so compiler stack checks
use the platform runtime. Generated dictionary tables belong in the build
tree. Update the dictionary revision in `core/words/data/text_profile.cpp`
when the dictionary or analyzer changes and run the Russian Words tests.
