# How to drop this into your MatrixGui checkout

This archive is a working-tree drop, not a branch: **nothing here commits
anything**, and the agent working with it has been told not to either. You review
and commit whatever you decide to keep.

## Contents

```
android/              the Gradle project (Kotlin/Compose over this project's C++ core)
  android/APPLY.md    this file
  android/PROMPT.md   the brief to hand a local Claude Code session
ANDROID.md            what was built, why this stack, what is verified and what is not
0001-cmake-allow-android-cross-build.patch   one line in the root CMakeLists.txt
```

Extracting adds exactly two entries to your checkout — `android/` and
`ANDROID.md` — plus the patch file, which you can delete once applied.

## Applying it

From the root of your `matrixui` checkout:

```bash
tar xzf matrixgui-mobile.tar.gz          # drops android/ and the docs in place
git apply 0001-cmake-allow-android-cross-build.patch
git submodule update --init              # eigen, if it is not populated yet
```

`git status` afterwards shows `android/`, `ANDROID.md` and the two markdown files
as untracked, and `CMakeLists.txt` as modified. That is the whole footprint.

If the patch does not apply because master moved, it is one line —
`CMakeLists.txt`, the release flags block:

```cmake
if(NOT EMSCRIPTEN AND NOT ANDROID)          # was: if(NOT EMSCRIPTEN)
    set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG -march=native")
endif()
```

It is not optional: `-march=native` is a host-tuning flag that the NDK's aarch64
clang rejects outright, so without it the native build never starts.

## Checking it before touching the Android toolchain

The native half needs no SDK and is already covered:

```bash
cmake -B build-hostcheck -S android/hostcheck -DMATRIXGUI_ROOT=$PWD -DCMAKE_BUILD_TYPE=Release
cmake --build build-hostcheck -j
ctest --test-dir build-hostcheck --output-on-failure
```

Two suites, 40 checks. They passed where this was written; if they fail on your
machine, that is worth knowing before an APK enters the picture.

## Then the APK

```bash
android/tools/setup-sdk.sh                       # Linux or macOS; installs SDK 35,
                                                 # NDK r27, CMake 3.22 into ~/android-sdk
./android/gradlew -p android :app:assembleDebug
```

Already have an SDK? Skip the script and write `android/local.properties` with
`sdk.dir=/path/to/sdk` — or run the script with `ANDROID_SDK_ROOT` pointing at it
and it will only add the missing packages. On Windows, use Android Studio's SDK
Manager for SDK 35 + NDK 27.2.12479018 + CMake 3.22.1 and set `sdk.dir` by hand.

The Kotlin has never been compiled — that is the known gap, and the first
`assembleDebug` is where it gets found out.
