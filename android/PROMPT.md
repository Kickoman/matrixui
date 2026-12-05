# Brief for a local Claude Code session

Paste this as your first message in the `matrixui` checkout (or just say "read
PROMPT.md and follow it").

---

Build the Android app in `android/` and get `assembleDebug` to green.

**Do not commit and do not push anything.** Leave every change in the working
tree; I review and commit myself. This applies to the whole session, including
fixes you make along the way — if you think something deserves its own commit,
tell me, don't make it.

## What this is

`android/` is a Kotlin/Compose app implementing a mobile design for this project,
built on top of the C++ core that is already here. `core/` and `cli/` carry no Qt
— Qt lives only in `gui/`, `gui_common/` and `contrib/qt-dark-theme` — so the
neural networks, the SGNS word-vector queries and the genetic symbolic regression
compile for Android unchanged through the NDK. Only the UI is new.

Read `ANDROID.md` in the repo root first: it covers the layout, the design
tokens, what is verified and what is not. `android/APPLY.md` covers the drop
itself.

Three screens plus a log, on a bottom tab bar: **Ličby** (draw a digit, the
network answers), **Słovy** (word-vector queries), **Funkcyi** (symbolic
regression over points), **Žurnał** (the terminal, fed the core's own report
text). Labels are Belarusian in Latin script, matching the project README.

## State of play

- The native half is done and tested. `android/app/src/main/cpp/mobile_core.{h,cpp}`
  holds the logic (`Recognizer`, `WordsModel`, `FunctionsSession`); the three
  `*_bridge.cpp` files are JNI marshalling only. 40 checks in `android/hostcheck`
  drive those classes against models built with the core's own writers, and they
  passed where this was written.
- **The Kotlin has never been compiled.** No Android SDK was available. Expect
  compile errors on the first run — that is the job.

## Steps

1. `git submodule update --init` if `eigen/` is empty.
2. Native checks first, they need no SDK:
   ```bash
   cmake -B build-hostcheck -S android/hostcheck -DMATRIXGUI_ROOT=$PWD -DCMAKE_BUILD_TYPE=Release
   cmake --build build-hostcheck -j
   ctest --test-dir build-hostcheck --output-on-failure
   ```
   Two suites, 40 checks, all green expected. Fix any red before moving on.
3. SDK: `android/tools/setup-sdk.sh` installs SDK 35, NDK 27.2.12479018 and CMake
   3.22.1 into `~/android-sdk` and writes `android/local.properties`. If I already
   have an SDK, point `ANDROID_SDK_ROOT` at it instead, or just write
   `sdk.dir=…` into `android/local.properties` yourself.
4. `./android/gradlew -p android :app:assembleDebug`
5. Fix what breaks, rerun, repeat until it builds.

## Rules while fixing

- **No Material dependency.** The design zeroes every radius and frames each
  element as a hairline "blueprint" object with `+` registration marks at the
  corners. The app deliberately depends on `compose.foundation` only, and every
  control lives in `ui/kit/Kit.kt`. Do not pull in `material3` to make something
  compile — write the control.
- **`ui/theme/Theme.kt` is the source of truth** for colours, type and metrics.
  Never hard-code a hex, a font or a size at a call site; add a token if one is
  missing.
- Keep the layout as written unless it does not compile. The numbers (19/11 sp
  header, 52 sp display, 44–50 dp targets, 16 dp gutters) come from the design
  frames.
- If a dependency version in `android/gradle/libs.versions.toml` does not resolve,
  bump it to the nearest one that does and say which — those are a known-good
  starting point, not a verified set.
- The native build and the core must compile with the same release flags. Both
  CMake files already read the core's flags out of its directory scope on purpose:
  `-march=native` changes `EIGEN_MAX_ALIGN_BYTES`, and a mismatch corrupts the
  heap when a `Matrix` crosses between them. Do not "simplify" that away.

## When it builds

Tell me what you changed and why, and where the APK landed
(`android/app/build/outputs/apk/debug/`). Leave it all uncommitted.

If you can run it, the recogniser needs a `.wgt` network and the word screen
needs a vocabulary plus an embeddings file from the same training run — all three
are picked through the system file picker from inside the app.
