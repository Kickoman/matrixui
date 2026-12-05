# MatrixGui Mobile — Android implementation

Implements `project/MatrixGui Mobile.dc.html`, direction **1a** (bottom tab bar,
journal as the fourth tab), as a Kotlin/Compose app over the existing C++ core.

## Why this stack

`core/` and `cli/` in [Kickoman/matrixui](https://github.com/Kickoman/matrixui)
contain no Qt at all — a grep for `QObject`/`QString`/`<Q…>` over both comes back
empty, and CI already builds them with `-DBUILD_GUI=OFF`. So the networks, the
SGNS queries and the genetic regression cross-compile for Android unchanged, and
only the UI is new. Qt lives solely in `gui/`, `gui_common/` and
`contrib/qt-dark-theme`, all of which is desktop QWidget code that a touch UI
cannot reuse anyway.

The design is not Material: `styles.css` zeroes every radius, cards and figures
are transparent hairline frames with `+` registration marks, and the palette is a
single steel accent. Compose draws that directly, so the app takes **no Material
dependency at all** — every control lives in `ui/kit` and `ui/theme`.

## Layout of this bundle

```
android/                     the Gradle project — copy it to <matrixui>/android/
  app/src/main/cpp/          mobile_core (the logic) + thin JNI wrappers
  app/src/main/java/…        Compose UI, ViewModels, model loading
  app/src/main/res/font/     Barlow / Barlow Condensed (OFL, see android/OFL.txt)
  hostcheck/                 builds and tests the native side without an SDK
  ci/android.yml             the workflow that builds the APK on a runner
  tools/setup-sdk.sh         installs the SDK packages this app needs
patches/0001-…patch          one required change to the root CMakeLists.txt
```

`android/` expects to sit in the MatrixGui checkout root: its CMake resolves the
core five levels up (`app/src/main/cpp/../../../../..`) and configures the root
project with `BUILD_GUI=OFF`, `BUILD_CLI=OFF`, `BUILD_TESTS=OFF`.

## Getting it building

```bash
cd /path/to/matrixui
git submodule update --init                 # eigen
git apply /path/to/patches/0001-cmake-allow-android-cross-build.patch
cp -r /path/to/android .
./android/gradlew -p android :app:assembleDebug
```

The patch is not optional: the root `CMakeLists.txt` sets `-march=native` for
release builds, and the NDK's aarch64 clang rejects that outright. It is guarded
for Emscripten already, so the change just adds `AND NOT ANDROID` in the same
place.

Requirements: Android SDK 35, **NDK r27 or newer** (the first that links 16 KB
page-aligned binaries, which Android 15 targets need), JDK 17 or newer. `minSdk`
is 26 because `core/` leans on `std::filesystem`, which the NDK's libc++ only
supports from that level. ABIs are `arm64-v8a` and `x86_64`.

With no SDK on the machine, `android/tools/setup-sdk.sh` fetches the command line
tools and installs exactly those packages into `~/android-sdk`, then writes
`android/local.properties`. It needs `dl.google.com`: in an environment whose
egress policy denies that host, every step fails with a proxy 403 and the APK has
to be built elsewhere (see `android/ci/android.yml`).

## Verifying the native half without an SDK

The app's logic lives in `mobile_core.{h,cpp}` — `Recognizer`, `WordsModel`,
`FunctionsSession` — and the three `*_bridge.cpp` files are JNI marshalling only.
That split is what makes the native half testable: `android/hostcheck` drives the
very same classes against real models it builds with the core's own writers.

```bash
cmake -B build-hostcheck -S android/hostcheck -DMATRIXGUI_ROOT=$PWD -DCMAKE_BUILD_TYPE=Release
cmake --build build-hostcheck -j
ctest --test-dir build-hostcheck --output-on-failure
```

Two suites, 40 checks, all passing here:

- `preprocess_test` — the digit pipeline's properties: a tight square of ink lands
  on ~20 of the 28 rows (the MNIST margin `kCropMarginFractionOfMaxSide`
  produces), the centre of mass ends up centred, two differently sized copies of
  one shape reduce to the same frame (mean difference 0.0004), and paper/stroke map
  to 1.0/0.0.
- `bridge_e2e` — the real call paths. It writes a 784-64-10 network with
  `Neural::CreateNetwork` + `SaveNetwork` and predicts a drawn "7" (ten finite
  probabilities summing to 1); it builds a vocabulary with `Vocabulary::Build` and
  embeddings with `Embeddings::Save`, then runs all five query modes and checks
  both the JSON rows and the report text; it evolves x·sin(x) from seven points
  and watches the RMSE fall from 4.75 to 0.0 over 201 generations. Error paths are
  covered too: a missing file, a network with the wrong input size, a vocabulary
  and embeddings from different runs, a single point, an empty operator set.

Two real bugs came out of this, both fixed:

1. **A heap corruption in release builds.** The core's directory scope sets
   `-march=native`, which changes `EIGEN_MAX_ALIGN_BYTES`, so a `Matrix`
   allocated inside the core and freed in the bridge (or the reverse) tripped
   glibc's "double free or corruption". Both CMake files now read the core's
   release flags back out of its directory scope and compile the bridge with the
   same ones. Worth knowing for any other consumer that adds this project with
   `add_subdirectory`.
2. `LayersToTextRepresentation` joins with `", "` for the desktop's config
   dialogs, so the design's `784-128-10` subtitle is now built explicitly.

The APK itself was **not** built here: this container's egress policy denies
`dl.google.com`, where the Android SDK, the NDK, AGP and every androidx/Compose
artifact live (`maven.google.com` just redirects there). Maven Central and the
Gradle distributions are reachable, but that is not enough to compile a single
Compose file. `android/ci/android.yml` builds it on a GitHub runner instead.

## How the native bridge is shaped

Three handles, each an opaque `jlong`, in `app/src/main/cpp`:

| Screen | Entry points | Core it calls |
| --- | --- | --- |
| Ličby | `recognizerOpen/Predict/Close` | `Neural::LoadNetwork`, `NeuralNetworkApplier::predict` |
| Słovy | `wordsOpen/Query/Close` | `Words::QueryNeighbours / QueryExpression / QueryAxis / QueryOddOneOut / RunDefaultBattery` |
| Funkcyi | `functionsCreate/RunEpochs/Close` | `Genetizer::FunctionGenetizerApplier` + `genetyka::Genetizer` |

Two details worth knowing:

- **The four Słovy segments are the core's four query functions**, one to one, so
  `Susiedzi · Vyraz · Vość · Lišni` needed no new logic. Every query also returns
  the text `core/words/report/*` printed into its `std::ostream`, which lands in
  the Žurnał screen verbatim — the terminal on the phone shows the same output as
  `MatrixGui_words`.
- **`digit_preprocess.{h,cpp}` is a Qt-free port** of
  `gui/recognizer/digit_input_preprocess.*` plus the crop stage inside
  `digits_recognizer_mode_widget.cpp::handleUpdateTimer`. It keeps the desktop's
  exact pipeline (tight bounding box → 4/20 margin → square → box filter to 28×28
  → centre-of-mass align) and its convention that the network sees paper as 1.0
  and stroke as 0.0, which is what `PngUtils::fromImage` yields for a
  white-on-black MNIST frame. Same `.wgt`, same answers.

  This file is the one piece worth pushing back into `core/` — the desktop, the
  CLI and the phone would then share one preprocessing path, and `core/png`
  already vendors `stb_image_resize2.h` for it.

## Design tokens

Everything visual comes from the bundle, nothing is hard-coded per screen:

| | Light (`styles.css`) | Dark (frames 1c) |
| --- | --- | --- |
| Ground / surface | `#f2f2f3` / `#e9e9ea` | `#1d2126` / `#22272d` |
| Text / muted | `#1d1f20` / `#5d5d60` | `#e7e7ea` / `#98989b` |
| Divider | text at 16% | `#3a4149` |
| Accent / strong / soft | `#5980a6` / `#416180` / `#94bce3` | `#5980a6` / `#94bce3` |
| Canvas | `#ffffff` | `#0f1317` |
| Terminal | `#1e1e1e` on `#dcdcdc`, caret `#80c342` | same |

Type is Barlow Condensed over Barlow at the mock's sizes (19/11 header, 52
display, 22 card, 15 list, 12 mono, 11 meta); radii are 0, borders 1 dp, touch
targets 44–50 dp. Icons are the design's own Lucide path data, parsed at runtime
and stroked at width 1.5 in a 24-unit viewBox (`ui/theme/Icons.kt`).

## What the app does

- **Ličby** — draw with a finger, debounced at 100 ms like the desktop, big digit
  plus confidence, top-three probability bars, and the 28×28 tile showing the real
  network input.
- **Słovy** — query field, the four query modes, ranked neighbours with bars and
  scores, and the standard battery.
- **Funkcyi** — the plot with the placed points and the best expression so far,
  `Hrafik / Punkty / Vyrazy`, tap-to-add points, `Dadatkovyja nałady` (population,
  tournament, operators, depth), and start/stop over batches of five epochs.
- **Žurnał** — the terminal, filterable per mode, with autoscroll, copy and share.

Models are picked with the system document picker and copied into the app's
private directory (the core opens by path and memory maps the embeddings), and the
last used pair is reopened on launch. Training modes (classifier, GAN) are not on
the phone, as the design states.

## Known gaps

- The APK has not been compiled anywhere yet, so the Kotlin is unbuilt — expect
  the usual first-compile fixes. The native half is covered by the two suites
  above; nothing tests the JNI marshalling or the UI.
- Dependency versions in `gradle/libs.versions.toml` (AGP 8.7.3, Kotlin 2.0.21,
  Compose BOM 2024.09.00) are a known-good starting point, not the newest.
- Słovy needs two files from the same run; subword vectors (`SubwordVectors`) are
  not wired up.
- The launcher icon is a placeholder blueprint mark.
