#!/usr/bin/env bash
# Installs just enough Android SDK to build this app, into $ANDROID_SDK_ROOT
# (default ~/android-sdk), and points the Gradle project at it.
#
#   android/tools/setup-sdk.sh && ./android/gradlew -p android :app:assembleDebug
#
# Everything it downloads comes from dl.google.com. In a Claude Code environment
# whose egress policy denies that host every step here fails with a 403 from the
# proxy — allow dl.google.com (and maven.google.com, which redirects to it, for
# the Gradle dependencies) or build on a runner with android/ci/android.yml.
set -euo pipefail

SDK_ROOT="${ANDROID_SDK_ROOT:-$HOME/android-sdk}"

# Override if a newer cmdline-tools package is wanted; any recent one can install
# the packages below. The build number is the same across platforms.
CMDLINE_TOOLS_BUILD="${CMDLINE_TOOLS_BUILD:-11076708}"
case "$(uname -s)" in
    Darwin) platform=mac ;;
    Linux)  platform=linux ;;
    *)
        echo "Unsupported platform $(uname -s). On Windows use Android Studio's" >&2
        echo "SDK Manager and point android/local.properties at the SDK by hand." >&2
        exit 1
        ;;
esac
CMDLINE_TOOLS_ZIP="${CMDLINE_TOOLS_ZIP:-commandlinetools-${platform}-${CMDLINE_TOOLS_BUILD}_latest.zip}"

# Already have an SDK (Android Studio, a distro package)? Point this at it and the
# script only tops up the packages the build needs:
#   ANDROID_SDK_ROOT=~/Library/Android/sdk android/tools/setup-sdk.sh

# Kept in step with app/build.gradle.kts: compileSdk 35 and NDK r27 (the first
# that links 16 KB page-aligned binaries).
PACKAGES=(
    "platform-tools"
    "platforms;android-35"
    "build-tools;35.0.0"
    "ndk;27.2.12479018"
    "cmake;3.22.1"
)

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(dirname "$script_dir")"

sdkmanager="$SDK_ROOT/cmdline-tools/latest/bin/sdkmanager"

if [[ ! -x "$sdkmanager" ]]; then
    echo "==> Fetching command line tools into $SDK_ROOT"
    mkdir -p "$SDK_ROOT/cmdline-tools"
    tmp="$(mktemp -d)"
    trap 'rm -rf "$tmp"' EXIT
    curl -fSL -o "$tmp/tools.zip" "https://dl.google.com/android/repository/$CMDLINE_TOOLS_ZIP"
    unzip -q "$tmp/tools.zip" -d "$tmp"
    # The archive unpacks as cmdline-tools/, and sdkmanager insists on living in
    # cmdline-tools/latest/.
    rm -rf "$SDK_ROOT/cmdline-tools/latest"
    mv "$tmp/cmdline-tools" "$SDK_ROOT/cmdline-tools/latest"
fi

echo "==> Accepting licences"
yes | "$sdkmanager" --sdk_root="$SDK_ROOT" --licenses > /dev/null

echo "==> Installing: ${PACKAGES[*]}"
"$sdkmanager" --sdk_root="$SDK_ROOT" "${PACKAGES[@]}"

# Gradle finds the SDK through this file; it is git-ignored, being per machine.
printf 'sdk.dir=%s\n' "$SDK_ROOT" > "$project_dir/local.properties"

echo
echo "SDK ready at $SDK_ROOT"
echo "local.properties written. Next:"
echo "  ./android/gradlew -p android :app:assembleDebug"
