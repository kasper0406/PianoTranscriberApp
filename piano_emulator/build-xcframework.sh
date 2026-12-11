#!/bin/bash
# Rebuilds PianoEmulator.xcframework from a checkout of the piano-emulator repository
# (the physically modelled piano; its `ffi` crate is the C ABI in Headers/piano_emulator.h).
#
#   piano_emulator/build-xcframework.sh /path/to/piano-emulator
#
# Needs the Rust targets aarch64-apple-ios and aarch64-apple-ios-sim
# (`rustup target add aarch64-apple-ios aarch64-apple-ios-sim`). Builds the `dist` profile
# (release + panic = "abort"), strips debug info and writes the framework and header next to
# this script. The piano-emulator checkout is only read: cargo's output goes to a temporary dir.
set -euo pipefail

source_dir="${1:?usage: $0 /path/to/piano-emulator}"
here="$(cd "$(dirname "$0")" && pwd)"
target_dir="$(mktemp -d)"
trap 'rm -rf "$target_dir"' EXIT

export CARGO_TARGET_DIR="$target_dir"
export IPHONEOS_DEPLOYMENT_TARGET=18.0
# The engine crate depends on cpal (only its CLI uses it), whose coreaudio-sys runs bindgen;
# libclang does not understand Rust's `aarch64-apple-ios-sim` triple, so give it Apple's.
export BINDGEN_EXTRA_CLANG_ARGS_aarch64_apple_ios_sim="--target=arm64-apple-ios18.0-simulator -isysroot $(xcrun --sdk iphonesimulator --show-sdk-path)"

for target in aarch64-apple-ios aarch64-apple-ios-sim; do
    cargo build --manifest-path "$source_dir/Cargo.toml" --locked --profile dist \
        -p piano-emulator-ffi --target "$target"
    mkdir -p "$target_dir/stripped/$target"
    cp "$target_dir/$target/dist/libpiano_emulator_ffi.a" "$target_dir/stripped/$target/"
    xcrun strip -S "$target_dir/stripped/$target/libpiano_emulator_ffi.a"
done

# The instrument the app plays (ModelledPianoUnit.defaultPreset).
cp "$source_dir/presets/salamander-c5.toml" "$here/../PianoTranscriber/Resources/"

mkdir -p "$here/Headers"
cp "$source_dir/ffi/include/piano_emulator.h" "$here/Headers/"
rm -rf "$here/PianoEmulator.xcframework"
xcodebuild -create-xcframework \
    -library "$target_dir/stripped/aarch64-apple-ios/libpiano_emulator_ffi.a" -headers "$here/Headers" \
    -library "$target_dir/stripped/aarch64-apple-ios-sim/libpiano_emulator_ffi.a" -headers "$here/Headers" \
    -output "$here/PianoEmulator.xcframework"
ls -l "$here"/PianoEmulator.xcframework/*/libpiano_emulator_ffi.a
