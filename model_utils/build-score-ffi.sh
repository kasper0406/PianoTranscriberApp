#!/bin/bash
#
# Builds midi-to-score's Rust scoring engine C ABI (crates/score-ffi, C ABI v1) as a static
# library for iOS devices and the arm64 simulator, and packages it as
# model_utils/ScoreFFI.xcframework with its C header model_utils/Headers/midi_to_score.h
# (upstream's crates/score-ffi/include/midi_to_score.h, copied unchanged).
#
# Usage: model_utils/build-score-ffi.sh /path/to/midi-to-score
#
# Builds into a temporary target directory with the checkout's Cargo.lock (`--locked`), so the
# midi-to-score checkout is left untouched. Requires the aarch64-apple-ios and
# aarch64-apple-ios-sim Rust targets. Upstream's own scripts/build_xcframework.sh builds the same
# crate with the same release settings (thin LTO, one codegen unit) but also wants the Intel
# simulator and macOS slices, which the app does not ship.

set -euo pipefail

if [ $# -ne 1 ]; then
    echo "usage: $0 /path/to/midi-to-score" >&2
    exit 64
fi

MIDI_TO_SCORE="$(cd "$1" && pwd)"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT_FRAMEWORK="$HERE/ScoreFFI.xcframework"
OUT_HEADER="$HERE/Headers/midi_to_score.h"
UPSTREAM_HEADER="$MIDI_TO_SCORE/crates/score-ffi/include/midi_to_score.h"

if [ ! -f "$MIDI_TO_SCORE/crates/score-ffi/Cargo.toml" ] || [ ! -f "$UPSTREAM_HEADER" ]; then
    echo "No score-ffi crate at $MIDI_TO_SCORE/crates/score-ffi" >&2
    exit 66
fi

# The FFI crate must not pull in the Python bindings (as upstream's script checks).
if cargo tree -p score-ffi --locked --manifest-path "$MIDI_TO_SCORE/Cargo.toml" | grep -Eq '\b(pyo3|numpy|score-baseline)\b'; then
    echo "score-ffi depends on pyo3/numpy/score-baseline" >&2
    exit 65
fi

WORK="$(mktemp -d -t score-ffi)"
trap 'rm -rf "$WORK"' EXIT
export CARGO_TARGET_DIR="$WORK/target"
export CARGO_PROFILE_RELEASE_LTO=thin
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1

# Keep the builder's home directory and checkout paths out of the archives: panic locations
# inlined from the standard library otherwise name the local rust-src under ~/.rustup.
SYSROOT="$(cd "$MIDI_TO_SCORE" && rustc --print sysroot)"
export RUSTFLAGS="${RUSTFLAGS:-} --remap-path-prefix=$SYSROOT=/rust-sysroot \
--remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo --remap-path-prefix=$MIDI_TO_SCORE=/midi-to-score \
--remap-path-prefix=$WORK=/build"

for TARGET in aarch64-apple-ios aarch64-apple-ios-sim; do
    IPHONEOS_DEPLOYMENT_TARGET=18.0 cargo build --release --locked -p score-ffi \
        --manifest-path "$MIDI_TO_SCORE/Cargo.toml" --target "$TARGET"
    # Drop local symbols and debug info; the public C entry points stay exported.
    strip -S -x "$CARGO_TARGET_DIR/$TARGET/release/libscore_ffi.a" 2>/dev/null || true
done

HEADERS="$WORK/Headers"
mkdir -p "$HEADERS"
cp "$UPSTREAM_HEADER" "$HEADERS/midi_to_score.h"

rm -rf "$OUT_FRAMEWORK"
xcodebuild -create-xcframework \
    -library "$CARGO_TARGET_DIR/aarch64-apple-ios/release/libscore_ffi.a" -headers "$HEADERS" \
    -library "$CARGO_TARGET_DIR/aarch64-apple-ios-sim/release/libscore_ffi.a" -headers "$HEADERS" \
    -output "$OUT_FRAMEWORK"

mkdir -p "$HERE/Headers"
cp "$UPSTREAM_HEADER" "$OUT_HEADER"

for LIB in "$OUT_FRAMEWORK"/*/libscore_ffi.a; do
    if strings "$LIB" | grep -F -e "$HOME" -e "$MIDI_TO_SCORE" -e "$WORK" >/dev/null; then
        echo "warning: $LIB still contains a local path" >&2
    fi
done

COMMIT="$(git -C "$MIDI_TO_SCORE" describe --tags --always 2>/dev/null || echo unknown)"
echo "Built $OUT_FRAMEWORK from midi-to-score $COMMIT"
