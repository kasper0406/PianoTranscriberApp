//
//  Use this file to import your target's public headers that you would like to expose to Swift.
//

// C API of the Rust `modelutil` decoder (model_utils/ModelUtil.xcframework).
#include "ModelUtil.h"

// C API of the midi-to-score beat reconciler (model_utils/ScorerReconciler.xcframework).
#include "ScorerReconciler.h"

// C API of the midi-to-score engine, `crates/score-ffi` (model_utils/ScoreFFI.xcframework).
#include "midi_to_score.h"

// C API of the physically modelled piano (piano_emulator/PianoEmulator.xcframework), an
// experimental playback instrument; see PianoRoll/ModelledPiano.swift.
#include "piano_emulator.h"

// The Objective-C render blocks of the app's audio units (PianoRoll/AudioRenderShim.h).
#import "PianoRoll/AudioRenderShim.h"
