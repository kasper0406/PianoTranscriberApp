//
//  WindowLayout.swift
//  PianoTranscriber
//

import Foundation

/// Sample/frame arithmetic for slicing audio into overlapping model windows and stitching the
/// per-window outputs back together. Mirrors `load_and_slice_full_audio` (audio_to_midi_dataset.py)
/// and `compute_stitch_layout` (infer.py) in the audio-to-midi repo.
struct WindowLayout: Equatable, Sendable {
    /// Samples per channel in one model window (e.g. 80 000 = 5 s at 16 kHz).
    let windowSamples: Int
    /// Overlapping samples between consecutive windows (e.g. 8 000 = 0.5 s at 16 kHz).
    let overlapSamples: Int
    /// Output frames per window (e.g. 250 → 320 samples / 20 ms per frame).
    let framesPerWindow: Int
    let sampleRate: Double

    init(windowSamples: Int, overlapSamples: Int, framesPerWindow: Int, sampleRate: Double) {
        precondition(windowSamples > 0 && framesPerWindow > 0 && sampleRate > 0)
        self.windowSamples = windowSamples
        self.overlapSamples = min(max(0, overlapSamples), windowSamples - 1)
        self.framesPerWindow = framesPerWindow
        self.sampleRate = sampleRate
    }

    var stepSamples: Int { max(1, windowSamples - overlapSamples) }
    var hopSamples: Double { Double(windowSamples) / Double(framesPerWindow) }
    var windowDuration: Double { Double(windowSamples) / sampleRate }
    var overlapDuration: Double { Double(overlapSamples) / sampleRate }
    var secondsPerFrame: Double { windowDuration / Double(framesPerWindow) }

    /// `max(1, ceil((n - overlap) / step))`; the last window is zero-padded.
    func numberOfWindows(totalSamples: Int) -> Int {
        let remaining = totalSamples - overlapSamples
        guard remaining > 0 else { return 1 }
        return max(1, (remaining + stepSamples - 1) / stepSamples)
    }

    /// First sample (per channel) of window `index`.
    func windowStartSample(_ index: Int) -> Int { index * stepSamples }

    /// First stitched output frame of window `index` (hop-aligned: 0, 225, 450, … for 5 s / 0.5 s / 250 frames).
    func windowStartFrame(_ index: Int) -> Int {
        Int((Double(index * stepSamples) / hopSamples + 0.5).rounded(.down))
    }

    /// Number of stitched frames backed by real audio: `round(validSamples / hop)`, at least 1 for non-empty audio.
    /// Frames beyond this come from the zero padding of the last window and are trimmed by the decoder.
    func validFrames(validSamples: Int) -> Int {
        guard validSamples > 0 else { return 0 }
        return max(1, Int((Double(validSamples) / hopSamples + 0.5).rounded(.down)))
    }
}
