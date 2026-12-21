//
//  MidiDecoder.swift
//  PianoTranscriber
//
//  Swift wrapper around the Rust `modelutil` C API v4 (see model_utils/Headers/ModelUtil.h).
//

import Foundation

/// The model output heads the decoder reads, accumulated window by window into contiguous
/// `(numWindows, framesPerWindow, channels)` Float16 buffers.
///
/// Since v0.5.0 the model has two finger-release heads, `key_offset` and `key_frame`, that predict
/// when the key comes up rather than when the sound ends. The app decodes those in place of the
/// acoustic `offset` and `frame` heads (which hold the pedal-sustained sounding length), so the
/// model's `offset` and `frame` outputs are not read.
struct ModelOutputHeads {
    enum Head: CaseIterable, Sendable {
        case onset, keyOffset, keyFrame, velocity, pedal

        /// Output feature name in the CoreML model.
        var featureName: String {
            switch self {
            case .onset: "onset"
            case .keyOffset: "key_offset"
            case .keyFrame: "key_frame"
            case .velocity: "velocity"
            case .pedal: "pedal"
            }
        }

        var keyPath: WritableKeyPath<ModelOutputHeads, [Float16]> {
            switch self {
            case .onset: \.onset
            case .keyOffset: \.keyOffset
            case .keyFrame: \.keyFrame
            case .velocity: \.velocity
            case .pedal: \.pedal
            }
        }
    }

    let numWindows: Int
    let framesPerWindow: Int
    var onset: [Float16]
    var keyOffset: [Float16]
    var keyFrame: [Float16]
    var velocity: [Float16]
    var pedal: [Float16]

    init(numWindows: Int, framesPerWindow: Int) {
        self.numWindows = numWindows
        self.framesPerWindow = framesPerWindow
        let keyCount = numWindows * framesPerWindow * pianoKeyCount
        onset = Array(repeating: 0, count: keyCount)
        keyOffset = onset
        keyFrame = onset
        velocity = onset
        pedal = Array(repeating: 0, count: numWindows * framesPerWindow * Self.channels(of: .pedal))
    }

    /// The channels of a head: the 88 keys, or the decoder's sustain pedal channels.
    static func channels(of head: Head) -> Int {
        head == .pedal ? Int(NUM_PEDAL_CHANNELS) : pianoKeyCount
    }

    /// Copies one window of one head from a strided source buffer (strides in elements).
    mutating func store<Element: BinaryFloatingPoint>(
        _ source: UnsafeBufferPointer<Element>,
        frameStride: Int,
        channelStride: Int,
        head: Head,
        window: Int
    ) {
        let channels = Self.channels(of: head)
        let base = window * framesPerWindow * channels
        let frames = framesPerWindow
        self[keyPath: head.keyPath].withUnsafeMutableBufferPointer { destination in
            for t in 0..<frames {
                let srcRow = t * frameStride
                let dstRow = base + t * channels
                for c in 0..<channels {
                    destination[dstRow + c] = Float16(source[srcRow + c * channelStride])
                }
            }
        }
    }

    /// Whether one window of one head holds NaN or infinity.
    func containsNonFinite(head: Head, window: Int) -> Bool {
        let count = framesPerWindow * Self.channels(of: head)
        return self[keyPath: head.keyPath][(window * count)..<((window + 1) * count)].contains { !$0.isFinite }
    }
}

enum MidiDecoder {
    static let requiredAPIVersion: UInt32 = 4

    static func checkAPIVersion() throws {
        let version = modelutil_api_version()
        guard version == requiredAPIVersion else {
            throw TranscriptionError.decoderVersionMismatch(found: version, expected: requiredAPIVersion)
        }
    }

    /// The calibrated finger-release preset of audio-to-midi v0.5.0, unchanged in v0.7.0 (`labels.FINGER_RELEASE_DECODE_CONFIG`,
    /// what `infer.py --finger-release` uses): onset 0.40, key_offset 0.15, key_frame 0.30, no
    /// offset-confirmation hysteresis, a minimum gap of one frame and no sustain-pedal note extension.
    /// Pedal thresholds and the velocity readout keep the library defaults (0.3 and peak), as in Python.
    static func fingerReleaseConfig(validFrames: Int) -> CDecodeConfigV4 {
        var config = default_decode_config_v4()
        config.onset_threshold = 0.40
        config.offset_threshold = 0.15 // applied to key_offset
        config.frame_threshold = 0.30 // applied to key_frame
        config.min_gap_frames = 1
        // Notes end when the key comes up; the sustain pedal is decoded separately and played and
        // exported as CC64, so extending the notes to the pedal release would sustain them twice.
        config.pedal_extend_threshold = 0
        config.offset_confirm_frame_threshold = 0
        config.offset_confirm_frames = 0
        config.valid_frames = UInt64(max(0, validFrames))
        return config
    }

    /// Stitches and decodes the heads with `extract_factored_midi_events_v4` using the finger-release
    /// preset: `key_offset` and `key_frame` take the places of the decoder's offset and frame inputs.
    /// Notes end at the key release; sustain pedal presses come back as separate events.
    /// - Parameters:
    ///   - overlap: window overlap in seconds.
    ///   - secondsPerFrame: output frame duration in seconds.
    ///   - validFrames: stitched frames backed by real audio; frames beyond come from zero padding and are trimmed.
    static func decode(
        _ heads: ModelOutputHeads,
        overlap: Double,
        secondsPerFrame: Double,
        validFrames: Int
    ) throws -> (notes: [TranscribedNote], pedals: [SustainPedalEvent]) {
        var config = fingerReleaseConfig(validFrames: validFrames)

        let windows = UInt64(heads.numWindows)
        let frames = UInt64(heads.framesPerWindow)
        func wrapper(_ buffer: UnsafeBufferPointer<Float16>, channels: Int) -> MLMultiArrayWrapper3 {
            let c = UInt64(channels)
            return MLMultiArrayWrapper3(
                strides: (frames * c, c, 1),
                dims: (windows, frames, c),
                data: UnsafeRawPointer(buffer.baseAddress)?.assumingMemoryBound(to: UInt8.self)
            )
        }

        return try heads.onset.withUnsafeBufferPointer { onset in
            try heads.keyOffset.withUnsafeBufferPointer { keyOffset in
                try heads.keyFrame.withUnsafeBufferPointer { keyFrame in
                    try heads.velocity.withUnsafeBufferPointer { velocity in
                        try heads.pedal.withUnsafeBufferPointer { pedal in
                            guard let result = extract_factored_midi_events_v4(
                                wrapper(onset, channels: pianoKeyCount),
                                wrapper(keyOffset, channels: pianoKeyCount),
                                wrapper(keyFrame, channels: pianoKeyCount),
                                wrapper(velocity, channels: pianoKeyCount),
                                wrapper(pedal, channels: ModelOutputHeads.channels(of: .pedal)),
                                overlap,
                                secondsPerFrame,
                                &config
                            ) else {
                                throw TranscriptionError.decodingFailed
                            }
                            defer { free_transcription_result_v4(result) }
                            return convert(result.pointee)
                        }
                    }
                }
            }
        }
    }

    private static func convert(_ result: TranscriptionResultV4) -> (notes: [TranscribedNote], pedals: [SustainPedalEvent]) {
        let notes = UnsafeBufferPointer(start: result.notes_ptr, count: Int(result.notes_length)).map { note in
            TranscribedNote(
                onset: Double(note.onset_sec),
                offset: Double(note.offset_sec),
                key: Int(note.key) + pianoLowestMidiKey,
                velocity: min(max(Int(note.velocity), 1), 127)
            )
        }
        let pedals = UnsafeBufferPointer(start: result.pedals_ptr, count: Int(result.pedals_length)).map { pedal in
            SustainPedalEvent(onset: Double(pedal.onset_sec), offset: Double(pedal.offset_sec))
        }
        return (notes, pedals)
    }
}
