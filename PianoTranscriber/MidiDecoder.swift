//
//  MidiDecoder.swift
//  PianoTranscriber
//
//  Swift wrapper around the Rust `modelutil` C API v4 (see model_utils/Headers/ModelUtil.h).
//

import Foundation

/// The model output heads, accumulated window by window into contiguous
/// `(numWindows, framesPerWindow, channels)` Float16 buffers for the decoder.
struct ModelOutputHeads {
    enum Head: CaseIterable, Sendable {
        case onset, offset, frame, velocity, pedal

        /// Output feature name in the CoreML model.
        var featureName: String {
            switch self {
            case .onset: "onset"
            case .offset: "offset"
            case .frame: "frame"
            case .velocity: "velocity"
            case .pedal: "pedal"
            }
        }

        var keyPath: WritableKeyPath<ModelOutputHeads, [Float16]> {
            switch self {
            case .onset: \.onset
            case .offset: \.offset
            case .frame: \.frame
            case .velocity: \.velocity
            case .pedal: \.pedal
            }
        }
    }

    let numWindows: Int
    let framesPerWindow: Int
    let pedalChannels: Int
    var onset: [Float16]
    var offset: [Float16]
    var frame: [Float16]
    var velocity: [Float16]
    var pedal: [Float16]

    init(numWindows: Int, framesPerWindow: Int, pedalChannels: Int = 3) {
        self.numWindows = numWindows
        self.framesPerWindow = framesPerWindow
        self.pedalChannels = pedalChannels
        let keyCount = numWindows * framesPerWindow * pianoKeyCount
        onset = Array(repeating: 0, count: keyCount)
        offset = onset
        frame = onset
        velocity = onset
        pedal = Array(repeating: 0, count: numWindows * framesPerWindow * pedalChannels)
    }

    func channels(of head: Head) -> Int {
        head == .pedal ? pedalChannels : pianoKeyCount
    }

    /// Copies one window of one head from a strided source buffer (strides in elements).
    mutating func store<Element: BinaryFloatingPoint>(
        _ source: UnsafeBufferPointer<Element>,
        frameStride: Int,
        channelStride: Int,
        head: Head,
        window: Int
    ) {
        let channels = channels(of: head)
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
}

enum MidiDecoder {
    static let requiredAPIVersion: UInt32 = 4

    static func checkAPIVersion() throws {
        let version = modelutil_api_version()
        guard version == requiredAPIVersion else {
            throw TranscriptionError.decoderVersionMismatch(found: version, expected: requiredAPIVersion)
        }
    }

    /// Stitches and decodes the heads with `extract_factored_midi_events_v4` using the library's default decode config
    /// (thresholds, gap and offset-confirmation hysteresis), with valid-frame tail trimming and without
    /// sustain-pedal note extension.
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
        var config = default_decode_config_v4()
        config.valid_frames = UInt64(max(0, validFrames))
        // Notes keep the length the key was held: the app shows the sustain pedal, plays it and
        // exports it as CC64, so extending notes to the pedal release as well would sustain twice.
        config.pedal_extend_threshold = 0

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
            try heads.offset.withUnsafeBufferPointer { offset in
                try heads.frame.withUnsafeBufferPointer { frame in
                    try heads.velocity.withUnsafeBufferPointer { velocity in
                        try heads.pedal.withUnsafeBufferPointer { pedal in
                            guard let result = extract_factored_midi_events_v4(
                                wrapper(onset, channels: pianoKeyCount),
                                wrapper(offset, channels: pianoKeyCount),
                                wrapper(frame, channels: pianoKeyCount),
                                wrapper(velocity, channels: pianoKeyCount),
                                wrapper(pedal, channels: heads.pedalChannels),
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
