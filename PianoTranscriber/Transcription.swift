//
//  Transcription.swift
//  PianoTranscriber
//

import Foundation

/// MIDI note number of the lowest piano key (A0). Model key index `k` (0..<88) maps to MIDI `k + 21`.
let pianoLowestMidiKey = 21
let pianoKeyCount = 88

/// A transcribed note with absolute times in seconds from the start of the audio file.
struct TranscribedNote: Hashable, Sendable {
    var onset: Double
    /// When the note ends; what that means depends on the transcription (see `NoteEnd`).
    var offset: Double
    /// MIDI note number (21...108).
    var key: Int
    /// MIDI velocity (1...127).
    var velocity: Int

    var duration: Double { max(0, offset - onset) }
}

/// What a note's `offset` marks.
enum NoteEnd: Sendable, Equatable {
    /// When the key comes up (the finger release). The sustain pedal keeps the string sounding
    /// after that, so a note that rings on under the pedal has a short key-down length plus a
    /// pedal press that holds it. Transcriptions by model v0.5.0 and later (finger-release decoding).
    case keyRelease
    /// When the sound ends: the model folded the sustain pedal into the length. Transcriptions by
    /// models up to v0.4.0, kept as they were saved; their pedal presses were transcribed as well.
    case soundEnd
}

/// A sustain pedal (CC64) press, in seconds from the start of the audio file.
struct SustainPedalEvent: Hashable, Sendable {
    var onset: Double
    var offset: Double

    func contains(_ time: Double) -> Bool { onset <= time && time < offset }
}

// Notes and pedals are persisted as compact unkeyed tuples (`[onset, offset, key, velocity]` /
// `[onset, offset]`) instead of keyed objects, so a long transcription does not repeat the
// field names for every event. Doubles are stored as-is and round-trip exactly.
extension TranscribedNote: Codable {
    init(from decoder: Decoder) throws {
        var container = try decoder.unkeyedContainer()
        onset = try container.decode(Double.self)
        offset = try container.decode(Double.self)
        key = try container.decode(Int.self)
        velocity = try container.decode(Int.self)
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.unkeyedContainer()
        try container.encode(onset)
        try container.encode(offset)
        try container.encode(key)
        try container.encode(velocity)
    }
}

extension SustainPedalEvent: Codable {
    init(from decoder: Decoder) throws {
        var container = try decoder.unkeyedContainer()
        onset = try container.decode(Double.self)
        offset = try container.decode(Double.self)
    }

    func encode(to encoder: Encoder) throws {
        var container = encoder.unkeyedContainer()
        try container.encode(onset)
        try container.encode(offset)
    }
}

struct Transcription: Identifiable, Sendable {
    let id = UUID()
    let audioFileUrl: URL
    /// Sorted by onset.
    let notes: [TranscribedNote]
    /// Sorted by onset.
    let pedals: [SustainPedalEvent]
    /// What the notes' offsets mark: the key release for new transcriptions.
    let noteEnd: NoteEnd

    init(audioFileUrl: URL, notes: [TranscribedNote], pedals: [SustainPedalEvent] = [], noteEnd: NoteEnd = .keyRelease) {
        self.audioFileUrl = audioFileUrl
        self.notes = notes.sorted { ($0.onset, $0.key) < ($1.onset, $1.key) }
        self.pedals = pedals.sorted { $0.onset < $1.onset }
        self.noteEnd = noteEnd
    }
}

enum TranscriptionError: LocalizedError {
    case modelNotFound
    case incompatibleModel(String)
    case decoderVersionMismatch(found: UInt32, expected: UInt32)
    case audioReadFailed(Error)
    case resamplingFailed(Error?)
    case emptyAudio
    case audioTooLong(duration: TimeInterval, limit: TimeInterval)
    case modelLoadFailed(Error)
    case predictionFailed(Error)
    case decodingFailed

    /// Loading or running the model failed: trying again might work.
    var isModelFailure: Bool {
        switch self {
        case .modelLoadFailed, .predictionFailed: true
        default: false
        }
    }

    var errorDescription: String? {
        switch self {
        case .modelNotFound:
            "The transcription model is missing from the app bundle."
        case .incompatibleModel(let detail):
            "The transcription model is not compatible with this app version: \(detail)"
        case .decoderVersionMismatch(let found, let expected):
            "The note decoder library has API version \(found), but version \(expected) is required."
        case .audioReadFailed(let error):
            "The audio file could not be read: \(error.localizedDescription)"
        case .resamplingFailed(let error):
            "The audio could not be converted for transcription\(error.map { ": \($0.localizedDescription)" } ?? ".")"
        case .emptyAudio:
            "The audio file does not contain any audio."
        case .audioTooLong(let duration, let limit):
            "The recording is \(Int((duration / 60).rounded(.up))) minutes long. Recordings of up to \(Int(limit / 60)) minutes can be transcribed; please trim it and try again."
        case .modelLoadFailed(let error):
            "The transcription model could not be loaded: \(error.localizedDescription)"
        case .predictionFailed(let error):
            "The transcription model failed: \(error.localizedDescription)"
        case .decodingFailed:
            "The model output could not be decoded into notes."
        }
    }
}
