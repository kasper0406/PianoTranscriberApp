//
//  TranscriptionRecord.swift
//  PianoTranscriber
//

import Foundation
import SwiftData

/// Where the audio of a saved transcription came from.
enum TranscriptionSource: String, Codable, Sendable {
    case imported
    /// Reserved for the recording feature.
    case recorded
}

/// A saved transcription. The audio lives in `TranscriptionLibrary.audioDirectory`; the notes and
/// pedal events are stored as one compact blob (`TranscriptionEvents`).
@Model
final class TranscriptionRecord {
    @Attribute(.unique) var id: UUID
    var title: String
    var createdAt: Date
    /// Length of the audio in seconds.
    var duration: Double
    /// Raw value of `TranscriptionSource` (see `source`).
    var sourceRawValue: String
    /// File name inside the library's audio directory. Never an absolute path: the app
    /// container moves between launches.
    var audioFilename: String
    var noteCount: Int
    /// The model that produced the notes (`TranscriptionEngine.modelIdentifier`).
    var modelIdentifier: String
    /// `TranscriptionEvents` encoded with `TranscriptionEvents.encoded()`.
    @Attribute(.externalStorage) var eventsData: Data

    var source: TranscriptionSource {
        TranscriptionSource(rawValue: sourceRawValue) ?? .imported
    }

    init(
        id: UUID,
        title: String,
        createdAt: Date,
        duration: Double,
        source: TranscriptionSource,
        audioFilename: String,
        noteCount: Int,
        modelIdentifier: String,
        eventsData: Data
    ) {
        self.id = id
        self.title = title
        self.createdAt = createdAt
        self.duration = duration
        self.sourceRawValue = source.rawValue
        self.audioFilename = audioFilename
        self.noteCount = noteCount
        self.modelIdentifier = modelIdentifier
        self.eventsData = eventsData
    }
}

/// The persisted notes and sustain pedal events of a transcription: a binary property list
/// with each event as an unkeyed tuple (see `TranscribedNote`'s `Codable` conformance).
struct TranscriptionEvents: Codable, Equatable, Sendable {
    static let currentFormatVersion = 1

    var formatVersion: Int
    /// Sorted by onset.
    var notes: [TranscribedNote]
    /// Sorted by onset.
    var pedals: [SustainPedalEvent]

    init(notes: [TranscribedNote], pedals: [SustainPedalEvent]) {
        formatVersion = Self.currentFormatVersion
        self.notes = notes
        self.pedals = pedals
    }

    func encoded() throws -> Data {
        let encoder = PropertyListEncoder()
        encoder.outputFormat = .binary
        return try encoder.encode(self)
    }

    static func decode(_ data: Data) throws -> TranscriptionEvents {
        try PropertyListDecoder().decode(TranscriptionEvents.self, from: data)
    }

    /// Decodes off the main actor; long recordings can hold tens of thousands of notes.
    @concurrent
    static func decodeInBackground(_ data: Data) async throws -> TranscriptionEvents {
        try decode(data)
    }
}
