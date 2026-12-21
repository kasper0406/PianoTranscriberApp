//
//  TranscriptionRecord.swift
//  PianoTranscriber
//

import Foundation
import SwiftData

/// Where the audio of a saved transcription came from.
enum TranscriptionSource: String, Codable, Sendable {
    case imported
    /// Recorded with the microphone in the app; the library's file is the only copy.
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
    /// False for a recording that is saved but whose transcription has not succeeded yet (it was
    /// cancelled, failed, or the app was closed meanwhile): it has no notes and no model, and the
    /// library offers to transcribe it instead of opening the player. The default lets stores
    /// written before this property existed open unchanged (all their records are transcribed).
    var isTranscribed: Bool = true
    /// The user's sheet music corrections (`ScoreCorrections.encoded()`), nil for none. Optional
    /// so stores written before it existed open unchanged.
    var scoreCorrections: Data?
    /// The score's printed bars for the piano roll (`StoredScoreBars`), saved so the roll does not
    /// score again; nil until first computed. Used only while its key matches the scorer build, the
    /// events and the corrections (otherwise recomputed and replaced). Optional so stores written
    /// before it existed open unchanged.
    var scoreBars: Data?
    /// The beat tracker output earlier versions saved (a few MB). No longer read: midi-to-score's
    /// engine can't start from it. Kept in the schema so stores open unchanged; cleared when the
    /// record's bars are next saved.
    @Attribute(.externalStorage) var scorerBeats: Data?
    /// The sheet music options chosen for this piece (`ScoreOptions.encoded()`), nil for the
    /// default (every note, repeats folded). Optional, as `scoreBars`.
    var scoreOptions: Data?
    /// The composer shown on the sheet music (and written into its MusicXML), nil for none.
    /// Optional, as `scoreBars`.
    var composer: String?

    var source: TranscriptionSource {
        TranscriptionSource(rawValue: sourceRawValue) ?? .imported
    }

    /// False once the record has been deleted: its other properties must not be read then.
    var isAvailable: Bool { !isDeleted && modelContext != nil }

    init(
        id: UUID,
        title: String,
        createdAt: Date,
        duration: Double,
        source: TranscriptionSource,
        audioFilename: String,
        noteCount: Int,
        modelIdentifier: String,
        eventsData: Data,
        isTranscribed: Bool = true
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
        self.isTranscribed = isTranscribed
    }
}

/// The persisted notes and sustain pedal events of a transcription: a binary property list
/// with each event as an unkeyed tuple (see `TranscribedNote`'s `Codable` conformance).
///
/// Format versions (the encoding is the same; the version says what a note's offset means):
/// - 1: the offset is when the sound ends, the sustain pedal folded in (`NoteEnd.soundEnd`;
///   models up to v0.4.0). Such records are kept, and shown and played as they were.
/// - 2: the offset is the key release, and the pedal presses sustain the notes
///   (`NoteEnd.keyRelease`; finger-release decoding, model v0.5.0 on).
struct TranscriptionEvents: Codable, Equatable, Sendable {
    static let currentFormatVersion = 2
    /// The last version whose offsets are sound ends.
    static let soundEndFormatVersion = 1

    var formatVersion: Int
    /// Sorted by onset.
    var notes: [TranscribedNote]
    /// Sorted by onset.
    var pedals: [SustainPedalEvent]

    init(notes: [TranscribedNote], pedals: [SustainPedalEvent], noteEnd: NoteEnd = .keyRelease) {
        formatVersion = noteEnd == .keyRelease ? Self.currentFormatVersion : Self.soundEndFormatVersion
        self.notes = notes
        self.pedals = pedals
    }

    /// What the stored offsets mean.
    var noteEnd: NoteEnd {
        formatVersion > Self.soundEndFormatVersion ? .keyRelease : .soundEnd
    }

    func encoded() throws -> Data {
        let encoder = PropertyListEncoder()
        encoder.outputFormat = .binary
        return try encoder.encode(self)
    }

    /// Throws for a version this build does not know, rather than guess what its offsets mean.
    static func decode(_ data: Data) throws -> TranscriptionEvents {
        let events = try PropertyListDecoder().decode(TranscriptionEvents.self, from: data)
        guard (1...currentFormatVersion).contains(events.formatVersion) else {
            throw DecodingError.dataCorrupted(.init(codingPath: [CodingKeys.formatVersion],
                                                    debugDescription: "Unsupported events format version \(events.formatVersion)"))
        }
        return events
    }

    /// Decodes off the main actor; long recordings can hold tens of thousands of notes.
    @concurrent
    static func decodeInBackground(_ data: Data) async throws -> TranscriptionEvents {
        try decode(data)
    }
}
