//
//  ScoreOptions.swift
//  PianoTranscriber
//
//  How a transcription's sheet music is written for reading, chosen per piece: which notes it
//  prints (every note, or upstream's "clean" / "easy" learner simplification). Saved with the
//  transcription (`TranscriptionRecord.scoreOptions`).
//
//  An option never changes what is scored (beats, bars, keys, the corrections): it only changes
//  how the scored sheet is written. So a `ScoredSheet` (scored once for its corrections) is
//  written as a `SheetRendition` per option, title and composer, and the screen, the PDF, the
//  MusicXML file and the roll's bars all come from that one rendition. Adjusting always works on
//  the sheet as scored with every note (`ScoredSheet.document`), whose bars are the ones the
//  corrections are made in.
//

import Foundation

struct ScoreOptions: Codable, Equatable, Hashable, Sendable {
    /// Which notes the score prints.
    enum Notes: String, Codable, CaseIterable, Sendable {
        case all
        case clean
        case easy

        /// The writer's learner preset; nil prints every note.
        var simplify: ScoreSimplify.Mode? {
            switch self {
            case .all: nil
            case .clean: .clean
            case .easy: .easy
            }
        }

        var title: String {
            switch self {
            case .all: "All Notes"
            case .clean: "Cleaner"
            case .easy: "Easier"
            }
        }

        /// One line saying what the choice does.
        var explanation: String {
            switch self {
            case .all: "Every note that was played."
            case .clean: "Drops stray quiet notes and thins big chords."
            case .easy: "Small chords and one voice in each hand."
            }
        }
    }

    static let formatVersion = 1

    var notes: Notes = .all

    /// Printing every note.
    var isDefault: Bool { self == ScoreOptions() }

    init(notes: Notes = .all) {
        self.notes = notes
    }

    private enum CodingKeys: String, CodingKey {
        case formatVersion, notes
    }

    /// Missing or unknown values read as the default, so options saved by another version still open.
    init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let raw = try container.decodeIfPresent(String.self, forKey: .notes)
        notes = raw.flatMap(Notes.init(rawValue:)) ?? .all
    }

    func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(Self.formatVersion, forKey: .formatVersion)
        try container.encode(notes, forKey: .notes)
    }

    /// JSON with sorted keys (the bytes saved with the transcription).
    func encoded() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return try encoder.encode(self)
    }

    /// The options saved as `data`; the default for none, or for bytes that can't be read.
    static func decode(_ data: Data?) -> ScoreOptions {
        guard let data, let options = try? JSONDecoder().decode(ScoreOptions.self, from: data) else { return ScoreOptions() }
        return options
    }
}

/// A scored sheet written for reading with one choice of options, title and composer.
struct SheetRendition: Sendable {
    struct Key: Hashable, Sendable {
        var notes: ScoreOptions.Notes
        var title: String
        var composer: String
    }

    /// The `ScoredSheet.id` it was written from.
    var sheetID: UUID
    var key: Key
    /// The MusicXML document.
    var document: String
    /// The result as `document` draws it: simplified (if it is) and with rolled chords snapped.
    var drawn: ScoreResult

    func matches(sheet: ScoredSheet, key: Key) -> Bool { sheetID == sheet.id && self.key == key }
}

extension ScoredSheet {
    /// The sheet written with `key`'s notes, title and composer. With every note, its own title and
    /// no composer it is the sheet's own document. Corrections (pinned clefs) apply as they do to
    /// the sheet. Pure: safe off the main actor, and every call prepares its own records.
    func rendition(_ key: SheetRendition.Key) throws -> SheetRendition {
        if key.notes == .all, key.title == result.title, key.composer == result.composer {
            return SheetRendition(sheetID: id, key: key, document: document, drawn: drawn)
        }
        var named = result
        named.title = key.title
        named.composer = key.composer
        let printed = MusicXMLWriter.printedRecords(named, simplify: key.notes.simplify.map(ScoreSimplify.Config.preset))
        let clefs = corrections.clefSegments(sections: sections, autoClefs: autoClefs)
            .map { Self.fitted($0, numBars: printed.layout.lastMeasure) }
        let document = try MusicXMLWriter.document(printed: printed, clefSegments: clefs)
        var drawn = printed.result
        drawn.title = result.title
        drawn.composer = result.composer
        return SheetRendition(sheetID: id, key: key, document: document, drawn: drawn)
    }

    /// Clef segments made for the sheet's measures, fitted to `numBars` measures: simplification
    /// can leave a different last measure (trailing notes dropped).
    static func fitted(_ segments: [Int: [MusicXMLWriter.ClefSegment]], numBars: Int) -> [Int: [MusicXMLWriter.ClefSegment]] {
        let bars = max(1, numBars)
        var out: [Int: [MusicXMLWriter.ClefSegment]] = [:]
        for (staff, segs) in segments {
            var fitted = segs.filter { $0.startBar < bars }.map {
                MusicXMLWriter.ClefSegment(startBar: $0.startBar, endBar: min($0.endBar, bars), clef: $0.clef)
            }
            guard !fitted.isEmpty else { continue }
            fitted[fitted.count - 1].endBar = bars
            out[staff] = fitted
        }
        return out
    }
}
