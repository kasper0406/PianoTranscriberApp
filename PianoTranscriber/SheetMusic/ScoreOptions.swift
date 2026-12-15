//
//  ScoreOptions.swift
//  PianoTranscriber
//
//  How a transcription's sheet music is written for reading, chosen per piece: which notes it
//  prints (every note, or upstream's "clean" / "easy" learner simplification) and whether passages
//  played twice are printed once between repeat signs (upstream's repeat detection). Saved with
//  the transcription (`TranscriptionRecord.scoreOptions`).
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

        /// The engine's learner preset (`simplify`); nil prints every note.
        var simplify: String? {
            switch self {
            case .all: nil
            case .clean: "clean"
            case .easy: "easy"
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
    /// Print a passage played twice once, between repeat signs (with first and second endings).
    var foldRepeats = false

    static let foldRepeatsTitle = "Fold Repeats"
    static let foldRepeatsExplanation = "Repeated passages are printed once."

    /// Printing every note, repeats written out.
    var isDefault: Bool { self == ScoreOptions() }

    init(notes: Notes = .all, foldRepeats: Bool = false) {
        self.notes = notes
        self.foldRepeats = foldRepeats
    }

    private enum CodingKeys: String, CodingKey {
        case formatVersion, notes, foldRepeats
    }

    /// Missing or unknown values read as the default, so options saved by another version still open.
    init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let raw = try container.decodeIfPresent(String.self, forKey: .notes)
        notes = raw.flatMap(Notes.init(rawValue:)) ?? .all
        foldRepeats = (try? container.decodeIfPresent(Bool.self, forKey: .foldRepeats)) ?? false
    }

    /// `foldRepeats` is written only when on, so the bytes (and the roll bars' key) of options
    /// saved before it existed stay the same.
    func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(Self.formatVersion, forKey: .formatVersion)
        try container.encode(notes, forKey: .notes)
        if foldRepeats { try container.encode(true, forKey: .foldRepeats) }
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
        var foldRepeats = false
        var title: String
        var composer: String

        init(notes: ScoreOptions.Notes, foldRepeats: Bool = false, title: String, composer: String) {
            self.notes = notes
            self.foldRepeats = foldRepeats
            self.title = title
            self.composer = composer
        }

        var engraving: EngineResult.Engraving {
            EngineResult.Engraving(simplify: notes.simplify, title: title, composer: composer, foldRepeats: foldRepeats)
        }
    }

    /// The `ScoredSheet.id` it was written from.
    var sheetID: UUID
    var key: Key
    /// The MusicXML document.
    var document: String
    /// Its measures on the recording's time axis, in recording order (with repeats folded, each
    /// with the number printed and its pass).
    var bars: ScoreBars

    func matches(sheet: ScoredSheet, key: Key) -> Bool { sheetID == sheet.id && self.key == key }
}

extension ScoredSheet {
    /// The sheet written with `key`'s notes, repeats, title and composer: the engine engraves the
    /// scored result again (no networks run). Every note with repeats written out, the scored
    /// title and no composer is the sheet's own document. Safe off the main actor.
    func rendition(_ key: SheetRendition.Key) throws -> SheetRendition {
        if key.engraving == Self.adjustEngraving(title: title) {
            return SheetRendition(sheetID: id, key: key, document: document, bars: bars)
        }
        let document = try result.reEngrave(key.engraving)
        var bars: ScoreBars
        if key.foldRepeats && key.notes == .all {
            bars = ScoreBars(score: score, foldedDocument: document, map: score.metadata.repeatMap)
        } else if key.foldRepeats {
            // The engine's repeat map describes its folding of every note (the session's own
            // engraving), not of a simplified sheet: the bars are those of the same notes with
            // repeats written out, drawn without numbers when the sheet folds anything.
            var unfolded = key
            unfolded.foldRepeats = false
            bars = ScoreBars(score: score, document: try result.reEngrave(unfolded.engraving))
            if document.contains("<repeat ") { bars.numbered = false }
        } else {
            bars = ScoreBars(score: score, document: document)
        }
        return SheetRendition(sheetID: id, key: key, document: document, bars: bars)
    }
}
