//
//  ScoreCorrectionsTests.swift
//  PianoTranscriberTests
//
//  The sheet music correction model: corrections to the engine's locks, persistence, sections and
//  their bar anchoring, edits, re-scoring, undo and changes that don't fit the beats, taps on the
//  score, and pinned metres as midi-to-score's engine prints them.
//
//  Logic of the app's own (sections, edits, the model, taps) is tested on synthetic engine
//  scores (`SyntheticScore`); what the engine makes of the corrections, on the reference cases
//  (`Fixtures/ScoreEngine`) with the networks replayed, or with the bundled Core ML models where
//  a correction changes what the networks are asked.
//

import SwiftData
import XCTest
@testable import PianoTranscriber

// MARK: - Synthetic scores

/// Engine scores made by hand, for the parts of the app that read them (sections, bars, taps).
enum SyntheticScore {
    static func measure(_ number: Int, timeSignature: String = "4/4", quarters: (Double, Double), seconds: (Double, Double),
                        pickup: Bool = false) -> EngineScore.Measure {
        EngineScore.Measure(measure: number, isPickup: pickup, displayTimeSignature: timeSignature, nominalTimeSignature: timeSignature,
                            startBeat: quarters.0, endBeat: quarters.1, startQuarter: quarters.0, endQuarter: quarters.1,
                            startSec: seconds.0, endSec: seconds.1)
    }

    static func note(_ id: String, pitch: Int, sec: Double, quarter: Double, measure: Int, grace: Bool = false) -> EngineScore.Note {
        EngineScore.Note(noteId: id, pitch: pitch, onsetSec: sec, onsetQuarter: quarter, measure: measure, isGrace: grace)
    }

    static func score(measures: [EngineScore.Measure], beats: [Double], notes: [EngineScore.Note],
                      keys: [EngineScore.KeySegment] = [], key: ScoreKey = ScoreKey(fifths: 0, mode: "major")) -> EngineScore {
        let downbeats = measures.filter { !$0.isPickup }.compactMap { m in beats.firstIndex { abs($0 - m.startSec) < 1e-9 } }
        return EngineScore(hasScore: true,
                           score: .init(beatGrid: .init(beatsSec: beats, downbeatIndices: downbeats, locks: nil), keyFifths: key.fifths,
                                        keyMode: key.mode, notes: notes, title: "Synthetic", composer: ""),
                           metadata: .init(keySegments: keys, measureMap: measures, repeatMap: nil, trimOffsetSec: 0))
    }

    /// `bars` bars of four beats, a beat every `beatSeconds` from `offset` (bar lines at 1, 3, 5,
    /// ... s), printed 4/4 for bars 1-4 and 3/4 from bar 5, in E♭ major and from bar 7 in A minor;
    /// one note, in the last bar.
    static func standard(bars: Int = 10, offset: Double = 1.0, beatSeconds: Double = 0.5,
                         notes: [EngineScore.Note]? = nil) -> EngineScore {
        let beats = (0..<(bars * 4)).map { offset + Double($0) * beatSeconds }
        var quarter = 0.0
        var measures: [EngineScore.Measure] = []
        for m in 1...bars {
            let length = m <= 4 ? 4.0 : 3.0
            measures.append(measure(m, timeSignature: m <= 4 ? "4/4" : "3/4", quarters: (quarter, quarter + length),
                                    seconds: (beats[(m - 1) * 4], offset + Double(m * 4) * beatSeconds)))
            quarter += length
        }
        let last = note("last", pitch: 48, sec: beats[beats.count - 1], quarter: quarter - 1, measure: bars)
        return score(measures: measures, beats: beats, notes: notes ?? [last],
                     keys: [EngineScore.KeySegment(startBar: 0, endBar: min(6, bars), fifths: -3, mode: "major"),
                            EngineScore.KeySegment(startBar: 6, endBar: bars, fifths: 0, mode: "minor")],
                     key: ScoreKey(fifths: -3, mode: "major"))
    }

    /// A document printing the measures `numbers` (all the app reads of a document's structure).
    static func document(_ numbers: [Int]) -> String {
        "<score-partwise><part id=\"P1\">" + numbers.map { "<measure number=\"\($0)\"></measure>" }.joined() + "</part></score-partwise>"
    }

    /// `score` as a scored sheet whose document prints every measure (or `printed`), with
    /// `corrections` and its sections derived from them.
    static func sheet(_ score: EngineScore, _ corrections: ScoreCorrections = ScoreCorrections(),
                      printed: [Int]? = nil) async throws -> ScoredSheet {
        let document = document(printed ?? score.metadata.measureMap.map(\.measure))
        let bars = ScoreBars(score: score, document: document)
        return ScoredSheet(result: try await carrier(), score: score, title: "Synthetic", document: document, bars: bars,
                           corrections: corrections, sections: ScoreSection.derive(score: score, bars: bars, corrections: corrections),
                           unappliedCorrections: 0, seconds: 0)
    }

    /// A real engine result for synthetic sheets to hold: nothing reads it while a sheet is read
    /// with every note and repeats written out (its rendition is its own document).
    private static let result = Task { try await ScoreEngineTests.score(EngineReference.load("fixture")).0.result }
    static func carrier() async throws -> EngineResult { try await result.value }
}

extension ScoreOptions {
    /// Reads the sheet as scored: the document corrections are made in.
    static let repeatsWrittenOut = ScoreOptions(foldRepeats: false)
}

/// Bar lines (recording seconds) of the full bars of `SyntheticScore.standard()`.
private let standardLines = (0..<10).map { 1.0 + 2.0 * Double($0) }

private func derive(_ score: EngineScore, _ corrections: ScoreCorrections) -> [ScoreSection] {
    let bars = ScoreBars(score: score, document: SyntheticScore.document(score.metadata.measureMap.map(\.measure)))
    return ScoreSection.derive(score: score, bars: bars, corrections: corrections)
}

/// A generated piece of `beats` beats at 120 bpm from 0.5 s: a bass note and a chord on every
/// other beat, a lighter chord between and a moving melody. The engine reads it in 4/4.
func generatedPiece(beats: Int) -> Transcription {
    var notes: [TranscribedNote] = []
    let melody = [72, 74, 76, 77, 79, 77, 76, 74]
    let bass = [36, 43, 41, 43]
    for pair in 0..<(beats / 2) {
        let t = 0.5 + Double(pair)
        func add(_ pitch: Int, _ onset: Double, _ duration: Double, _ velocity: Int) {
            notes.append(TranscribedNote(onset: onset, offset: onset + duration, key: pitch, velocity: velocity))
        }
        add(bass[pair % 4], t, 0.45, 100)
        for p in [60, 64, 67] { add(p, t, 0.225, 85) }
        add(melody[pair % 8], t + 0.25, 0.225, 60)
        for p in [64, 67] { add(p, t + 0.5, 0.225, 55) }
        add(melody[(pair + 3) % 8], t + 0.75, 0.225, 55)
    }
    return Transcription(audioFileUrl: URL(filePath: "/dev/null"), notes: notes, noteEnd: .keyRelease)
}

/// `lead_in_4_4` (the v0.4.3 port's fixture whose opening Model 2 shifted by a beat) as a
/// sustain-extended transcription: its `input.json` is kept for the pickup tests.
private func leadInTranscription() throws -> Transcription { try sheetMusicFixtureTranscription("lead_in_4_4") }

extension ScoredSheet {
    /// The engine's row for printed measure `number`.
    func measure(_ number: Int) -> EngineScore.Measure? { score.metadata.measureMap.first { $0.measure == number } }
    /// The grid's bar lines (downbeats), in recording seconds.
    var gridDownbeats: [Double] { score.score?.beatGrid.downbeatsSec ?? [] }
}

/// Upstream's `sync_time_sig_for_measure_length` (score-engraving `layout/metre.rs`, 24 divisions a
/// quarter): the time signature an irregular bar of `quarters` is printed with in `nominal`.
private func syncTimeSignature(quarters: Double, nominal: String) -> String {
    let parts = nominal.split(separator: "/").compactMap { Int($0) }
    guard parts.count == 2 else { return nominal }
    let (num, den) = (parts[0], parts[1])
    let mLen = Int((quarters * 24).rounded(.toNearestOrEven))
    let nomLen = max(1, Int((Double(num) * 4 / Double(den) * 24).rounded(.toNearestOrEven)))
    if mLen == nomLen || mLen <= 0 { return nominal }
    if den == 8 {
        if mLen % 36 == 0 && mLen >= 36 { return "\(3 * (mLen / 36))/8" }
        if mLen % 12 == 0 && mLen >= 12 { return "\(mLen / 12)/8" }
    } else if den == 16 && mLen % 6 == 0 && mLen >= 6 {
        return "\(mLen / 6)/16"
    }
    if den == 2 && mLen % 48 == 0 && mLen >= 48 { return "\(mLen / 48)/2" }
    if mLen % 24 == 0 && mLen >= 24 { return "\(mLen / 24)/4" }
    if mLen % 12 == 0 && mLen >= 12 { return "\(mLen / 12)/8" }
    if mLen % 6 == 0 && mLen >= 6 { return "\(mLen / 6)/16" }
    if mLen % 3 == 0 && mLen >= 3 { return "\(mLen / 3)/32" }
    return nominal
}

/// The length in quarters of `nominal` ("3/4" is 3).
private func quartersPerBar(_ nominal: String) -> Double {
    let parts = nominal.split(separator: "/").compactMap { Double($0) }
    return parts.count == 2 ? parts[0] * 4 / parts[1] : 0
}

final class ScoreCorrectionsTests: XCTestCase {

    // MARK: - Sections

    func testAutomaticSectionsFollowTimeSignatureAndKeyChangesOnly() {
        let sections = derive(SyntheticScore.standard(), ScoreCorrections())
        XCTAssertEqual(sections.map { [$0.startBar, $0.endBar] }, [[0, 4], [4, 6], [6, 10]])
        XCTAssertEqual(sections.map(\.label), ["Bars 1–4 · 4/4 · E♭ major", "Bars 5–6 · 3/4 · E♭ major", "Bars 7–10 · 3/4 · A minor"])
        XCTAssertEqual(sections.map(\.startSec), [0, 9, 13], "anchored at their bar lines")
        XCTAssertTrue(sections.allSatisfy { $0.pins.isEmpty })
    }

    /// A section stored at t starts at the first bar line at or after t − 0.15 s: the bars a lock
    /// from that time governs.
    func testSectionStartBarFollowsTheLockRule() {
        // Bar lines at 1, 3, 5, ..., 19 s.
        func start(_ t: Double) -> Int { SectionBars.startBar(atSeconds: t, lines: standardLines) }
        XCTAssertEqual(start(-4), 0)
        XCTAssertEqual(start(0), 0)
        XCTAssertEqual(start(1.1), 0, "the 1 s line is within the lead")
        XCTAssertEqual(start(1.2), 1, "the 1 s line is before the lock: the next bar")
        XCTAssertEqual(start(2.0), 1)
        XCTAssertEqual(start(3.0), 1)
        XCTAssertEqual(start(9), 4)
        XCTAssertEqual(start(500), 10, "after the last bar line: no bar")
        XCTAssertEqual(SectionBars.startBar(atSeconds: 3, lines: []), 0)
        XCTAssertEqual(ScoreCorrections.lockTime(forStart: 9), 8.85)
        XCTAssertEqual(ScoreCorrections.lockTime(forStart: 0), 0)
    }

    /// Sections are stored in seconds; after re-scoring moves the bar lines each start follows the
    /// lock rule on the new bar lines, and a section that covers no bar is not shown (the later
    /// one keeps the bars).
    func testStoredSectionStartsFollowBarLinesAfterBarsMove() {
        var corrections = ScoreCorrections()
        corrections.sections = [.init(start: 0), .init(start: 4.9), .init(start: 9.05), .init(start: 9.1)]
        let sections = derive(SyntheticScore.standard(), corrections)
        XCTAssertEqual(sections.map(\.startBar), [0, 2, 4], "4.9 s → the 5 s line, 9.05 and 9.1 s → the 9 s line once")
        XCTAssertEqual(sections.map(\.endBar), [2, 4, 10])
        XCTAssertEqual(sections.map(\.startSec), [0, 4.9, 9.1], "the stored anchors are kept; the later of two on one bar wins")

        // The same corrections against a slower, later grid (bar lines at 1.6, 4.0, 6.4, 8.8, 11.2, ... s):
        // the 4.0 s line is before a lock from 4.75 s, so that section starts at the 6.4 s line.
        let after = derive(SyntheticScore.standard(bars: 8, offset: 1.6, beatSeconds: 0.6), corrections)
        XCTAssertEqual(after.map(\.startBar), [0, 2, 4])
        XCTAssertEqual(after.map(\.barsLabel), ["Bars 1–2", "Bars 3–4", "Bars 5–8"])
    }

    /// Finding 7: of sections that land on one bar the later one is shown (its pins), and edits
    /// from the inspector go to that section.
    func testSectionsOnOneBarUseOneCollisionRuleForPins() {
        let score = SyntheticScore.standard()
        var c = ScoreCorrections()
        let aMinor = ScoreKey(fifths: 0, mode: "minor"), dMajor = ScoreKey(fifths: 2, mode: "major")
        c.sections = [.init(start: 0), .init(start: 5.0, pins: .init(key: aMinor)), .init(start: 5.05, pins: .init(key: dMajor))]
        let derived = derive(score, c)
        XCTAssertEqual(derived.map(\.startBar), [0, 2])
        XCTAssertEqual(derived[1].pins.key, dMajor)

        // An edit acts on the shown sections: the hidden one goes, the shown one changes.
        c.updatePins(section: 1, derived: derived) { $0.leftHandClef = .treble }
        XCTAssertEqual(c.sections.map(\.start), [0, 5.05])
        XCTAssertEqual(c.sections[1].pins, .init(key: dMajor, leftHandClef: .treble))
        XCTAssertFalse(c.sections.contains { $0.pins.key == aMinor })

        c.mergeWithPrevious(section: 1, derived: derive(score, c))
        XCTAssertEqual(c.sections.map(\.start), [0])
    }

    /// Pins the engine can't be given are counted (and so said to be unapplied), never dropped
    /// silently, and place no bar lines; merging never manufactures one from a time signature the
    /// engine wrote itself.
    @MainActor
    func testPinsTheEngineCannotTakeAreCountedAndNeverMade() {
        var c = ScoreCorrections()
        c.sections = [.init(start: 0, pins: .init(timeSignature: "7/8")), .init(start: 4, pins: .init(beatScale: -1)),
                      .init(start: 8, pins: .init(timeSignature: "3/4", beatScale: 2))]
        XCTAssertEqual(c.unsentPinCount, 2)
        XCTAssertEqual(c.engineLocks().filter { $0.kind != .downbeat }.map(\.kind), [.grouping, .writtenTS, .tempoScale])
        XCTAssertEqual(c.edgeLocks(), [8], "only the sent pins' edges")
        XCTAssertEqual(ScoreCorrections().unsentPinCount, 0)
        // Sections out of order: neither the one stored before its predecessor nor the one left
        // without a span is sent, and no edge is made between them.
        var unordered = ScoreCorrections()
        unordered.sections = [.init(start: 0), .init(start: 8, pins: .init(timeSignature: "7/8")), .init(start: 4, pins: .init(timeSignature: "3/4"))]
        XCTAssertEqual(unordered.unsentPinCount, 2)
        XCTAssertTrue(unordered.engineLocks().isEmpty)
        // Bar starts that aren't times are counted too.
        var marks = ScoreCorrections()
        marks.downbeats = [-1, 2, .infinity]
        XCTAssertEqual(marks.unsentPinCount, 2)
        XCTAssertEqual(marks.engineLocks().map(\.time), [2])
        // Written time signatures outside the picker that the engine has locks for are sent.
        var fiveEight = ScoreCorrections()
        fiveEight.sections = [.init(start: 0, pins: .init(timeSignature: "5/8"))]
        XCTAssertEqual(fiveEight.unsentPinCount, 0)
        XCTAssertEqual(fiveEight.engineLocks().map(\.value), [.int(7), .int(12)])
        // A start that isn't a time leaves its own section and the one before it without a span.
        var broken = ScoreCorrections()
        broken.sections = [.init(start: 0, pins: .init(timeSignature: "3/4")), .init(start: .nan, pins: .init(beatScale: 2))]
        XCTAssertEqual(broken.unsentPinCount, 2)
        XCTAssertTrue(broken.engineLocks().filter { $0.kind != .downbeat }.isEmpty)
        // A key the engine has no lock for; and out of order, keys that would overlap (the engine
        // refuses them) are not both sent.
        var keys = ScoreCorrections()
        keys.sections = [.init(start: 0, pins: .init(key: ScoreKey(fifths: 9, mode: "major"), leftHandClef: .treble))]
        XCTAssertEqual(keys.unsentPinCount, 1)
        XCTAssertEqual(keys.engineLocks().map(\.kind), [.clefTreble])
        keys.sections = [.init(start: 0, pins: .init(key: ScoreKey(fifths: 1, mode: "major"))), .init(start: 8), .init(start: 4),
                         .init(start: 6, pins: .init(key: ScoreKey(fifths: 2, mode: "major"), rightHandClef: .bass))]
        XCTAssertEqual(keys.unsentPinCount, 2)
        XCTAssertEqual(keys.engineLocks(), [EngineLock(kind: .keyMajor, time: 0, end: 7.85, value: .int(1))])
        // A pin not sent because of that adds no bar lines at its section's edges either.
        keys.sections = [.init(start: 0, pins: .init(key: ScoreKey(fifths: 1, mode: "major"))), .init(start: 8), .init(start: 4),
                         .init(start: 6, pins: .init(timeSignature: "3/4")), .init(start: 7)]
        XCTAssertEqual(keys.unsentPinCount, 1)
        XCTAssertEqual(keys.engineLocks(), [EngineLock(kind: .keyMajor, time: 0, end: 7.85, value: .int(1))])

        let key = ScoreKey(fifths: 0, mode: "major")
        var d = ScoreCorrections()
        d.sections = [.init(start: 0), .init(start: 5)]
        let derived = [ScoreSection(index: 0, startSec: 0, startBar: 0, endBar: 2, timeSignature: "other", key: key, pins: .init(),
                                    storedIndex: 0, endSec: 5),
                       ScoreSection(index: 1, startSec: 5, startBar: 2, endBar: 4, timeSignature: "4/4", key: key, pins: .init(),
                                    storedIndex: 1)]
        d.mergeWithPrevious(section: 1, derived: derived)
        XCTAssertEqual(d.sections.map(\.start), [0])
        XCTAssertNil(d.sections[0].pins.timeSignature, "\"other\" has no lock")
        // A pin merging kept that the picker doesn't offer is still one of its choices.
        var e = ScoreCorrections()
        e.sections = [.init(start: 0), .init(start: 5)]
        var fiveEightShown = derived[0]
        fiveEightShown.timeSignature = "5/8"
        e.mergeWithPrevious(section: 1, derived: [fiveEightShown, derived[1]])
        XCTAssertEqual(e.sections[0].pins.timeSignature, "5/8")
        let model = SheetMusicModel(stored: nil, options: .repeatsWrittenOut, score: { _, _ in throw CancellationError() }, save: { _ in })
        var shown = derived[0]
        shown.pins = .init(timeSignature: "5/8")
        XCTAssertEqual(model.timeSignatureChoices(for: shown), MetreChoice.labels + ["5/8"])
        shown.pins = .init(timeSignature: "3/4")
        XCTAssertEqual(model.timeSignatureChoices(for: shown), MetreChoice.labels)
        XCTAssertEqual(d.unsentPinCount, 0)
    }

    /// Review 2, finding 6: a hidden section never blocks an edit the shown sections allow; moving
    /// the shown boundary back past where the hidden one was stored works.
    func testHiddenSectionsDoNotBlockMoves() {
        let score = SyntheticScore.standard()
        var c = ScoreCorrections()
        c.sections = [.init(start: 0), .init(start: 5.0, pins: .init(timeSignature: "2/2")), .init(start: 5.05, pins: .init(key: ScoreKey(fifths: 2, mode: "major")))]
        let derived = derive(score, c)
        XCTAssertEqual(derived.map(\.startBar), [0, 2])
        XCTAssertEqual(derived.map(\.storedIndex), [0, 2])
        XCTAssertTrue(c.moveStart(ofSection: 1, to: 3, derived: derived), "back to the 3 s bar line")
        XCTAssertEqual(c.sections.map(\.start), [0, 3])
        XCTAssertEqual(c.sections[1].pins, .init(key: ScoreKey(fifths: 2, mode: "major")))
        XCTAssertEqual(derive(score, c).map(\.startBar), [0, 1])

        // Split and reset act on shown sections too.
        // Two sections on the 3 s bar line: the later one (3.05 s) is shown, and reset clears it.
        var d = ScoreCorrections()
        d.sections = c.sections + [.init(start: 3.05, pins: .init(beatScale: 2))]
        let shown = derive(score, d)
        XCTAssertEqual(shown.count, 2)
        XCTAssertEqual(shown[1].pins, .init(beatScale: 2), "the later of two on one bar line is shown")
        d.reset(section: 1, derived: shown)
        XCTAssertEqual(d.sections.map(\.start), [0, 3.05])
        XCTAssertEqual(d.sections[1].pins, .init())
    }

    // MARK: - Engine mapping

    func testCorrectionsMapToEngineLocks() {
        var corrections = ScoreCorrections()
        corrections.sections = [
            .init(start: 0, pins: .init(timeSignature: "12/8", beatScale: 0.5)),
            .init(start: 40, pins: .init(key: ScoreKey(fifths: -2, mode: "major"), rightHandClef: .bass)),
            .init(start: 75.5, pins: .init(timeSignature: "3/4")),
        ]
        corrections.downbeats = [12.25, 6.5]
        // Section locks start `boundaryLeadSec` (0.15 s) before the stored bar lines. Bar lines at
        // both edges of the 40 s section (its neighbours' pins place bars) and at the start of the
        // 75.5 s one, so that each section's bars are its own.
        XCTAssertEqual(corrections.engineLocks(), [
            EngineLock(kind: .grouping, time: 0, end: 39.85, value: .int(5)),
            EngineLock(kind: .writtenTS, time: 0, end: 39.85, value: .int(5)),
            EngineLock(kind: .tempoScale, time: 0, end: 39.85, value: .float(0.5)),
            EngineLock(kind: .keyMajor, time: 39.85, end: 75.35, value: .int(-2)),
            EngineLock(kind: .clefBass, time: 39.85, end: 75.35, value: .int(1)),
            EngineLock(kind: .grouping, time: 75.35, end: nil, value: .int(1)),
            EngineLock(kind: .writtenTS, time: 75.35, end: nil, value: .int(1)),
            EngineLock(kind: .downbeat, time: 6.5),
            EngineLock(kind: .downbeat, time: 12.25),
            EngineLock(kind: .downbeat, time: 40),
            EngineLock(kind: .downbeat, time: 75.5),
        ])
        XCTAssertEqual(corrections.edgeLocks(), [40, 75.5])
        // A section that pins only a key or clefs places no bars: no bar lines at its edges. A bar
        // start the user marked on a section edge is that bar line already.
        var keysOnly = ScoreCorrections()
        keysOnly.sections = [.init(start: 0), .init(start: 40, pins: .init(key: ScoreKey(fifths: 1, mode: "major"))), .init(start: 75.5)]
        XCTAssertEqual(keysOnly.edgeLocks(), [])
        XCTAssertEqual(keysOnly.engineLocks(), [EngineLock(kind: .keyMajor, time: 39.85, end: 75.35, value: .int(1))])
        XCTAssertTrue(keysOnly.changesScore)
        var onEdge = ScoreCorrections()
        onEdge.sections = [.init(start: 0), .init(start: 40, pins: .init(timeSignature: "3/4"))]
        onEdge.downbeats = [40.005]
        XCTAssertEqual(onEdge.edgeLocks(), [])
        XCTAssertTrue(corrections.changesScore)
        XCTAssertTrue(ScoreCorrections().engineLocks().isEmpty)
        XCTAssertFalse(ScoreCorrections().changesScore)
    }

    /// Every pinnable time signature has a pulse grouping and a written time signature of the
    /// engine's vocabularies, and nothing else is pinnable.
    func testEveryTimeSignatureChoiceHasAGroupingAndAWrittenTimeSignature() throws {
        for label in MetreChoice.labels {
            XCTAssertNotNil(MetreChoice.grouping(for: label), label)
            let id = try XCTUnwrap(MetreChoice.writtenTSID(for: label), label)
            XCTAssertEqual(MetreChoice.writtenTSNames[id], label)
        }
        XCTAssertNil(MetreChoice.writtenTSID(for: "other"))
        XCTAssertNil(MetreChoice.writtenTSID(for: "7/8"))
    }

    /// The lock vocabularies are upstream's (`Fixtures/ScoreEngine/vocabulary.json`, written by
    /// `make_engine_reference.py` from `scorer.m2.vocab`): every written time signature but
    /// "other" is sent with a pulse grouping whose compatible written time signatures include it.
    func testLockVocabulariesAreUpstreams() throws {
        struct Vocabulary: Decodable {
            var written_ts_names: [String]
            var pulse_grouping_names: [String]
            var compatible_written_ts_ids: [[Int]]
        }
        let url = try XCTUnwrap(Bundle(for: ScoreEngineTests.self).url(forResource: "vocabulary", withExtension: "json",
                                                                         subdirectory: "Fixtures/ScoreEngine"))
        let v = try JSONDecoder().decode(Vocabulary.self, from: Data(contentsOf: url))
        XCTAssertEqual(MetreChoice.writtenTSNames, v.written_ts_names)
        for (id, label) in v.written_ts_names.enumerated() {
            guard label != "other" else {
                XCTAssertNil(MetreChoice.grouping(for: label))
                continue
            }
            XCTAssertEqual(MetreChoice.writtenTSID(for: label), id, label)
            let g = try XCTUnwrap(MetreChoice.grouping(for: label), label)
            XCTAssertTrue(v.compatible_written_ts_ids[g].contains(id), "\(label) with \(v.pulse_grouping_names[g])")
        }
    }

    // MARK: - Edits

    func testSplitMoveMergeAndReset() {
        let score = SyntheticScore.standard()
        var c = ScoreCorrections()
        func derived() -> [ScoreSection] { derive(score, c) }

        // Pinning materialises the automatic sections.
        c.setPins(.init(timeSignature: "2/2"), section: 0, derived: derived())
        XCTAssertEqual(c.sections.map(\.start), [0, 9, 13])
        XCTAssertEqual(c.sections[0].pins.timeSignature, "2/2")

        // Split bars 1-4 at bar 3 (bar line at 5 s): both halves keep the pin.
        XCTAssertTrue(c.split(at: 5, derived: derived()))
        XCTAssertFalse(c.split(at: 5, derived: derived()), "a section already starts there")
        XCTAssertEqual(c.sections.map(\.start), [0, 5, 9, 13])
        XCTAssertEqual(c.sections[1].pins.timeSignature, "2/2")
        XCTAssertEqual(derived().map(\.startBar), [0, 2, 4, 6])

        // Move the start of bars 5-6 to bar 6 (11 s); not past its neighbours.
        XCTAssertTrue(c.moveStart(ofSection: 2, to: 11, derived: derived()))
        XCTAssertFalse(c.moveStart(ofSection: 2, to: 14, derived: derived()))
        XCTAssertFalse(c.moveStart(ofSection: 0, to: 1, derived: derived()), "the first section always starts the piece")
        XCTAssertEqual(derived().map(\.startBar), [0, 2, 5, 6])

        // Merge bar 6 (3/4, E♭) into bars 3-5 (2/2 pinned): the pin covers the merged range.
        c.mergeWithPrevious(section: 2, derived: derived())
        XCTAssertEqual(derived().map(\.startBar), [0, 2, 6])
        XCTAssertEqual(c.sections[1].pins, .init(timeSignature: "2/2"))

        // Merge two automatic sections that differ in key and time signature: the earlier one's
        // are pinned over both.
        c.reset(section: 1, derived: derived())
        XCTAssertEqual(c.sections[1].pins, .init())
        let before = derived()
        XCTAssertEqual(before[1].timeSignature, "4/4")
        XCTAssertEqual(before[2].key, ScoreKey(fifths: 0, mode: "minor"))
        c.mergeWithPrevious(section: 2, derived: before)
        XCTAssertEqual(c.sections.count, 2)
        XCTAssertEqual(c.sections[1].pins, .init(timeSignature: "4/4", key: ScoreKey(fifths: -3, mode: "major")))
        XCTAssertEqual(derived().map(\.startBar), [0, 2])
    }

    /// "Bar starts here" is offered for a note drawn on a bar's first beat but played well before
    /// the bar line (squeezed there), and not for a note played on the bar line.
    @MainActor
    func testBarStartsHereIsOfferedByPlayingTimeNotDrawnPosition() async {
        // Bar 2 starts at 3 s (quarter 4). Both notes are drawn on its first beat.
        let score = SyntheticScore.standard(notes: [SyntheticScore.note("early", pitch: 79, sec: 2.2, quarter: 4, measure: 2),
                                                    SyntheticScore.note("onTime", pitch: 63, sec: 3.01, quarter: 4, measure: 2)])
        let model = SheetMusicModel(stored: nil, options: .repeatsWrittenOut, score: { c, _ in try await SyntheticScore.sheet(score, c) }, save: { _ in })
        await model.load()
        let early = model.noteOnset(measureIndex: 1, offset: 0, length: 4, pitch: 79)
        XCTAssertEqual(early?.seconds, 2.2)
        XCTAssertEqual(early?.startsBar, false)
        XCTAssertEqual(model.noteOnset(measureIndex: 1, offset: 0, length: 4, pitch: 63)?.startsBar, true)
        XCTAssertNil(model.noteOnset(measureIndex: 1, offset: 2, length: 4, pitch: 79), "no note drawn near there")
    }

    func testBarStartsHereIsAskedForOncePerNote() {
        var c = ScoreCorrections()
        XCTAssertTrue(c.addDownbeat(at: 12.5))
        XCTAssertFalse(c.addDownbeat(at: 12.51))
        XCTAssertTrue(c.addDownbeat(at: 3))
        XCTAssertEqual(c.downbeats, [3, 12.5])
    }

    // MARK: - Persistence

    func testCorrectionsRoundTripAndNewerVersionsAreRefused() throws {
        var c = ScoreCorrections()
        c.sections = [.init(start: 0, pins: .init(timeSignature: "12/8", key: ScoreKey(fifths: -3, mode: "major"), beatScale: 2,
                                                  rightHandClef: .treble, leftHandClef: .bass)),
                      .init(start: 96.123456789)]
        c.downbeats = [6.042669425174625]
        let data = try c.encoded()
        XCTAssertEqual(try ScoreCorrections.decode(data), c, "times round-trip exactly")

        let newer = Data(#"{"version": 2, "sections": [], "downbeats": [], "somethingNew": 1}"#.utf8)
        XCTAssertThrowsError(try ScoreCorrections.decode(newer)) { error in
            XCTAssertEqual(error as? ScoreCorrections.DecodingFailure, .unsupportedVersion(2))
        }
        XCTAssertThrowsError(try ScoreCorrections.decode(Data("not json".utf8)))
        // Missing optional pins decode as automatic.
        let sparse = Data(#"{"version": 1, "sections": [{"start": 0, "pins": {}}], "downbeats": []}"#.utf8)
        XCTAssertEqual(try ScoreCorrections.decode(sparse).sections, [.init(start: 0)])
    }

    /// The section's likeliest time signatures come first; one the networks doubt is flagged until
    /// the user pins it.
    @MainActor
    func testUnlikelyTimeSignatureIsFlaggedAndTheLikelyOnesComeFirst() {
        let model = SheetMusicModel(stored: nil, options: .repeatsWrittenOut, score: { _, _ in throw CancellationError() }, save: { _ in })
        var section = derive(SyntheticScore.standard(), ScoreCorrections())[0]
        XCTAssertNil(model.unsureTimeSignature(section), "no evidence, no doubt")
        XCTAssertEqual(model.timeSignatureChoices(for: section), MetreChoice.labels)
        section.timeSignatureProbabilities = MetreChoice.normalised(["4/4": 0.2, "2/2": 0.3, "6/8": 0.1, "5/8": 0.4])
        XCTAssertEqual(section.timeSignatureProbabilities.count, 3, "only the picker's choices")
        XCTAssertEqual(try XCTUnwrap(model.unsureTimeSignature(section)), 1.0 / 3, accuracy: 1e-9)
        XCTAssertEqual(model.timeSignatureChoices(for: section).prefix(4), ["2/2", "4/4", "6/8", "2/4"])
        section.pins.timeSignature = "4/4"
        XCTAssertNil(model.unsureTimeSignature(section))
        section.pins.timeSignature = nil
        section.timeSignatureProbabilities = ["4/4": 0.5, "2/2": 0.5]
        XCTAssertNil(model.unsureTimeSignature(section))
    }

    /// Keys are offered by how well they fit the section's notes.
    func testKeysAreRankedByTheNotes() {
        func notes(_ pitches: [Int]) -> [EngineScore.Note] {
            pitches.enumerated().map { SyntheticScore.note("\($0.offset)", pitch: $0.element, sec: 1, quarter: 0, measure: 1) }
        }
        // E♭ major: its scale, with tonic, third and fifth played more.
        XCTAssertEqual(ScoreKey.ranked(for: notes([51, 63, 65, 67, 68, 70, 72, 74, 75, 67, 70, 63])).first, ScoreKey(fifths: -3, mode: "major"))
        XCTAssertEqual(ScoreKey.ranked(for: notes([45, 57, 59, 60, 62, 64, 65, 68, 69, 60, 64, 57])).first, ScoreKey(fifths: 0, mode: "minor"))
        XCTAssertEqual(ScoreKey.ranked(for: []).prefix(2), [ScoreKey(fifths: 0, mode: "major"), ScoreKey(fifths: 0, mode: "minor")])
        XCTAssertEqual(Set(ScoreKey.ranked(for: [])), Set(ScoreKey.all))
        XCTAssertEqual(ScoreKey(fifths: -2, mode: "major").tonicPitchClass, 10)
        XCTAssertEqual(ScoreKey(fifths: 4, mode: "minor").tonicPitchClass, 1)
    }

    /// Joining sections in different keys keeps the earlier one's over both.
    func testMergingPinsTheEarlierKey() {
        let score = SyntheticScore.standard()
        var c = ScoreCorrections()
        let derived = derive(score, c)
        XCTAssertEqual(derived.map(\.key.fifths), [-3, -3, 0])
        c.mergeWithPrevious(section: 2, derived: derived)
        XCTAssertEqual(c.sections.map(\.pins), [.init(), .init(key: ScoreKey(fifths: -3, mode: "major"))])
    }

    @MainActor
    func testNewerCorrectionsAreShownWithoutAndNotOverwritten() async throws {
        let newer = Data(#"{"version": 7, "sections": [], "downbeats": []}"#.utf8)
        var saved: [ScoreCorrections] = []
        let model = SheetMusicModel(stored: newer, options: .repeatsWrittenOut, score: { c, _ in try await SyntheticScore.sheet(SyntheticScore.standard(), c) },
                                    save: { saved.append($0) })
        XCTAssertTrue(model.ignoredNewerCorrections)
        XCTAssertEqual(model.corrections, ScoreCorrections())
        await model.load()
        XCTAssertEqual(model.sections.count, 3)
        XCTAssertTrue(saved.isEmpty, "loading never writes the stored corrections")
        XCTAssertEqual(model.correctionsNote, "Shown without corrections made by a newer version.")
    }

    /// Finding 2: corrections from a newer version are read-only: every edit is refused, nothing
    /// is saved, and the library never replaces them.
    @MainActor
    func testNewerCorrectionsCannotBeEdited() async throws {
        let newer = Data(#"{"version": 2, "sections": [{"start": 0, "pins": {}}], "downbeats": [3.5], "somethingNew": 1}"#.utf8)
        var saved: [ScoreCorrections] = []
        let model = SheetMusicModel(stored: newer, options: .repeatsWrittenOut, score: { c, _ in try await SyntheticScore.sheet(SyntheticScore.standard(), c) },
                                    save: { saved.append($0) })
        await model.load()
        XCTAssertTrue(model.isReadOnly)
        XCTAssertEqual(SheetMusicModel.readOnlyMessage,
                       "These corrections were made with a newer version of PianoTranscriber. Update the app to change them.")
        model.updatePins(section: 0) { $0.beatScale = 2 }
        model.setPins(.init(timeSignature: "3/4"), section: 1)
        model.split(atBar: 2)
        model.moveStart(ofSection: 2, toBar: 5)
        model.mergeWithPrevious(section: 1)
        model.reset(section: 0)
        model.barStarts(atSeconds: 4.2)
        model.undo()
        model.resetAll()
        await model.waitForUpdate()
        XCTAssertEqual(model.corrections, ScoreCorrections())
        XCTAssertNil(model.updating)
        XCTAssertFalse(model.canUndo)
        XCTAssertTrue(saved.isEmpty, "nothing is saved over the newer corrections")
        XCTAssertTrue(model.isReadOnly)
        await model.discardCorrections()
        XCTAssertTrue(saved.isEmpty, "not even when asked to remove them")

        let container = try ModelContainer(for: TranscriptionRecord.self, configurations: ModelConfiguration(isStoredInMemoryOnly: true))
        let directory = FileManager.default.temporaryDirectory.appending(path: "ScoreCorrectionsTests-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        let library = try TranscriptionLibrary(modelContext: container.mainContext, audioDirectory: directory)
        let record = TranscriptionRecord(id: UUID(), title: "Piece", createdAt: .now, duration: 10, source: .imported,
                                         audioFilename: "a.wav", noteCount: 0, modelIdentifier: "m",
                                         eventsData: try TranscriptionEvents(notes: [], pedals: []).encoded())
        container.mainContext.insert(record)
        record.scoreCorrections = newer
        var c = ScoreCorrections()
        c.downbeats = [1.5]
        try library.saveScoreCorrections(c, for: record)
        XCTAssertEqual(record.scoreCorrections, newer)
        try library.saveScoreCorrections(ScoreCorrections(), for: record)
        XCTAssertEqual(record.scoreCorrections, newer, "not cleared either")
        XCTAssertTrue(ScoreCorrections.isFromNewerVersion(newer))
        XCTAssertFalse(ScoreCorrections.isFromNewerVersion(try c.encoded()))
        XCTAssertFalse(ScoreCorrections.isFromNewerVersion(Data("not json".utf8)))
    }

    /// Damaged stored corrections are shown without (and said so), and kept as they are: Adjust is
    /// unavailable until they are removed on purpose, which makes it available again.
    @MainActor
    func testUnreadableCorrectionsAreShownWithoutAndKeptUntilRemoved() async throws {
        var saved: [ScoreCorrections] = []
        let model = SheetMusicModel(stored: Data("not json".utf8), options: .repeatsWrittenOut,
                                    score: { c, _ in try await SyntheticScore.sheet(SyntheticScore.standard(), c) },
                                    save: { saved.append($0) })
        XCTAssertTrue(model.ignoredUnreadableCorrections)
        XCTAssertTrue(model.isReadOnly)
        await model.load()
        XCTAssertEqual(model.correctionsNote, "Saved corrections couldn't be read and aren't applied.")
        XCTAssertEqual(model.readOnlyReason?.canRemove, true)
        XCTAssertFalse(model.canEdit)
        model.barStarts(atSeconds: 4.2)
        await model.waitForUpdate()
        XCTAssertTrue(saved.isEmpty, "nothing is saved over the damaged corrections")

        await model.discardCorrections()
        XCTAssertEqual(saved, [ScoreCorrections()])
        XCTAssertFalse(model.ignoredUnreadableCorrections)
        XCTAssertFalse(model.isReadOnly)
        XCTAssertNil(model.correctionsNote)
        XCTAssertNil(model.readOnlyReason)
        model.barStarts(atSeconds: 4.2)
        await model.waitForUpdate()
        XCTAssertEqual(saved.last?.downbeats, [4.2])
    }

    /// Stored corrections that fail to score don't lock the piece out: it can be shown without
    /// them (they stay stored, Adjust is unavailable meanwhile), or they can be removed.
    @MainActor
    func testCorrectionsThatFailCanBeBypassedOrRemoved() async throws {
        var stored = ScoreCorrections()
        stored.downbeats = [4.2]
        var saved: [ScoreCorrections] = []
        let model = SheetMusicModel(stored: try stored.encoded(), options: .repeatsWrittenOut, score: { c, _ in
            if !c.downbeats.isEmpty { throw SheetMusicError.infeasibleCorrections }
            return try await SyntheticScore.sheet(SyntheticScore.standard(), c)
        }, save: { saved.append($0) })
        await model.load()
        guard case .failed = model.phase else { return XCTFail("\(model.phase)") }

        await model.showWithoutCorrections()
        guard case .ready = model.phase else { return XCTFail("\(model.phase)") }
        XCTAssertTrue(model.bypassingCorrections)
        XCTAssertTrue(model.isReadOnly)
        XCTAssertFalse(model.canEdit)
        XCTAssertEqual(model.corrections, stored, "still what is stored")
        XCTAssertEqual(model.sheet?.corrections, ScoreCorrections())
        XCTAssertEqual(model.correctionsNote, "Shown without your corrections.")
        XCTAssertEqual(model.readOnlyReason?.title, "Shown without corrections")
        XCTAssertEqual(model.readOnlyReason?.canRemove, true, "removable from the reading screen too")
        XCTAssertTrue(saved.isEmpty)

        await model.discardCorrections()
        XCTAssertEqual(saved, [ScoreCorrections()])
        XCTAssertEqual(model.corrections, ScoreCorrections())
        XCTAssertFalse(model.isReadOnly)
        XCTAssertTrue(model.canEdit)
        XCTAssertNil(model.correctionsNote)
    }

    @MainActor
    func testLibraryStoresCorrectionsWithTheRecord() throws {
        let container = try ModelContainer(for: TranscriptionRecord.self, configurations: ModelConfiguration(isStoredInMemoryOnly: true))
        let directory = FileManager.default.temporaryDirectory.appending(path: "ScoreCorrectionsTests-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        let library = try TranscriptionLibrary(modelContext: container.mainContext, audioDirectory: directory)
        let record = TranscriptionRecord(id: UUID(), title: "Piece", createdAt: .now, duration: 10, source: .imported,
                                         audioFilename: "a.wav", noteCount: 0, modelIdentifier: "m",
                                         eventsData: try TranscriptionEvents(notes: [], pedals: []).encoded())
        container.mainContext.insert(record)
        var c = ScoreCorrections()
        c.downbeats = [1.5]
        try library.saveScoreCorrections(c, for: record)
        XCTAssertEqual(try ScoreCorrections.decode(XCTUnwrap(record.scoreCorrections)), c)
        try library.saveScoreCorrections(ScoreCorrections(), for: record)
        XCTAssertNil(record.scoreCorrections, "no corrections are stored as none")
    }

    // MARK: - Re-scoring, undo and changes that don't fit

    @MainActor
    func testChangeThatDoesNotFitTheBeatsIsUndone() async throws {
        var saved: [ScoreCorrections] = []
        let model = SheetMusicModel(stored: nil, options: .repeatsWrittenOut, score: { c, _ in
            if !c.downbeats.isEmpty { throw SheetMusicError.infeasibleCorrections }
            return try await SyntheticScore.sheet(SyntheticScore.standard(), c)
        }, save: { saved.append($0) })
        await model.load()

        model.setPins(.init(timeSignature: "2/2"), section: 1)
        await model.waitForUpdate()
        XCTAssertEqual(model.sheet?.corrections.sections[1].pins.timeSignature, "2/2")
        XCTAssertEqual(saved.count, 1)
        XCTAssertEqual(model.undoStack.count, 1)

        let good = model.corrections
        model.barStarts(atSeconds: 4.2)
        await model.waitForUpdate()
        XCTAssertEqual(model.corrections, good, "the change is reverted")
        XCTAssertEqual(model.undoStack.count, 1, "and is not on the undo stack")
        XCTAssertEqual(model.notice, "That doesn't fit the beats here.")
        XCTAssertEqual(saved.count, 1, "a change that doesn't fit is never saved")
        XCTAssertEqual(model.sheet?.corrections, good)

        model.undo()
        await model.waitForUpdate()
        XCTAssertEqual(model.corrections, ScoreCorrections())
        XCTAssertEqual(model.sheet?.sections[1].pins, .init())
        XCTAssertEqual(saved.last, ScoreCorrections())
        XCTAssertFalse(model.canUndo)
    }

    /// Any other failure of a change is undone too, and its own message is shown.
    @MainActor
    func testChangeTheEngineFailsIsUndoneWithItsMessage() async throws {
        let model = SheetMusicModel(stored: nil, options: .repeatsWrittenOut, score: { c, _ in
            if !c.downbeats.isEmpty { throw SheetMusicError.engine("status 5: broken") }
            return try await SyntheticScore.sheet(SyntheticScore.standard(), c)
        }, save: { _ in })
        await model.load()
        model.barStarts(atSeconds: 4.2)
        await model.waitForUpdate()
        XCTAssertEqual(model.corrections, ScoreCorrections())
        XCTAssertEqual(model.notice, SheetMusicError.engine("status 5: broken").localizedDescription)
        XCTAssertTrue(model.canEdit)
    }

    /// A change in flight is never replaced by a newer one: the newer one is refused.
    @MainActor
    func testChangeInFlightIsNotReplaced() async throws {
        let gate = AsyncGate()
        var saved: [ScoreCorrections] = []
        let model = SheetMusicModel(stored: nil, options: .repeatsWrittenOut, score: { c, _ in
            if c.sections.first?.pins.timeSignature == "2/2" { await gate.wait() }
            try Task.checkCancellation()
            return try await SyntheticScore.sheet(SyntheticScore.standard(), c)
        }, save: { saved.append($0) })
        await model.load()
        model.setPins(.init(timeSignature: "2/2"), section: 0)
        model.setPins(.init(timeSignature: "3/4"), section: 0)
        await gate.open()
        await model.waitForUpdate()
        XCTAssertEqual(model.sheet?.corrections.sections.first?.pins.timeSignature, "2/2")
        XCTAssertEqual(saved.count, 1)
        XCTAssertEqual(model.undoStack.count, 1)
    }

    /// Finding 1 (review 1) and the serial edits of review 2: while one change is being scored no
    /// other change is taken; once it is scored the next one builds on it.
    @MainActor
    func testChangesAreMadeOneAtATime() async throws {
        let gate = AsyncGate()
        var saved: [ScoreCorrections] = []
        let model = SheetMusicModel(stored: nil, options: .repeatsWrittenOut, score: { c, _ in
            if c.sections.first?.pins == .init(timeSignature: "2/2") { await gate.wait() }
            try Task.checkCancellation()
            return try await SyntheticScore.sheet(SyntheticScore.standard(), c)
        }, save: { saved.append($0) })
        await model.load()
        XCTAssertTrue(model.canEdit)
        model.updatePins(section: 0) { $0.timeSignature = "2/2" }
        XCTAssertFalse(model.canEdit)
        XCTAssertNotNil(model.updating)
        let pending = model.corrections

        // Refused while the first is pending: settings, structure, bar starts and undo.
        model.updatePins(section: 0) { $0.beatScale = 2 }
        model.split(atBar: 2)
        model.moveStart(ofSection: 1, toBar: 5)
        model.mergeWithPrevious(section: 1)
        model.reset(section: 0)
        model.barStarts(atSeconds: 4.2)
        model.undo()
        XCTAssertEqual(model.corrections, pending)
        XCTAssertEqual(model.undoStack.count, 1)
        XCTAssertEqual(model.selectedSection, 0)

        await gate.open()
        await model.waitForUpdate()
        XCTAssertTrue(model.canEdit)
        model.updatePins(section: 0) { $0.beatScale = 2 }
        await model.waitForUpdate()
        XCTAssertEqual(model.sheet?.corrections.sections.first?.pins, .init(timeSignature: "2/2", beatScale: 2))
        XCTAssertEqual(saved.map { $0.sections.first?.pins }, [.init(timeSignature: "2/2"), .init(timeSignature: "2/2", beatScale: 2)])
        model.undo()
        await model.waitForUpdate()
        XCTAssertEqual(model.sections.first?.pins, .init(timeSignature: "2/2"), "undo takes back one change")
    }

    /// Review 2, finding 7: progress reported just before a scoring finishes cannot mark the
    /// score as updating again afterwards (which kept Share disabled).
    @MainActor
    func testLateProgressDoesNotReopenTheUpdate() async throws {
        let model = SheetMusicModel(stored: nil, options: .repeatsWrittenOut, score: { c, progress in
            progress(.placingNotes)
            // A report that reaches the main actor only after the scoring has finished.
            Task.detached {
                try? await Task.sleep(for: .milliseconds(20))
                progress(.writingScore)
            }
            return try await SyntheticScore.sheet(SyntheticScore.standard(), c)
        }, save: { _ in })
        await model.load()
        model.updatePins(section: 0) { $0.timeSignature = "2/2" }
        await model.waitForUpdate()
        // Let the late progress report arrive.
        try await Task.sleep(for: .milliseconds(150))
        XCTAssertNil(model.updating)
        XCTAssertTrue(model.isUpToDate)
        XCTAssertTrue(model.canEdit)
        guard case .ready = model.phase else { return XCTFail("\(model.phase)") }
    }

    /// Finding 6 (review 1) and 3 (review 2): a change that fails puts back exactly the
    /// corrections last scored, with their undo history, and nothing else was waiting to be lost.
    @MainActor
    func testFailedChangeRestoresTheLastScoredCorrections() async throws {
        let gate = AsyncGate()
        var saved: [ScoreCorrections] = []
        let model = SheetMusicModel(stored: nil, options: .repeatsWrittenOut, score: { c, _ in
            if !c.downbeats.isEmpty {
                await gate.wait()
                throw SheetMusicError.infeasibleCorrections
            }
            return try await SyntheticScore.sheet(SyntheticScore.standard(), c)
        }, save: { saved.append($0) })
        await model.load()
        model.updatePins(section: 1) { $0.beatScale = 2 }   // fits
        await model.waitForUpdate()
        let good = model.corrections
        XCTAssertEqual(saved, [good])

        model.barStarts(atSeconds: 4.2)                              // doesn't fit, still being scored ...
        model.updatePins(section: 2) { $0.timeSignature = "2/4" }    // ... so this is refused
        await gate.open()
        await model.waitForUpdate()
        XCTAssertEqual(model.corrections, good, "the valid earlier change stays")
        XCTAssertEqual(model.sheet?.corrections, good)
        XCTAssertEqual(model.undoStack, [ScoreCorrections()], "its undo step too")
        XCTAssertEqual(model.notice, SheetMusicModel.infeasibleMessage)
        XCTAssertEqual(saved, [good])
        XCTAssertTrue(model.canEdit)

        model.updatePins(section: 2) { $0.timeSignature = "2/4" }
        await model.waitForUpdate()
        XCTAssertEqual(saved.count, 2)
        XCTAssertTrue(try XCTUnwrap(saved.last).downbeats.isEmpty)
        XCTAssertEqual(saved.last?.sections[1].pins.beatScale, 2)
    }

    /// Review 2, finding 4: "Try again" while a change is being scored scores the corrections last
    /// saved, so the screen never shows a change that was not saved.
    @MainActor
    func testReloadDuringAChangeScoresTheSavedCorrections() async throws {
        let gate = AsyncGate()
        var saved: [ScoreCorrections] = []
        var scored: [ScoreCorrections] = []
        let model = SheetMusicModel(stored: nil, options: .repeatsWrittenOut, score: { c, _ in
            await MainActor.run { scored.append(c) }
            if c.sections.first?.pins.beatScale == 2 { await gate.wait() }
            try Task.checkCancellation()
            return try await SyntheticScore.sheet(SyntheticScore.standard(), c)
        }, save: { saved.append($0) })
        await model.load()
        model.updatePins(section: 0) { $0.beatScale = 2 }
        await Task.yield()
        await model.load()   // Try again
        await gate.open()
        await model.waitForUpdate()
        XCTAssertEqual(scored.last, ScoreCorrections(), "the reload scores what is saved")
        XCTAssertEqual(model.corrections, ScoreCorrections())
        XCTAssertEqual(model.sheet?.corrections, ScoreCorrections())
        XCTAssertFalse(model.canUndo, "the abandoned change leaves no undo step")
        XCTAssertTrue(saved.isEmpty)
        XCTAssertTrue(model.isUpToDate)
        XCTAssertTrue(model.sections.allSatisfy { $0.pins.isEmpty })
    }

    /// Review 3, finding 1: a change that is scored but can't be stored (the device is full) is
    /// undone like a change that doesn't fit, so the screen and sharing never show it.
    @MainActor
    func testChangeThatCannotBeSavedIsUndone() async throws {
        struct StorageFull: Error {}
        var saved: [ScoreCorrections] = []
        let model = SheetMusicModel(stored: nil, options: .repeatsWrittenOut, score: { c, _ in try await SyntheticScore.sheet(SyntheticScore.standard(), c) },
                                    save: { c in
            if c.sections.first?.pins.beatScale == 2 { throw StorageFull() }
            saved.append(c)
        })
        await model.load()
        model.updatePins(section: 0) { $0.beatScale = 2 }
        await model.waitForUpdate()
        XCTAssertEqual(model.corrections, ScoreCorrections())
        XCTAssertEqual(model.sheet?.corrections, ScoreCorrections(), "the score shown is the one saved")
        XCTAssertEqual(model.notice, SheetMusicModel.unsavedMessage)
        XCTAssertFalse(model.canUndo)
        XCTAssertTrue(model.isUpToDate)
        XCTAssertTrue(saved.isEmpty)

        model.updatePins(section: 0) { $0.timeSignature = "2/2" }
        await model.waitForUpdate()
        XCTAssertEqual(saved.count, 1, "the next change saves as usual")
        XCTAssertEqual(model.sheet?.corrections, saved.last)
    }

    /// Review 3, finding 2: leaving the screen drops a change still being scored; it is never saved
    /// later (where it would overwrite what a reopened screen saves), even if the scoring finishes.
    @MainActor
    func testLeavingTheScreenDropsTheChangeBeingScored() async throws {
        let gate = AsyncGate()
        var saved: [ScoreCorrections] = []
        let model = SheetMusicModel(stored: nil, options: .repeatsWrittenOut, score: { c, _ in
            // Finishes even when cancelled.
            if c.sections.first?.pins.timeSignature != nil { await gate.wait() }
            return try await SyntheticScore.sheet(SyntheticScore.standard(), c)
        }, save: { saved.append($0) })
        await model.load()
        model.updatePins(section: 0) { $0.timeSignature = "2/2" }
        model.cancel()   // the screen went away
        XCTAssertEqual(model.corrections, ScoreCorrections())
        XCTAssertNil(model.updating)
        await gate.open()
        await model.waitForUpdate()
        XCTAssertTrue(saved.isEmpty)
        XCTAssertEqual(model.sheet?.corrections, ScoreCorrections())
        XCTAssertFalse(model.canUndo)
    }

    /// Review 3, finding 8: a section start can't be moved onto a bar where another section starts
    /// (which would hide that section and later drop its pins).
    @MainActor
    func testSectionStartsCannotBeMovedOntoAnotherSection() async throws {
        var stored = ScoreCorrections()
        // B is stored a little before its bar line (9 s, bar 4); C starts at bar 6.
        stored.sections = [.init(start: 0), .init(start: 8.9, pins: .init(beatScale: 2)),
                           .init(start: 13, pins: .init(timeSignature: "2/2"))]
        let model = SheetMusicModel(stored: try stored.encoded(), options: .repeatsWrittenOut, score: { c, _ in try await SyntheticScore.sheet(SyntheticScore.standard(), c) },
                                    save: { _ in })
        await model.load()
        XCTAssertEqual(model.sections.map(\.startBar), [0, 4, 6])
        XCTAssertNil(model.nearbyBoundary(toBar: 4), "tapping B's bar line offers no move")
        XCTAssertEqual(model.nearbyBoundary(toBar: 7)?.index, 2)
        model.moveStart(ofSection: 2, toBar: 4)
        await model.waitForUpdate()
        XCTAssertEqual(model.corrections, stored)
        XCTAssertEqual(model.sections.map(\.startBar), [0, 4, 6])
    }

    /// A tap reports where a note is drawn in its measure; a pickup is drawn from its first note,
    /// so its notes are placed from the measure's end (where it meets bar 1): "Bar starts here"
    /// finds the note where the engine has it, not a quarter or so off.
    @MainActor
    func testBarStartsHereFindsTheTappedNoteInAPickup() async throws {
        // A two-quarter pickup (0-1 s) whose only note is on its second beat, then bars of four
        // quarters from 1 s.
        let beats = (0..<18).map { 0.5 * Double($0) }
        var measures = [SyntheticScore.measure(0, quarters: (0, 2), seconds: (0, 1), pickup: true)]
        for m in 1...4 {
            let q = 2 + 4 * Double(m - 1), s = 1 + 2 * Double(m - 1)
            measures.append(SyntheticScore.measure(m, quarters: (q, q + 4), seconds: (s, s + 2)))
        }
        let score = SyntheticScore.score(measures: measures, beats: beats, notes: [
            SyntheticScore.note("pickup", pitch: 70, sec: 0.5, quarter: 1, measure: 0),
            SyntheticScore.note("bar1", pitch: 72, sec: 1.5, quarter: 3, measure: 1),
        ])
        let model = SheetMusicModel(stored: nil, options: .repeatsWrittenOut, score: { c, _ in try await SyntheticScore.sheet(score, c) }, save: { _ in })
        await model.load()
        XCTAssertEqual(model.firstMeasureNumber, 0)
        // Drawn at the start of the pickup (one quarter long on the page) and on bar 1's second beat.
        XCTAssertEqual(model.noteOnset(measureIndex: 0, offset: 0, length: 1, pitch: 70)?.seconds, 0.5)
        XCTAssertEqual(model.noteOnset(measureIndex: 1, offset: 1, length: 4, pitch: 72)?.seconds, 1.5)
        XCTAssertEqual(model.noteOnset(measureIndex: 1, offset: 1, length: 4, pitch: 72)?.startsBar, false)
        XCTAssertNil(model.noteOnset(measureIndex: 0, offset: 1, length: 1.4, pitch: 70), "placed from the pickup's end, not its start")
        XCTAssertNil(model.noteOnset(measureIndex: 1, offset: 0, length: 4, pitch: 72))
        XCTAssertNil(model.noteOnset(measureIndex: 5, offset: 0, length: 4, pitch: 72), "no such measure")
        XCTAssertNil(model.noteOnset(measureIndex: 1, offset: .nan, length: 4, pitch: 72))
    }

    /// Review 3, finding 9: "Bar starts here" takes the tapped note, never one of another pitch,
    /// and nothing for a grace note.
    @MainActor
    func testBarStartsHereTakesOnlyTheTappedPitch() async throws {
        func note(_ id: String, pitch: Int, quarter: Double, sec: Double, grace: Bool) -> EngineScore.Note {
            SyntheticScore.note(id, pitch: pitch, sec: sec, quarter: quarter, measure: 2, grace: grace)
        }
        let score = SyntheticScore.standard(notes: [
            note("grace", pitch: 62, quarter: 5, sec: 3.45, grace: true),
            note("main", pitch: 60, quarter: 5.125, sec: 3.6, grace: false),
            // A grace note of the same pitch drawn just before its principal note.
            note("grace2", pitch: 67, quarter: 7, sec: 4.9, grace: true),
            note("main2", pitch: 67, quarter: 7, sec: 5.0, grace: false),
        ])
        let model = SheetMusicModel(stored: nil, options: .repeatsWrittenOut, score: { c, _ in try await SyntheticScore.sheet(score, c) }, save: { _ in })
        await model.load()
        // Measure 2 starts at quarter 4.
        XCTAssertNil(model.noteOnset(measureIndex: 1, offset: 1, length: 4, pitch: 62), "a grace note starts no bar")
        XCTAssertNil(model.noteOnset(measureIndex: 1, offset: 1, length: 4, pitch: 64), "no note of that pitch")
        XCTAssertEqual(model.noteOnset(measureIndex: 1, offset: 1.125, length: 4, pitch: 60)?.seconds, 3.6)
        // Code review 1, finding 6: a tap without a pitch is no longer taken as any pitch.
        XCTAssertNil(model.noteOnset(measureIndex: 1, offset: 1.125, length: 4, pitch: nil))
        // The tap says which of the two it was; a principal note is never the grace note.
        XCTAssertEqual(model.noteOnset(measureIndex: 1, offset: 3, length: 4, pitch: 67)?.seconds, 5.0)
        XCTAssertNil(model.noteOnset(measureIndex: 1, offset: 3, length: 4, pitch: 67, grace: true), "a tapped grace note starts no bar")
    }

    /// A tap on any note of a rolled chord finds it where the chord is drawn (on one onset), though
    /// the engine's notes have the later ones up to a dotted eighth after it; each keeps its played
    /// time, so it starts a bar only if played on the bar line.
    @MainActor
    func testTapOnARolledChordNoteFindsIt() async throws {
        func note(_ id: String, _ pitch: Int, _ sec: Double, _ quarter: Double) -> EngineScore.Note {
            SyntheticScore.note(id, pitch: pitch, sec: sec, quarter: quarter, measure: 2)
        }
        // Bar 2 starts at 3 s (quarter 4): C3 G3 C4 E4 rolled 30 ms apart, quantised a 32nd apart.
        let roll = [48, 55, 60, 64].enumerated().map { i, p in note("r\(i)", p, 3.0 + 0.03 * Double(i), 4 + 0.125 * Double(i)) }
        let score = SyntheticScore.standard(bars: 8, notes: roll + [note("top", 72, 3.0, 4)])
        let model = SheetMusicModel(stored: nil, options: .repeatsWrittenOut, score: { c, _ in try await SyntheticScore.sheet(score, c) }, save: { _ in })
        await model.load()
        for n in roll {
            XCTAssertEqual(model.noteOnset(measureIndex: 1, offset: 0, length: 4, pitch: n.pitch)?.seconds, n.onsetSec, n.noteId)
        }
        // "Already starts a bar" (within 80 ms of the bar line) holds for the first three notes of
        // the roll and not for the last, 90 ms late.
        XCTAssertEqual(roll.map { model.noteOnset(measureIndex: 1, offset: 0, length: 4, pitch: $0.pitch)?.startsBar },
                       [true, true, true, false])
        // Nothing for a tap without a pitch, off the measure, or in another measure.
        XCTAssertNil(model.noteOnset(measureIndex: 1, offset: 0, length: 4, pitch: nil))
        XCTAssertNil(model.noteOnset(measureIndex: 1, offset: 4.5, length: 4, pitch: 48))
        XCTAssertNil(model.noteOnset(measureIndex: 1, offset: -0.5, length: 4, pitch: 48))
        XCTAssertNil(model.noteOnset(measureIndex: 0, offset: 3.9, length: 4, pitch: 48), "the note is in measure 2")
    }

    /// Code review (final), finding 3: a rolled chord placed over half a quarter ([4, 4, 4.125,
    /// 4.5]) and drawn at 4, with another note of its top pitch at 4.25: a tap on the chord can't
    /// say which of the two it was, so nothing; a tap where the other is drawn finds it. And a
    /// roll that starts just before a bar line, which the engine draws in the bar: its early note
    /// (in measure 1 by its placement) is found from a tap in measure 2.
    @MainActor
    func testTapOnAWideRolledChordIsNeverTakenForAnotherNote() async throws {
        func note(_ id: String, _ pitch: Int, _ sec: Double, _ quarter: Double, _ measure: Int) -> EngineScore.Note {
            SyntheticScore.note(id, pitch: pitch, sec: sec, quarter: quarter, measure: measure)
        }
        let roll = [note("r0", 48, 3.0, 4, 2), note("r1", 55, 3.01, 4, 2), note("r2", 60, 3.06, 4.125, 2), note("r3", 72, 3.25, 4.5, 2)]
        let other = note("o", 72, 3.125, 4.25, 2)
        let early = [note("e0", 50, 6.96, 11.95, 3), note("e1", 57, 7.0, 12, 4)]
        let score = SyntheticScore.standard(bars: 8, notes: roll + [other] + early)
        let model = SheetMusicModel(stored: nil, options: .repeatsWrittenOut, score: { c, _ in try await SyntheticScore.sheet(score, c) }, save: { _ in })
        await model.load()
        XCTAssertNil(model.noteOnset(measureIndex: 1, offset: 0, length: 4, pitch: 72), "the roll's top note or the other")
        XCTAssertEqual(model.noteOnset(measureIndex: 1, offset: 0.25, length: 4, pitch: 72)?.seconds, 3.125)
        XCTAssertEqual(model.noteOnset(measureIndex: 1, offset: 0, length: 4, pitch: 60)?.seconds, 3.06)
        XCTAssertEqual(model.noteOnset(measureIndex: 3, offset: 0, length: 4, pitch: 50)?.seconds, 6.96, "drawn in the bar it anticipates")
        XCTAssertNil(model.noteOnset(measureIndex: 2, offset: 3.95, length: 4, pitch: 57), "never a note of the next bar")
    }

    /// Follow-up review: an ordinary note of the bar before (played well before its bar line) is
    /// never taken for a rolled note drawn on the bar line, nor hides it.
    @MainActor
    func testANoteOfTheBarBeforeDoesNotHideARolledNote() async throws {
        func note(_ id: String, _ pitch: Int, _ sec: Double, _ quarter: Double, _ measure: Int) -> EngineScore.Note {
            SyntheticScore.note(id, pitch: pitch, sec: sec, quarter: quarter, measure: measure)
        }
        // Bar 2 starts at 3 s (quarter 4); a C5 on the last half beat of bar 1, then a roll whose
        // C5 is placed at 4.125 (drawn at 4).
        let score = SyntheticScore.standard(bars: 8, notes: [note("before", 72, 2.75, 3.5, 1),
                                                             note("r0", 48, 3.0, 4, 2), note("r1", 72, 3.06, 4.125, 2)])
        let model = SheetMusicModel(stored: nil, options: .repeatsWrittenOut, score: { c, _ in try await SyntheticScore.sheet(score, c) }, save: { _ in })
        await model.load()
        XCTAssertEqual(model.noteOnset(measureIndex: 1, offset: 0, length: 4, pitch: 72)?.seconds, 3.06)
        XCTAssertEqual(model.noteOnset(measureIndex: 0, offset: 3.5, length: 4, pitch: 72)?.seconds, 2.75)
    }

    /// Two notes of the tapped pitch near the tap at different times: unless the tap is where one
    /// of them is drawn, which was tapped is uncertain, so nothing is found.
    @MainActor
    func testTapBetweenTwoNotesOfOnePitchFindsNothing() async throws {
        let score = SyntheticScore.standard(bars: 8, notes: [
            SyntheticScore.note("a", pitch: 60, sec: 3.0, quarter: 4, measure: 2),
            SyntheticScore.note("b", pitch: 60, sec: 3.125, quarter: 4.25, measure: 2),
            SyntheticScore.note("c", pitch: 64, sec: 3.0, quarter: 4, measure: 2),
        ])
        let model = SheetMusicModel(stored: nil, options: .repeatsWrittenOut, score: { c, _ in try await SyntheticScore.sheet(score, c) }, save: { _ in })
        await model.load()
        XCTAssertNil(model.noteOnset(measureIndex: 1, offset: 0.125, length: 4, pitch: 60), "half way between the two")
        XCTAssertNil(model.noteOnset(measureIndex: 1, offset: 0.05, length: 4, pitch: 60), "nearer one, but not clearly")
        XCTAssertEqual(model.noteOnset(measureIndex: 1, offset: 0, length: 4, pitch: 60)?.seconds, 3.0, "where one is drawn")
        XCTAssertEqual(model.noteOnset(measureIndex: 1, offset: 0.25, length: 4, pitch: 60)?.seconds, 3.125, "where the other is drawn")
        XCTAssertEqual(model.noteOnset(measureIndex: 1, offset: 0.125, length: 4, pitch: 64)?.seconds, 3.0)
    }

    /// Review 3, finding 7: splits and moves are offered only at printed bar lines: the engine's
    /// measures can go on after the last measure a document prints.
    @MainActor
    func testSplitsAreOfferedOnlyAtPrintedBars() async throws {
        let model = SheetMusicModel(stored: nil, options: .repeatsWrittenOut, score: { c, _ in
            try await SyntheticScore.sheet(SyntheticScore.standard(), c, printed: Array(1...8))
        }, save: { _ in })
        await model.load()
        let printed = 8
        XCTAssertEqual(model.documentMeasureCount, printed)
        let last = try XCTUnwrap(model.sections.last)
        XCTAssertEqual(last.endBar, printed, "the strip ends at the last printed measure")
        XCTAssertEqual(model.splitBarRange(of: last)?.upperBound, printed - 1, "measure \(printed) is the last")
        if let range = model.startBarRange(of: last) { XCTAssertLessThanOrEqual(range.upperBound, printed - 1) }
        XCTAssertNil(model.barLineSeconds(printed))
        XCTAssertNotNil(model.barLineSeconds(printed - 1))
        XCTAssertEqual(model.measureIndices(of: last).upperBound, printed - 1)
    }

    /// Finding 10: sharing waits for the change being scored, whether or not adjust mode is still
    /// open, and a failure after Done is still reported.
    @MainActor
    func testSharingWaitsForTheChangeBeingScored() async throws {
        let gate = AsyncGate()
        let model = SheetMusicModel(stored: nil, options: .repeatsWrittenOut, score: { c, _ in
            if !c.sections.isEmpty { await gate.wait() }
            if !c.downbeats.isEmpty { throw SheetMusicError.infeasibleCorrections }
            return try await SyntheticScore.sheet(SyntheticScore.standard(), c)
        }, save: { _ in })
        XCTAssertFalse(model.isUpToDate)
        await model.load()
        XCTAssertTrue(model.isUpToDate)
        model.isAdjusting = true
        model.updatePins(section: 0) { $0.timeSignature = "2/2" }
        model.isAdjusting = false   // Done
        XCTAssertFalse(model.isUpToDate, "the document on screen is from before the change")
        await gate.open()
        await model.waitForUpdate()
        XCTAssertTrue(model.isUpToDate)
        XCTAssertEqual(model.sheet?.corrections, model.corrections)

        model.isAdjusting = true
        model.barStarts(atSeconds: 4.2)
        model.isAdjusting = false
        XCTAssertFalse(model.isUpToDate)
        await model.waitForUpdate()
        XCTAssertTrue(model.isUpToDate)
        XCTAssertEqual(model.notice, SheetMusicModel.infeasibleMessage, "reported after Done too")
    }

    /// Finding 11: "Reset to auto" also removes the bar starts set in a section, after reopening
    /// (with no undo history) too, and the section shows that it has them.
    @MainActor
    func testResetRemovesBarStartsInTheSection() async throws {
        let score = SyntheticScore.standard()
        var c = ScoreCorrections()
        c.downbeats = [4.2, 10.2]   // bars 1-4 and bars 5-6 (bar lines at 9 and 13 s)
        let derived = derive(score, c)
        XCTAssertEqual(derived.map(\.barStarts), [1, 1, 0])
        XCTAssertEqual(derived.map(\.hasCorrections), [true, true, false])
        XCTAssertTrue(derived.allSatisfy { $0.pins.isEmpty })
        // A bar start just before a section's first bar line belongs to it, as its bar does.
        XCTAssertTrue(derived[1].covers(seconds: 8.9))
        XCTAssertFalse(derived[0].covers(seconds: 8.9))

        var saved: [ScoreCorrections] = []
        let model = SheetMusicModel(stored: try c.encoded(), options: .repeatsWrittenOut, score: { c, _ in try await SyntheticScore.sheet(score, c) },
                                    save: { saved.append($0) })
        await model.load()
        XCTAssertFalse(model.canUndo, "a reopened score has no undo history")
        model.reset(section: 1)
        await model.waitForUpdate()
        XCTAssertEqual(model.corrections.downbeats, [4.2], "only the bar start in that section goes")
        XCTAssertTrue(model.corrections.sections.isEmpty, "no pins are made up")
        XCTAssertEqual(saved.last?.downbeats, [4.2])
        XCTAssertEqual(model.sections.map(\.hasCorrections), [true, false, false])
    }

    /// Finding 12: splitting and moving a section start by bar number, without pointing at the score.
    @MainActor
    func testSplitAndMoveByBarNumber() async throws {
        let model = SheetMusicModel(stored: nil, options: .repeatsWrittenOut, score: { c, _ in try await SyntheticScore.sheet(SyntheticScore.standard(), c) },
                                    save: { _ in })
        await model.load()
        let sections = model.sections   // bars 1-4, 5-6, 7-10
        guard sections.count == 3 else { return XCTFail("expected three sections, got \(sections.count): \(String(describing: model.phase))") }
        XCTAssertNil(model.startBarRange(of: sections[0]), "the first section always starts the piece")
        XCTAssertEqual(model.startBarRange(of: sections[1]), 1...5)
        XCTAssertEqual(model.startBarRange(of: sections[2]), 5...9)
        XCTAssertEqual(model.splitBarRange(of: sections[0]), 1...3)
        XCTAssertEqual(model.splitBarRange(of: sections[2]), 7...9)

        model.split(atBar: 2)
        await model.waitForUpdate()
        XCTAssertEqual(model.sections.map(\.startBar), [0, 2, 4, 6])
        XCTAssertEqual(model.selectedSection, 1)
        model.moveStart(ofSection: 2, toBar: 5)
        await model.waitForUpdate()
        XCTAssertEqual(model.sections.map(\.startBar), [0, 2, 5, 6])
        XCTAssertNil(model.splitBarRange(of: model.sections[2]), "a one-bar section can't be split")
    }

    /// Finding 9: taps from the page are checked before any arithmetic: the measure must be in the
    /// document, the pitch a MIDI note, a note's position inside its measure, and only the
    /// bundled page counts.
    @MainActor
    func testMalformedTapsAreRejected() throws {
        func tap(_ body: [String: Any]) -> ScoreTap? { ScoreTap(message: body, measureCount: 10) }
        func note(_ extra: [String: Any]) -> ScoreTap? {
            tap(["kind": "note", "measureIndex": 1, "quarter": 4.5, "measureStart": 4, "measureLength": 4].merging(extra) { $1 })
        }
        XCTAssertEqual(tap(["kind": "barLine", "measureIndex": 3])?.kind, .barLine)
        // A note: its offset into its measure (the page's absolute quarter less the measure's start).
        XCTAssertEqual(tap(["kind": "note", "measureIndex": 9, "quarter": 12.5, "measureStart": 12, "measureLength": 3, "pitch": 60])?.kind,
                       .note(offset: 0.5, length: 3, pitch: 60))
        XCTAssertEqual(note(["pitch": NSNull()])?.kind, .note(offset: 0.5, length: 4, pitch: nil))
        XCTAssertEqual(note([:])?.kind, .note(offset: 0.5, length: 4, pitch: nil))
        XCTAssertEqual(note(["pitch": 60, "grace": true])?.kind, .note(offset: 0.5, length: 4, pitch: 60, grace: true))
        XCTAssertEqual(note(["pitch": 60, "grace": false])?.kind, .note(offset: 0.5, length: 4, pitch: 60))
        XCTAssertEqual(note(["quarter": 4])?.kind, .note(offset: 0, length: 4, pitch: nil), "on the measure's first beat")
        XCTAssertEqual(tap(["kind": "note", "measureIndex": 0, "quarter": 0, "measureStart": 0, "measureLength": 1.5])?.kind,
                       .note(offset: 0, length: 1.5, pitch: nil), "a pickup's notes, in its length on the page")
        XCTAssertNil(note(["grace": "yes"]))
        XCTAssertEqual(tap(["kind": "measure", "measureIndex": 0])?.kind, .measure)
        XCTAssertEqual(tap(["kind": "barLine", "measureIndex": 3, "revision": 12])?.revision, 12)
        XCTAssertNil(tap(["kind": "barLine", "measureIndex": 3])?.revision, "a tap without a drawing revision is never taken")
        XCTAssertNil(tap(["kind": "barLine", "measureIndex": 3, "revision": 1.5]))
        XCTAssertNil(tap(["kind": "barLine", "measureIndex": 3, "revision": 1e300]))

        XCTAssertNil(tap(["kind": "barLine", "measureIndex": 10]), "past the last measure")
        XCTAssertNil(tap(["kind": "barLine", "measureIndex": -1]))
        XCTAssertNil(tap(["kind": "barLine", "measureIndex": 1e300]))
        XCTAssertNil(tap(["kind": "barLine", "measureIndex": Int.max]))
        XCTAssertNil(tap(["kind": "barLine", "measureIndex": 2.5]))
        XCTAssertNil(tap(["kind": "barLine", "measureIndex": "3"]))
        XCTAssertNil(note(["pitch": 128]))
        XCTAssertNil(note(["pitch": -1]))
        XCTAssertNil(note(["pitch": Int.max]))
        XCTAssertNil(note(["pitch": 1e30]))
        XCTAssertNil(note(["pitch": "C4"]))
        XCTAssertNil(note(["quarter": Double.nan]))
        XCTAssertNil(note(["quarter": -1]))
        XCTAssertNil(note(["quarter": 1e300]))
        // Where the note's measure is: required, finite, and the note inside it.
        XCTAssertNil(tap(["kind": "note", "measureIndex": 1, "quarter": 4.5, "measureLength": 4]), "no measure start")
        XCTAssertNil(tap(["kind": "note", "measureIndex": 1, "quarter": 4.5, "measureStart": 4]), "no measure length")
        XCTAssertNil(tap(["kind": "note", "measureIndex": 1, "quarter": 4.5]), "a page that sends only the quarter")
        XCTAssertNil(note(["measureStart": NSNull()]), "a note the page found no measure for")
        XCTAssertNil(note(["measureStart": Double.nan]))
        XCTAssertNil(note(["measureStart": -4]))
        XCTAssertNil(note(["measureStart": "4"]))
        XCTAssertNil(note(["measureStart": 5]), "a note before its measure's start")
        XCTAssertNil(note(["measureLength": 0]))
        XCTAssertNil(note(["measureLength": -4]))
        XCTAssertNil(note(["measureLength": Double.infinity]))
        XCTAssertNil(note(["measureLength": 1e300]))
        XCTAssertNil(tap(["kind": "chord", "measureIndex": 1]))
        XCTAssertNil(ScoreTap(message: ["kind": "barLine", "measureIndex": 0], measureCount: 0), "no document, no taps")
        XCTAssertNil(ScoreTap(message: "barLine", measureCount: 10))

        let page = try XCTUnwrap(ScoreWebView.pageURL)
        XCTAssertTrue(ScoreWebView.isBundledPage(page))
        XCTAssertFalse(ScoreWebView.isBundledPage(page.deletingLastPathComponent().appending(path: "other.html")))
        XCTAssertFalse(ScoreWebView.isBundledPage(URL(string: "https://example.com/score.html")))
        XCTAssertFalse(ScoreWebView.isBundledPage(URL(string: "about:blank")))
        XCTAssertFalse(ScoreWebView.isBundledPage(nil))
    }

    /// Bar starts closer together than any beat (upstream refuses them as infeasible locks) are
    /// corrections that don't fit, not an engine failure.
    @MainActor
    func testContradictoryLocksAreInfeasible() async throws {
        let reference = try EngineReference.load("fixture")
        var corrections = ScoreCorrections()
        corrections.downbeats = [2.0, 2.1]
        do {
            _ = try await ScoreEngineTests.score(reference, corrections: corrections)
            XCTFail("scored contradictory bar starts")
        } catch let error as SheetMusicError {
            XCTAssertEqual(error, .infeasibleCorrections)
        }
        // A bar start at 19.5 s with the beats halved from there, which v0.5.0 rejected in its
        // check of the grid it settles on, fits.
        var halved = ScoreCorrections()
        halved.sections = [.init(start: 0), .init(start: 19.5, pins: .init(beatScale: 0.5))]
        halved.downbeats = [19.5]
        #if !targetEnvironment(simulator)
        let sheet = try await networkEngine().sheet(for: reference.transcription, noteOffsets: reference.noteOffsets,
                                                    title: "Fixture", corrections: halved)
        XCTAssertEqual(sheet.unappliedCorrections, 0)
        XCTAssertTrue(sheet.gridDownbeats.contains { abs($0 - 19.5) < 0.05 }, "\(sheet.gridDownbeats)")
        #endif
        for message in ["Infeasible user override locks: no valid beat path satisfies all locks.",
                        "No feasible downbeat/metre path satisfies user locks in refine_grid_with_beat_metre.",
                        "Refined BeatMetre grid failed user lock verification.", "Inferred beatgrid failed user lock verification.",
                        "Model 2 effective beatgrid failed user lock verification.", "Restored beatgrid failed user lock verification."] {
            XCTAssertTrue(SheetMusicEngine.isLockRejection(message), message)
        }
        XCTAssertFalse(SheetMusicEngine.isLockRejection("batch_size exceeds u32"))
        XCTAssertEqual(SheetMusicModel.infeasibleMessage, "That doesn't fit the beats here.")
        XCTAssertEqual(SheetMusicError.infeasibleCorrections.localizedDescription, "These corrections don't fit the beats.")
        XCTAssertFalse(SheetMusicError.infeasibleCorrections.isModelFailure)
    }

    /// "Bar starts here" from a tap, end to end on Core ML (the Swift port's test on its lead-shifted
    /// fixture): a note inside measure 4 (not on its first beat), tapped where the sheet draws it,
    /// gets a bar line drawn at it.
    @MainActor
    func testBarStartsHereFromATapPutsABarLineAtTheNote() async throws {
        let model = try engineModel(leadInTranscription(), title: "Lead-in")
        await model.load()
        let auto = try XCTUnwrap(model.sheet)
        let notes = try XCTUnwrap(auto.score.score?.notes)
        let target = try XCTUnwrap(notes.first { n in
            n.measure == 4 && !n.isGrace && !auto.barLines.contains { abs($0 - n.onsetSec) < 0.2 }
                && notes.filter { $0.pitch == n.pitch && abs($0.onsetQuarter - n.onsetQuarter) <= 0.5 }.count == 1
        })
        let entry = try XCTUnwrap(auto.measure(4))
        let index = try XCTUnwrap(auto.bars.bars.firstIndex { $0.number == 4 })
        let onset = try XCTUnwrap(model.noteOnset(measureIndex: index, offset: target.onsetQuarter - entry.startQuarter,
                                                  length: entry.endQuarter - entry.startQuarter, pitch: target.pitch))
        XCTAssertEqual(onset.seconds, target.onsetSec)
        XCTAssertFalse(onset.startsBar)
        model.barStarts(atSeconds: onset.seconds)
        await model.waitForUpdate()
        XCTAssertNil(model.notice)
        let marked = try XCTUnwrap(model.sheet)
        XCTAssertTrue(marked.gridDownbeats.contains { abs($0 - target.onsetSec) < 0.03 }, "bar lines \(marked.gridDownbeats), note at \(target.onsetSec)")
        XCTAssertEqual(marked.unappliedCorrections, 0)
    }

    // MARK: - The engine on a reference case

    /// "Bar starts here" on a reference case (scored with the networks replayed): a known note
    /// tapped where its measure has it maps to its onset; the same place with another pitch, or as
    /// a grace note, gives nothing.
    @MainActor
    func testNoteOnsetFindsAReferenceNote() async throws {
        let reference = try EngineReference.load("fixture")
        let (sheet, _) = try await ScoreEngineTests.score(reference)
        let model = SheetMusicModel(stored: nil, options: .repeatsWrittenOut, score: { _, _ in sheet }, save: { _ in })
        await model.load()
        let notes = try XCTUnwrap(sheet.score.score?.notes)
        let map = sheet.score.metadata.measureMap
        // A note in the middle of the piece, alone at its pitch and onset.
        let note = try XCTUnwrap(notes.first { n in
            n.measure == 5 && !n.isGrace && !sheet.barLines.contains { abs($0 - n.onsetSec) < 0.2 }
                && notes.filter { $0.pitch == n.pitch && abs($0.onsetQuarter - n.onsetQuarter) < 0.5 }.count == 1
        })
        let entry = try XCTUnwrap(map.first { $0.measure == note.measure })
        let index = try XCTUnwrap(sheet.bars.bars.firstIndex { $0.number == note.measure })
        let length = entry.endQuarter - entry.startQuarter
        let offset = note.onsetQuarter - entry.startQuarter
        let found = try XCTUnwrap(model.noteOnset(measureIndex: index, offset: offset, length: length, pitch: note.pitch))
        XCTAssertEqual(found.seconds, note.onsetSec)
        XCTAssertFalse(found.startsBar)
        XCTAssertNil(model.noteOnset(measureIndex: index, offset: offset, length: length, pitch: note.pitch, grace: true))
        let absent = try XCTUnwrap((21...108).first { p in !notes.contains { $0.pitch == p && abs($0.onsetQuarter - note.onsetQuarter) < 0.3 } })
        XCTAssertNil(model.noteOnset(measureIndex: index, offset: offset, length: length, pitch: absent), "another pitch")
        // A note on a bar line already starts its bar.
        let onLine = try XCTUnwrap(notes.first { n in !n.isGrace && n.measure > 1 && sheet.barLines.contains { abs($0 - n.onsetSec) < 0.02 } })
        let lineEntry = try XCTUnwrap(map.first { $0.measure == onLine.measure })
        let lineIndex = try XCTUnwrap(sheet.bars.bars.firstIndex { $0.number == onLine.measure })
        XCTAssertEqual(model.noteOnset(measureIndex: lineIndex, offset: onLine.onsetQuarter - lineEntry.startQuarter,
                                       length: lineEntry.endQuarter - lineEntry.startQuarter, pitch: onLine.pitch)?.startsBar, true)
    }

    /// A pickup is printed as measure 0. It belongs to bar 0 and the first section (tinted with it),
    /// has no bar line of its own to split at, and its notes can start a bar. Every printed measure
    /// m from 1 is grid bar m - 1, so bar-line taps give the grid's bar lines.
    /// Scored with the bundled networks, as the parent's test did.
    @MainActor
    func testAPickupIsMeasureZeroOfTheFirstSection() async throws {
        var closingBarLineCovered = false
        // Two quarters before the first bar line, in 4/4.
        for (name, transcription, pickup, quarters) in [("pickup", try EngineReference.load("pickup").transcription, 2, 2.0)] {
            let model = try engineModel(transcription, title: name)
            await model.load()
            let sheet = try XCTUnwrap(model.sheet, name)
            let downbeats = sheet.gridDownbeats
            let grid = try XCTUnwrap(sheet.score.score?.beatGrid, name)
            let lastMeasure = try XCTUnwrap(MusicXMLMeasures.numbers(in: sheet.document).max(), name)
            let pickupRow = try XCTUnwrap(sheet.measure(0), "\(name): measure 0")
            XCTAssertEqual(grid.downbeatIndices.first, pickup, "\(name): the case this covers (pickup beats)")
            XCTAssertEqual(sheet.measure(1)?.startQuarter, quarters, "\(name): pickup quarters")
            XCTAssertTrue(pickupRow.isPickup, name)
            XCTAssertTrue(sheet.document.contains("<measure number=\"0\" implicit=\"yes\">"), name)
            XCTAssertEqual(model.firstMeasureNumber, 0, "\(name): measure 0 is the pickup")
            XCTAssertEqual(model.documentMeasureCount, lastMeasure + 1, name)

            // The pickup is bar 0 of the first section; the section starts at the piece's start.
            let first = try XCTUnwrap(model.sections.first)
            XCTAssertEqual(first.startBar, 0, name)
            XCTAssertEqual(model.sectionIndex(containingBar: 0), 0, name)
            XCTAssertEqual(model.measureIndices(of: first).lowerBound, 0, "\(name): the pickup is tinted with the first section")
            XCTAssertEqual(model.measureIndices(of: model.sections.last!).upperBound, lastMeasure, "\(name): up to the last measure")
            // The strip ends at the last printed measure, not at the grid's closing bar line (when it has one).
            if downbeats.count == lastMeasure + 1 { closingBarLineCovered = true }
            XCTAssertEqual(model.sections.last?.lastMeasure, lastMeasure, name)
            XCTAssertEqual(model.sections.last?.endBar, lastMeasure, name)
            let notes = try XCTUnwrap(sheet.score.score?.notes, name)
            let pickupNotes = notes.filter { $0.measure == 0 }
            XCTAssertFalse(pickupNotes.isEmpty, name)
            XCTAssertTrue(pickupNotes.allSatisfy { $0.onsetSec < downbeats[0] + SheetMusicModel.sameOnsetSeconds }, name)
            XCTAssertTrue(pickupNotes.allSatisfy { first.covers(seconds: $0.onsetSec) }, name)

            // No split before measure 1; the bar line before measure m (m >= 2) is grid bar line m - 1,
            // and measure m starts there.
            XCTAssertNil(model.barLineSeconds(0), "\(name): the pickup has no bar line to split at")
            XCTAssertEqual(model.splitBarRange(of: first)?.lowerBound, 1, name)
            for bar in 1..<min(downbeats.count, lastMeasure) {
                XCTAssertEqual(model.barLineSeconds(bar), downbeats[bar], "\(name): bar line before measure \(bar + 1)")
                XCTAssertEqual(try XCTUnwrap(sheet.measure(bar + 1), name).startSec, downbeats[bar], accuracy: 1e-9, name)
            }

            // A pickup note's onset can be marked as a bar start (the tap names it a note in the pickup).
            // The page reports where the note is drawn: the document starts at the (trimmed) pickup.
            let note = try XCTUnwrap(pickupNotes.first { !$0.isGrace })
            let drawn = note.onsetQuarter - pickupRow.startQuarter
            XCTAssertEqual(drawn, 0, "the pickup is trimmed to its first note, drawn first")
            let onset = try XCTUnwrap(model.noteOnset(measureIndex: 0, offset: drawn, length: pickupRow.endQuarter - pickupRow.startQuarter,
                                                      pitch: note.pitch), name)
            XCTAssertEqual(onset.seconds, note.onsetSec)
            XCTAssertFalse(onset.startsBar, name)
        }
        // The pickup case's grid has no closing bar line after its last printed measure (in
        // upstream's JAX pipeline too): the strip's rule for one is checked on a case that has it.
        if !closingBarLineCovered {
            let reference = try EngineReference.load("fixture_kr")
            let (sheet, _) = try await ScoreEngineTests.score(reference)
            let model = SheetMusicModel(stored: nil, options: .repeatsWrittenOut, score: { _, _ in sheet }, save: { _ in })
            await model.load()
            let lastMeasure = try XCTUnwrap(MusicXMLMeasures.numbers(in: sheet.document).max())
            XCTAssertEqual(sheet.gridDownbeats.count, lastMeasure + 1, "fixture_kr: the case this covers (a closing bar line)")
            XCTAssertEqual(model.sections.last?.lastMeasure, lastMeasure)
            XCTAssertEqual(model.sections.last?.endBar, lastMeasure)
            XCTAssertEqual(model.measureIndices(of: model.sections.last!).upperBound, model.documentMeasureCount - 1)
            XCTAssertNil(model.barLineSeconds(lastMeasure), "no split at the closing bar line")
        }
    }

    // MARK: - Pinned metres as the engine prints them (Core ML)

    /// A model scoring `transcription` with the bundled networks, as the sheet music screen does.
    @MainActor
    private func engineModel(_ transcription: Transcription, title: String, stored: Data? = nil) throws -> SheetMusicModel {
        let engine = try networkEngine()
        let offsets = SheetMusicPipeline.noteOffsets(for: transcription.noteEnd)
        return SheetMusicModel(stored: stored, options: .repeatsWrittenOut, score: { c, progress in
            try await engine.sheet(for: transcription, noteOffsets: offsets, title: title, corrections: c, progress: progress)
        }, save: { _ in })
    }

    /// The printed score keeps to the sections shown: section `i` starts on a bar line at its stored
    /// time (when it or the one before pins a time signature), every bar it shows is the printed
    /// measure of that number, and every one is in `expected[i]` (the nominal time signature, and
    /// the printed one too, except for at most one bar the beats leave short or long, which is
    /// printed with the time signature of its own length).
    @MainActor
    private func assertSectionsPrint(_ expected: [String], _ model: SheetMusicModel, _ name: String,
                                     file: StaticString = #filePath, line: UInt = #line) throws {
        XCTAssertNil(model.notice, name, file: file, line: line)
        let sheet = try XCTUnwrap(model.sheet, file: file, line: line)
        XCTAssertEqual(sheet.unappliedCorrections, 0, "\(name): every lock applied", file: file, line: line)
        let full = sheet.bars.bars.filter { !$0.isPickup }
        let map = sheet.score.metadata.measureMap
        let sections = model.sections
        XCTAssertEqual(sections.map(\.timeSignature), expected, "\(name): the strip", file: file, line: line)
        guard sections.count == expected.count else { return }
        for (i, section) in sections.enumerated() {
            let what = "\(name): section \(i) (bars \(section.startBar)..<\(section.endBar))"
            guard section.startBar < full.count else {
                XCTFail("\(what) has no bar line", file: file, line: line)
                continue
            }
            if i > 0, section.pins.timeSignature != nil || sections[i - 1].pins.timeSignature != nil {
                XCTAssertEqual(full[section.startBar].start, section.startSec, accuracy: 0.03,
                               "\(what) starts on its own bar line", file: file, line: line)
            }
            var irregular: [Int] = []
            for bar in section.startBar..<min(section.endBar, full.count) {
                XCTAssertEqual(full[bar].number, bar + 1, "\(what): bar \(bar) is printed measure \(bar + 1)", file: file, line: line)
                let row = try XCTUnwrap(map.first { $0.measure == full[bar].number }, file: file, line: line)
                XCTAssertEqual(full[bar].start, row.startSec, "\(what): bar \(bar) starts its measure", file: file, line: line)
                XCTAssertEqual(row.nominalTimeSignature, expected[i], "\(what): bar \(bar)", file: file, line: line)
                let shown = row.displayTimeSignature
                XCTAssertEqual(full[bar].timeSignatureLabel, shown, "\(what): bar \(bar)", file: file, line: line)
                if shown != row.nominalTimeSignature {
                    irregular.append(bar)
                    let length = row.endQuarter - row.startQuarter
                    XCTAssertNotEqual(length, quartersPerBar(row.nominalTimeSignature), "\(what): bar \(bar)", file: file, line: line)
                    XCTAssertEqual(shown, syncTimeSignature(quarters: length, nominal: row.nominalTimeSignature),
                                   "\(what): bar \(bar) is labelled with its length", file: file, line: line)
                }
            }
            XCTAssertLessThanOrEqual(irregular.count, 1, "\(what): irregular bars \(irregular)", file: file, line: line)
        }
    }

    /// The owner's report on Rush E (a two-four piece): a stretch of an odd number of 2/4 bars
    /// pinned to 4/4 printed the next section's first bar inside the last 4/4 bar. Here a
    /// generated piece pinned to 2/4, then 11 of its bars (an odd number) pinned to 4/4: the 4/4
    /// starts and ends on the section's bar lines, and the half bar left over is printed as such.
    @MainActor
    func testFourFourOverAnOddNumberOfTwoFourBarsKeepsToItsSection() async throws {
        let model = try engineModel(generatedPiece(beats: 96), title: "Two-four")
        await model.load()
        model.updatePins(section: 0) { $0.timeSignature = "2/4" }
        await model.waitForUpdate()
        try assertSectionsPrint(["2/4"], model, "all 2/4")
        model.split(atBar: 5)
        await model.waitForUpdate()
        model.split(atBar: 16)
        await model.waitForUpdate()
        XCTAssertEqual(model.sections.map(\.startBar), [0, 5, 16])
        model.updatePins(section: 1) { $0.timeSignature = "4/4" }
        await model.waitForUpdate()
        try assertSectionsPrint(["2/4", "4/4", "2/4"], model, "11 bars of 2/4 as 4/4")
        XCTAssertEqual(model.sections[1].endBar - model.sections[1].startBar, 6, "five 4/4 bars and the half bar left over")
        XCTAssertEqual((6...11).map { model.sheet?.measure($0)?.displayTimeSignature }, Array(repeating: "4/4", count: 5) + ["2/4"])
    }

    /// A pinned time signature stays in its section; the automatic sections beside it keep theirs,
    /// from their first bar to their last: a section in the middle (11 bars of 4/4 as 3/4, so beats
    /// are left over), at the start and at the end.
    @MainActor
    func testPinnedTimeSignatureDoesNotSpreadIntoAutomaticSections() async throws {
        let piece = generatedPiece(beats: 96)
        for (splits, pinned, label, expected) in [([10, 21], 1, "3/4", ["2/4", "3/4", "2/4"]),
                                                  ([10], 0, "3/4", ["3/4", "2/4"]),
                                                  ([14], 1, "4/4", ["2/4", "4/4"])] {
            let model = try engineModel(piece, title: "Generated")
            await model.load()
            try assertSectionsPrint(["2/4"], model, "automatic")
            for bar in splits {
                model.split(atBar: bar)
                await model.waitForUpdate()
            }
            model.updatePins(section: pinned) { $0.timeSignature = label }
            await model.waitForUpdate()
            try assertSectionsPrint(expected, model, "\(label) at section \(pinned) after splits at \(splits)")
        }
    }

    /// The same after a pickup (measure 0): a section pinned to 3/4 from printed measure 4 of
    /// `pickup` up to measure 6 (three bars of 4/4 as four of 3/4).
    /// With two bars, which 3/4 does not divide, midi-to-score v2.0.0 reads the automatic bars before
    /// the section as 2/4, without a pickup.
    @MainActor
    func testPinnedTimeSignatureAfterAPickupKeepsToItsSection() async throws {
        let model = try engineModel(EngineReference.load("pickup").transcription, title: "Pickup")
        await model.load()
        XCTAssertEqual(model.firstMeasureNumber, 0, "the case this covers")
        model.split(atBar: 3)
        await model.waitForUpdate()
        model.split(atBar: 6)
        await model.waitForUpdate()
        model.updatePins(section: 1) { $0.timeSignature = "3/4" }
        await model.waitForUpdate()
        try assertSectionsPrint(["4/4", "3/4", "4/4"], model, "pickup")
        XCTAssertEqual(model.firstMeasureNumber + model.measureIndices(of: model.sections[1]).lowerBound, 4)
    }

    /// Finding 4: splitting at a printed bar line puts the change at that printed measure, also
    /// after an irregular first bar (the fixture with a bar start on its fourth beat, which makes
    /// the beats before it a 3/4 measure).
    @MainActor
    func testSplitAtAPrintedBarLineChangesThatMeasure() async throws {
        var stored = ScoreCorrections()
        stored.downbeats = [1.5003911926224829]
        let model = try engineModel(EngineReference.load("fixture").transcription, title: "Fixture", stored: try stored.encoded())
        await model.load()
        let before = try XCTUnwrap(model.sheet)
        XCTAssertEqual(Array(try XCTUnwrap(before.score.score?.beatGrid.downbeatIndices).prefix(2)), [0, 3], "a three-beat first bar")
        XCTAssertEqual(before.measure(1)?.displayTimeSignature, "3/4")
        XCTAssertEqual(before.measure(2)?.displayTimeSignature, "4/4")
        XCTAssertEqual(model.firstMeasureNumber, 1, "no pickup")

        // The bar line before printed measure 3.
        let split = try XCTUnwrap(before.measure(3)).startSec
        XCTAssertEqual(model.barLineSeconds(2), split)
        model.split(atBar: 2)
        await model.waitForUpdate()
        model.updatePins(section: 1) { $0.timeSignature = "3/4" }
        await model.waitForUpdate()
        XCTAssertNil(model.notice)
        let after = try XCTUnwrap(model.sheet)
        XCTAssertEqual(after.unappliedCorrections, 0)
        let row = try XCTUnwrap(after.score.metadata.measureMap.first { abs($0.startSec - split) < 1e-6 }, "a measure starts at the split")
        XCTAssertEqual(row.displayTimeSignature, "3/4", "the change starts at the tapped measure")
        let previous = try XCTUnwrap(after.measure(row.measure - 1))
        XCTAssertEqual(previous.nominalTimeSignature, "4/4", "and not before it")
        for measure in 1...2 {
            XCTAssertEqual(try XCTUnwrap(after.measure(measure)).startSec, try XCTUnwrap(before.measure(measure)).startSec, accuracy: 0.005)
        }
        XCTAssertEqual(model.sections.map(\.timeSignature), ["4/4", "3/4"])
        // The engine tracks the beats again with the pin and here finds one more before the split (a
        // 1/4 measure of its own), so the measure's number is the engine's to say.
        XCTAssertEqual(model.sections.map(\.startBar), [0, row.measure - 1])
        XCTAssertEqual(model.firstMeasureNumber + model.measureIndices(of: model.sections[1]).lowerBound, row.measure,
                       "the tint starts at the section's bar line")
    }

    /// Finding 5: a pinned time signature governs every bar its section shows, from the first: on
    /// the fixture a section stored at 10.018 s (a little after a bar line) shows and gets 3/4 from
    /// the same bar.
    @MainActor
    func testPinnedTimeSignatureCoversTheWholeSectionShown() async throws {
        let reference = try EngineReference.load("fixture")
        var stored = ScoreCorrections()
        stored.sections = [.init(start: 0), .init(start: 10.017549932152033, pins: .init(timeSignature: "3/4"))]
        let model = try engineModel(reference.transcription, title: "Fixture", stored: try stored.encoded())
        await model.load()
        let sheet = try XCTUnwrap(model.sheet)
        XCTAssertEqual(model.sections.count, 2)
        let pinned = try XCTUnwrap(model.sections.last)
        XCTAssertEqual(pinned.timeSignature, "3/4")
        let full = sheet.bars.bars.filter { !$0.isPickup }
        for bar in pinned.startBar..<pinned.endBar {
            let row = try XCTUnwrap(sheet.score.metadata.measureMap.first { $0.measure == full[bar].number })
            XCTAssertEqual(row.nominalTimeSignature, "3/4", "bar \(bar)")
        }
        XCTAssertNotEqual(model.sections[0].timeSignature, "3/4")
        XCTAssertEqual(full[pinned.startBar].timeSignatureLabel, "3/4", "the section's first printed measure")
        XCTAssertNotEqual(full[pinned.startBar - 1].timeSignatureLabel, "3/4")
    }

    /// Review 2, finding 1: a pinned written metre stays inside its section. Adjacent 2/4 and 2/2
    /// sections: every bar shows its own section's pin, including the bar just before the boundary
    /// that the 2/2 lock (starting 0.15 s before it) overlaps.
    @MainActor
    func testWrittenMetrePinStaysInsideItsSection() async throws {
        let reference = try EngineReference.load("fixture")
        let (plain, _) = try await ScoreEngineTests.score(reference)
        var stored = ScoreCorrections()
        stored.sections = [.init(start: 0, pins: .init(timeSignature: "2/4")), .init(start: plain.barLines[2], pins: .init(timeSignature: "2/2"))]
        let model = try engineModel(reference.transcription, title: "Fixture", stored: try stored.encoded())
        await model.load()
        let sheet = try XCTUnwrap(model.sheet)
        let full = sheet.bars.bars.filter { !$0.isPickup }
        XCTAssertEqual(model.sections.count, 2)
        for section in model.sections {
            for bar in section.startBar..<min(section.endBar, full.count) {
                let row = try XCTUnwrap(sheet.score.metadata.measureMap.first { $0.measure == full[bar].number })
                XCTAssertEqual(row.nominalTimeSignature, section.pins.timeSignature, "bar \(bar) of the section from bar \(section.startBar)")
            }
        }
    }

    /// Corrections reach the engine (a pinned time signature, a bar start) and are applied; undoing every change gives the uncorrected
    /// document again, byte for byte.
    func testCorrectionsReachTheEngineAndUndoingThemGivesTheUncorrectedScore() async throws {
        let reference = try EngineReference.load("modulation_kr")
        let engine = try networkEngine()
        let transcription = reference.transcription
        let plain = try await engine.sheet(for: transcription, noteOffsets: reference.noteOffsets, title: "Modulation")
        XCTAssertEqual(plain.unappliedCorrections, 0)

        var c = ScoreCorrections()
        c.sections = [.init(start: 0, pins: .init(timeSignature: "2/2"))]
        let between = (plain.barLines[2] + plain.barLines[3]) / 2
        c.downbeats = [try XCTUnwrap(transcription.notes.map(\.onset).min { abs($0 - between) < abs($1 - between) })]
        let corrected = try await engine.sheet(for: transcription, noteOffsets: reference.noteOffsets, title: "Modulation", corrections: c)
        XCTAssertEqual(corrected.unappliedCorrections, 0)
        XCTAssertEqual(corrected.score.score?.beatGrid.locks?.count, c.engineLocks().count, "every lock in the engine's grid")
        XCTAssertTrue(corrected.document.contains("<beat-type>2</beat-type>"))
        XCTAssertTrue(corrected.barLines.contains { abs($0 - c.downbeats[0]) < 0.03 }, "a bar line at the note")
        XCTAssertEqual(corrected.sections.count, 1)
        XCTAssertEqual(corrected.sections[0].pins, c.sections[0].pins)
        XCTAssertEqual(corrected.sections[0].timeSignature, corrected.bars.bars.first { !$0.isPickup }?.timeSignatureLabel)

        let again = try await engine.sheet(for: transcription, noteOffsets: reference.noteOffsets, title: "Modulation")
        XCTAssertEqual(again.document, plain.document)
    }

    // MARK: - Reset all

    /// "Reset all to auto" removes every kind of correction in one change: the score is then
    /// byte for byte the uncorrected one, that is what is saved, and one undo brings every
    /// correction back.
    @MainActor
    func testResetAllGivesTheUncorrectedScoreAndOneUndoBringsEverythingBack() async throws {
        let transcription = generatedPiece(beats: 96)
        let engine = try networkEngine()
        let reference = try await engine.sheet(for: transcription, noteOffsets: .keyRelease, title: "Reset").document
        var saved: [ScoreCorrections] = []
        let model = SheetMusicModel(stored: nil, options: .repeatsWrittenOut, score: { c, progress in
            try await engine.sheet(for: transcription, noteOffsets: .keyRelease, title: "Reset", corrections: c, progress: progress)
        }, save: { saved.append($0) })
        await model.load()
        XCTAssertEqual(model.document, reference)
        XCTAssertFalse(model.hasCorrections)
        model.resetAll()
        XCTAssertFalse(model.canUndo, "nothing to reset: no change, no undo step")

        // A split, a pinned time signature and beat, and a bar start.
        model.split(atBar: 6)
        await model.waitForUpdate()
        model.updatePins(section: 1) { $0.timeSignature = "3/4" }
        await model.waitForUpdate()
        model.updatePins(section: 0) { $0.beatScale = 2 }
        await model.waitForUpdate()
        model.barStarts(atSeconds: 2.0)
        await model.waitForUpdate()
        XCTAssertNil(model.notice)
        let corrected = model.corrections
        XCTAssertEqual(corrected.sections.count, 2)
        XCTAssertEqual(corrected.downbeats.count, 1)
        XCTAssertNotNil(corrected.sections[0].pins.beatScale)
        XCTAssertTrue(model.hasCorrections)
        let correctedDocument = try XCTUnwrap(model.document)
        XCTAssertNotEqual(correctedDocument, reference)
        let steps = model.undoStack.count
        model.selectedSection = 1

        model.resetAll()
        await model.waitForUpdate()
        XCTAssertNil(model.notice)
        XCTAssertEqual(model.corrections, ScoreCorrections())
        XCTAssertFalse(model.hasCorrections)
        XCTAssertEqual(model.document, reference, "the uncorrected score, byte for byte")
        XCTAssertEqual(saved.last, ScoreCorrections(), "saved like any change (the library stores none)")
        XCTAssertEqual(model.undoStack.count, steps + 1, "one change")
        XCTAssertEqual(model.selectedSection, 0)

        model.undo()
        await model.waitForUpdate()
        XCTAssertEqual(model.corrections, corrected)
        XCTAssertEqual(model.document, correctedDocument)
        XCTAssertEqual(saved.last, corrected)
    }

    /// Leaving the screen stops the scoring a button on the failure screen started; a removal that
    /// can't be saved says so there and leaves the corrections.
    @MainActor
    func testRecoveringFromAFailedScoringIsCancelledAndReported() async throws {
        struct StorageFull: Error {}
        @MainActor final class Seen { var cancelled = false; var started = false }
        let seen = Seen()
        var stored = ScoreCorrections()
        stored.sections = [.init(start: 0, pins: .init(beatScale: 2))]
        let model = SheetMusicModel(stored: try stored.encoded(), options: .repeatsWrittenOut, score: { c, _ in
            guard c == ScoreCorrections() else { throw SheetMusicError.infeasibleCorrections }
            await MainActor.run { seen.started = true }
            do {
                try await Task.sleep(for: .seconds(30))
            } catch {
                await MainActor.run { seen.cancelled = true }
                throw error
            }
            return try await SyntheticScore.sheet(SyntheticScore.standard(), c)
        }, save: { _ in throw StorageFull() })
        await model.load()
        guard case .failed = model.phase else { return XCTFail("\(model.phase)") }

        model.recover { await $0.discardCorrections() }
        await model.recoveryTask?.value
        guard case .failed = model.phase else { return XCTFail("\(model.phase)") }
        XCTAssertEqual(model.notice, SheetMusicModel.unsavedMessage)
        XCTAssertEqual(model.corrections, stored)
        XCTAssertFalse(seen.started)

        model.recover { await $0.showWithoutCorrections() }
        let deadline = ContinuousClock.now + .seconds(10)
        while !seen.started, ContinuousClock.now < deadline { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertTrue(seen.started)
        XCTAssertNil(model.notice)
        model.cancel()
        await model.recoveryTask?.value
        XCTAssertTrue(seen.cancelled)
        XCTAssertNil(model.sheet)

        // Cancelled before it began, it does nothing.
        seen.started = false
        let phase = model.phase
        model.recover { await $0.showWithoutCorrections() }
        model.cancel()
        await model.recoveryTask?.value
        XCTAssertFalse(seen.started)
        XCTAssertEqual("\(model.phase)", "\(phase)")
    }

    /// A reset that can't be saved is undone like any other change.
    @MainActor
    func testResetAllThatCannotBeSavedIsUndone() async throws {
        struct StorageFull: Error {}
        let model = SheetMusicModel(stored: nil, options: .repeatsWrittenOut, score: { c, _ in try await SyntheticScore.sheet(SyntheticScore.standard(), c) },
                                    save: { c in
            if c == ScoreCorrections() { throw StorageFull() }
        })
        await model.load()
        model.updatePins(section: 0) { $0.beatScale = 2 }
        await model.waitForUpdate()
        let pinned = model.corrections
        model.resetAll()
        await model.waitForUpdate()
        XCTAssertEqual(model.notice, SheetMusicModel.unsavedMessage)
        XCTAssertEqual(model.corrections, pinned)
        XCTAssertEqual(model.sheet?.corrections, pinned)
        XCTAssertEqual(model.undoStack.count, 1, "no undo step for the reset")
        XCTAssertTrue(model.hasCorrections)
    }
}

/// Lets a test hold a scoring call until it opens.
private actor AsyncGate {
    private var isOpen = false
    private var waiters: [CheckedContinuation<Void, Never>] = []

    func wait() async {
        if isOpen { return }
        await withCheckedContinuation { waiters.append($0) }
    }

    func open() {
        isOpen = true
        waiters.forEach { $0.resume() }
        waiters = []
    }
}
