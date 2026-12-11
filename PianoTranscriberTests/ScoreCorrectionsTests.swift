//
//  ScoreCorrectionsTests.swift
//  PianoTranscriberTests
//
//  The sheet music correction model: corrections to reconciler locks and key overrides,
//  persistence, sections and their bar anchoring, edits, the key override in the scorer, the
//  re-scoring cache, and undoing a change that doesn't fit the beats.
//

import SwiftData
import XCTest
@testable import PianoTranscriber

/// A fixture's scorer input (`Fixtures/SheetMusic/<name>/input.json`), with the offsets it was scored with.
private func fixtureInput(_ name: String) throws -> ScorerInput {
    guard let url = Bundle(for: ScoreCorrectionsTests.self).url(forResource: "input", withExtension: "json",
                                                                 subdirectory: "Fixtures/SheetMusic/\(name)") else {
        throw XCTSkip("Fixtures/SheetMusic/\(name) is not in the test bundle")
    }
    struct Input: Decodable {
        struct Note: Decodable { var id: String; var onset: Double; var offset: Double; var pitch: Int; var velocity: Int }
        struct Pedal: Decodable { var onset: Double; var offset: Double; var value: Double }
        var notes: [Note]
        var pedals: [Pedal]
        var input_mode: String
    }
    let input = try JSONDecoder().decode(Input.self, from: Data(contentsOf: url))
    return ScorerInput(notes: input.notes.map { ScorerNote(id: $0.id, onset: $0.onset, offset: $0.offset, pitch: $0.pitch, velocity: $0.velocity) },
                       pedals: input.pedals.map { ScorerPedal(onset: $0.onset, offset: $0.offset, value: $0.value) },
                       offsets: input.input_mode == "finger_release" ? .keyRelease : .sustainExtended)
}

/// A transcription with a fixture's notes and pedals (the app's pedals are on/off).
private func fixtureTranscription(_ input: ScorerInput) -> Transcription {
    Transcription(audioFileUrl: URL(filePath: "/dev/null"), notes: input.notes.map {
        TranscribedNote(onset: $0.onset, offset: $0.offset, key: $0.pitch, velocity: $0.velocity)
    }, pedals: input.pedals.map { SustainPedalEvent(onset: $0.onset, offset: $0.offset) })
}

/// A scored piece with one note, in the last printed measure (so every bar is printed): `bars` bars
/// of four beats, a beat every half second from 1 s (bar lines at 1, 3, 5, ... s), 4/4 then 3/4 from
/// bar 4, E♭ major then A minor from bar 6, and tempo changes that must not start sections.
private func syntheticResult(bars: Int = 10, offset: Double = 1.0, beatSeconds: Double = 0.5) -> ScoreResult {
    let beats = (0..<(bars * 4)).map { offset + Double($0) * beatSeconds }
    let lastQuarter = Double(4 * min(bars, 4) + 3 * max(0, bars - 4) - 1)
    let last = QuantizedNote(id: "last", pitch: 48, onsetSec: beats[beats.count - 1], offsetSec: beats[beats.count - 1] + 0.4,
                             velocity: 64, onsetBeat: lastQuarter, durationBeat: 1, onsetQuarter: lastQuarter, durationQuarter: 1,
                             measure: bars, beatInMeasure: 0, staff: 2, underPedal: false, isGrace: false)
    let grid = BeatGrid(beatsSec: beats, downbeatIndices: Array(stride(from: 0, to: bars * 4, by: 4)), metreSegments: [
        MetreSegment(startBar: 0, endBar: 4, pulseGroupingID: 2, writtenTSID: 0, quartersPerBeat: 1),
        MetreSegment(startBar: 4, endBar: bars, pulseGroupingID: 1, writtenTSID: 1, quartersPerBeat: 1),
    ])
    return ScoreResult(grid: grid, keyFifths: -3, keyMode: "major", notes: [last], pedalLines: [], title: "Synthetic", composer: "",
                       pickupQuarters: 0,
                       keySegments: [KeySegment(startBar: 0, endBar: 6, fifths: -3, mode: "major"),
                                     KeySegment(startBar: 6, endBar: bars, fifths: 0, mode: "minor")],
                       tempoSegments: [TempoSegment(startBar: 0, endBar: 2, bpm: 60), TempoSegment(startBar: 2, endBar: 7, bpm: 90),
                                       TempoSegment(startBar: 7, endBar: bars, bpm: 70)])
}

/// A generated piece of `beats` beats at 120 bpm from 0.5 s: a bass note and a chord on every
/// other beat, a lighter chord between and a moving melody. The scorer reads it in 4/4.
private func generatedPiece(beats: Int) -> ScorerInput {
    var notes: [ScorerNote] = []
    let melody = [72, 74, 76, 77, 79, 77, 76, 74]
    let bass = [36, 43, 41, 43]
    for pair in 0..<(beats / 2) {
        let t = 0.5 + Double(pair)
        func add(_ pitch: Int, _ onset: Double, _ duration: Double, _ velocity: Int) {
            notes.append(ScorerNote(id: "n\(notes.count)", onset: onset, offset: onset + duration, pitch: pitch, velocity: velocity))
        }
        add(bass[pair % 4], t, 0.45, 100)
        for p in [60, 64, 67] { add(p, t, 0.225, 85) }
        add(melody[pair % 8], t + 0.25, 0.225, 60)
        for p in [64, 67] { add(p, t + 0.5, 0.225, 55) }
        add(melody[(pair + 3) % 8], t + 0.75, 0.225, 55)
    }
    return ScorerInput(notes: notes, pedals: [], offsets: .keyRelease)
}

/// Estimated clefs with changes inside sections (which must not start sections).
private let syntheticClefs: [Int: [MusicXMLWriter.ClefSegment]] = [
    1: [.init(startBar: 0, endBar: 3, clef: .treble), .init(startBar: 3, endBar: 5, clef: .bass), .init(startBar: 5, endBar: 10, clef: .treble)],
    2: [.init(startBar: 0, endBar: 10, clef: .bass)],
]

private func sheet(_ result: ScoreResult, _ corrections: ScoreCorrections) -> ScoredSheet {
    ScoredSheet(result: result, document: "<?xml?>", corrections: corrections,
                sections: ScoreSection.derive(result: result, corrections: corrections, autoClefs: syntheticClefs),
                autoClefs: syntheticClefs, evidence: ScoreEvidence(writtenTSProbs: [], tokens: 0, trimOffsetSec: 0, notes: []),
                seconds: 0)
}

final class ScoreCorrectionsTests: XCTestCase {

    private func calibration() throws -> ScorerCalibration {
        try SheetMusicEngine.loadCalibration(bundle: Bundle(for: SheetMusicEngine.self))
    }

    private func cpuModels() throws -> CoreMLScoreModels {
        try CoreMLScoreModels(computeUnits: .cpuOnly, bundle: Bundle(for: SheetMusicEngine.self))
    }

    // MARK: - Sections

    func testAutomaticSectionsFollowTimeSignatureAndKeyChangesOnly() {
        let sections = ScoreSection.derive(result: syntheticResult(), corrections: ScoreCorrections(), autoClefs: syntheticClefs)
        XCTAssertEqual(sections.map { [$0.startBar, $0.endBar] }, [[0, 4], [4, 6], [6, 10]], "tempo and clef changes start no section")
        XCTAssertEqual(sections.map(\.label), ["Bars 1–4 · 4/4 · E♭ major", "Bars 5–6 · 3/4 · E♭ major", "Bars 7–10 · 3/4 · A minor"])
        XCTAssertEqual(sections.map(\.startSec), [0, 9, 13], "anchored at their bar lines")
        XCTAssertEqual(sections[1].autoClefs[1], .bass, "the estimated clef at the section's first bar")
        XCTAssertEqual(sections[1].clef(staff: 1), .bass)
        XCTAssertTrue(sections.allSatisfy { $0.pins.isEmpty })
    }

    /// A section stored at t starts at the first bar line at or after t − 0.15 s: the bars a lock
    /// from that time governs.
    func testSectionStartBarFollowsTheLockRule() {
        let grid = syntheticResult().grid
        // Bar lines at 1, 3, 5, ..., 19 s.
        XCTAssertEqual(grid.sectionStartBar(atSeconds: -4), 0)
        XCTAssertEqual(grid.sectionStartBar(atSeconds: 0), 0)
        XCTAssertEqual(grid.sectionStartBar(atSeconds: 1.1), 0, "the 1 s line is within the lead")
        XCTAssertEqual(grid.sectionStartBar(atSeconds: 1.2), 1, "the 1 s line is before the lock: the next bar")
        XCTAssertEqual(grid.sectionStartBar(atSeconds: 2.0), 1)
        XCTAssertEqual(grid.sectionStartBar(atSeconds: 3.0), 1)
        XCTAssertEqual(grid.sectionStartBar(atSeconds: 9), 4)
        XCTAssertEqual(grid.sectionStartBar(atSeconds: 500), 10, "after the last bar line: no bar")
        XCTAssertEqual(BeatGrid.empty.sectionStartBar(atSeconds: 3), 0)
        XCTAssertEqual(ScoreCorrections.lockTime(forStart: 9), 8.85)
        XCTAssertEqual(ScoreCorrections.lockTime(forStart: 0), 0)
    }

    /// Sections are stored in seconds; after re-scoring moves the bar lines each start follows the
    /// lock rule on the new bar lines, and a section that covers no bar is not shown (the later
    /// one keeps the bars).
    func testStoredSectionStartsFollowBarLinesAfterBarsMove() {
        var corrections = ScoreCorrections()
        corrections.sections = [.init(start: 0), .init(start: 4.9), .init(start: 9.05), .init(start: 9.1)]
        let sections = ScoreSection.derive(result: syntheticResult(), corrections: corrections, autoClefs: syntheticClefs)
        XCTAssertEqual(sections.map(\.startBar), [0, 2, 4], "4.9 s → the 5 s line, 9.05 and 9.1 s → the 9 s line once")
        XCTAssertEqual(sections.map(\.endBar), [2, 4, 10])
        XCTAssertEqual(sections.map(\.startSec), [0, 4.9, 9.1], "the stored anchors are kept; the later of two on one bar wins")

        // The same corrections against a slower, later grid (bar lines at 1.6, 4.0, 6.4, 8.8, 11.2, ... s):
        // the 4.0 s line is before a lock from 4.75 s, so that section starts at the 6.4 s line.
        let moved = syntheticResult(bars: 8, offset: 1.6, beatSeconds: 0.6)
        let after = ScoreSection.derive(result: moved, corrections: corrections, autoClefs: syntheticClefs)
        XCTAssertEqual(after.map(\.startBar), [0, 2, 4])
        XCTAssertEqual(after.map(\.barsLabel), ["Bars 1–2", "Bars 3–4", "Bars 5–8"])
    }

    /// Finding 7: sections that land on one bar give the inspector and the score the same key (the
    /// later section's), and edits from the inspector go to that section.
    func testSectionsOnOneBarUseOneCollisionRuleForKeysAndPins() {
        let result = syntheticResult()
        var c = ScoreCorrections()
        let aMinor = ScoreKey(fifths: 0, mode: "minor"), dMajor = ScoreKey(fifths: 2, mode: "major")
        c.sections = [.init(start: 0), .init(start: 5.0, pins: .init(key: aMinor)), .init(start: 5.05, pins: .init(key: dMajor))]
        let derived = ScoreSection.derive(result: result, corrections: c, autoClefs: syntheticClefs)
        XCTAssertEqual(derived.map(\.startBar), [0, 2])
        XCTAssertEqual(derived[1].pins.key, dMajor)
        let keys = ScoreCorrections.keySegments(c.keyOverrides(), grid: result.grid)
        XCTAssertEqual(keys, [KeySegment(startBar: 2, endBar: Int.max, fifths: 2, mode: "major")])

        // An edit acts on the shown sections: the hidden one goes, the shown one changes.
        c.updatePins(section: 1, derived: derived) { $0.leftHandClef = .treble }
        XCTAssertEqual(c.sections.map(\.start), [0, 5.05])
        XCTAssertEqual(c.sections[1].pins, .init(key: dMajor, leftHandClef: .treble))
        XCTAssertFalse(c.sections.contains { $0.pins.key == aMinor })

        c.mergeWithPrevious(section: 1, derived: ScoreSection.derive(result: result, corrections: c, autoClefs: syntheticClefs))
        XCTAssertEqual(c.sections.map(\.start), [0])
    }

    /// Review 2, finding 6: a hidden section never blocks an edit the shown sections allow; moving
    /// the shown boundary back past where the hidden one was stored works.
    func testHiddenSectionsDoNotBlockMoves() {
        let result = syntheticResult()
        var c = ScoreCorrections()
        c.sections = [.init(start: 0), .init(start: 5.0, pins: .init(timeSignature: "2/2")), .init(start: 5.05, pins: .init(key: ScoreKey(fifths: 2, mode: "major")))]
        let derived = ScoreSection.derive(result: result, corrections: c, autoClefs: syntheticClefs)
        XCTAssertEqual(derived.map(\.startBar), [0, 2])
        XCTAssertEqual(derived.map(\.storedIndex), [0, 2])
        XCTAssertTrue(c.moveStart(ofSection: 1, to: 3, derived: derived), "back to the 3 s bar line")
        XCTAssertEqual(c.sections.map(\.start), [0, 3])
        XCTAssertEqual(c.sections[1].pins, .init(key: ScoreKey(fifths: 2, mode: "major")))
        XCTAssertEqual(ScoreSection.derive(result: result, corrections: c, autoClefs: syntheticClefs).map(\.startBar), [0, 1])

        // Split and reset act on shown sections too.
        // Two sections on the 3 s bar line: the later one (3.05 s) is shown, and reset clears it.
        var d = ScoreCorrections()
        d.sections = c.sections + [.init(start: 3.05, pins: .init(beatScale: 2))]
        let shown = ScoreSection.derive(result: result, corrections: d, autoClefs: syntheticClefs)
        XCTAssertEqual(shown.count, 2)
        XCTAssertEqual(shown[1].pins, .init(beatScale: 2), "the later of two on one bar line is shown")
        d.reset(section: 1, derived: shown)
        XCTAssertEqual(d.sections.map(\.start), [0, 3.05])
        XCTAssertEqual(d.sections[1].pins, .init())
    }

    // MARK: - Engine mapping

    func testCorrectionsMapToLocksAndKeyOverrides() {
        var corrections = ScoreCorrections()
        corrections.sections = [
            .init(start: 0, pins: .init(timeSignature: "12/8", beatScale: 0.5)),
            .init(start: 40, pins: .init(key: ScoreKey(fifths: -2, mode: "major"), rightHandClef: .bass)),
            .init(start: 75.5, pins: .init(timeSignature: "3/4")),
        ]
        corrections.downbeats = [12.25, 6.5]
        // Section locks start `boundaryLeadSec` (0.15 s) before the stored bar lines.
        XCTAssertEqual(corrections.locks(), [
            ReconcilerLock(kind: .grouping(5), timeSec: 0, endTimeSec: 39.85),
            ReconcilerLock(kind: .writtenTS(5), timeSec: 0, endTimeSec: 39.85),
            ReconcilerLock(kind: .tempoScale(0.5), timeSec: 0, endTimeSec: 39.85),
            ReconcilerLock(kind: .grouping(1), timeSec: 75.35, endTimeSec: nil),
            ReconcilerLock(kind: .writtenTS(1), timeSec: 75.35, endTimeSec: nil),
            ReconcilerLock(kind: .downbeat, timeSec: 6.5, endTimeSec: nil),
            ReconcilerLock(kind: .downbeat, timeSec: 12.25, endTimeSec: nil),
        ])
        // Bar lines at both edges of the 40 s section (its neighbours' pins place bars) and at the
        // start of the 75.5 s one, so that each section's bars are its own.
        XCTAssertEqual(corrections.edgeLocks(), [ReconcilerLock(kind: .downbeat, timeSec: 40, endTimeSec: nil),
                                                 ReconcilerLock(kind: .downbeat, timeSec: 75.5, endTimeSec: nil)])
        // A section that pins only a key or clefs places no bars: no bar lines at its edges. A bar
        // start the user marked on a section edge is that bar line already.
        var keysOnly = ScoreCorrections()
        keysOnly.sections = [.init(start: 0), .init(start: 40, pins: .init(key: ScoreKey(fifths: 1, mode: "major"))), .init(start: 75.5)]
        XCTAssertEqual(keysOnly.edgeLocks(), [])
        var onEdge = ScoreCorrections()
        onEdge.sections = [.init(start: 0), .init(start: 40, pins: .init(timeSignature: "3/4"))]
        onEdge.downbeats = [40.005]
        XCTAssertEqual(onEdge.edgeLocks(), [])
        XCTAssertEqual(corrections.keyOverrides(), [KeyOverride(timeSec: 40, endTimeSec: 75.5, key: ScoreKey(fifths: -2, mode: "major"))])
        XCTAssertTrue(corrections.changesScore)
        XCTAssertTrue(ScoreCorrections().locks().isEmpty)
        XCTAssertFalse(ScoreCorrections().changesScore)
    }

    /// Every pinnable time signature has a grouping whose compatible written signatures include it
    /// (the reconciler ignores a written-TS lock outside them).
    func testEveryTimeSignatureChoiceHasACompatibleGrouping() throws {
        for label in MetreChoice.labels {
            let g = try XCTUnwrap(MetreChoice.grouping(for: label), label)
            let id = try XCTUnwrap(MetreChoice.writtenTSID(for: label), label)
            XCTAssertTrue(ScorerVocab.compatibleWrittenTSIDs(g).contains(id), label)
        }
    }

    func testClefPinsReplaceAutomaticClefChangesInTheirSection() {
        var corrections = ScoreCorrections()
        corrections.sections = [.init(start: 0, pins: .init(rightHandClef: .treble)), .init(start: 9), .init(start: 13)]
        let sections = ScoreSection.derive(result: syntheticResult(), corrections: corrections, autoClefs: syntheticClefs)
        let clefs = corrections.clefSegments(sections: sections, autoClefs: syntheticClefs)
        // Bars 0-3 pinned treble: the estimated change to bass at bar 3 now starts at bar 4.
        XCTAssertEqual(clefs?[1], [.init(startBar: 0, endBar: 4, clef: .treble), .init(startBar: 4, endBar: 5, clef: .bass),
                                   .init(startBar: 5, endBar: 10, clef: .treble)])
        XCTAssertNil(clefs?[2], "a staff without pins keeps its estimated clefs")
        let autoSections = ScoreSection.derive(result: syntheticResult(), corrections: ScoreCorrections(), autoClefs: syntheticClefs)
        XCTAssertNil(ScoreCorrections().clefSegments(sections: autoSections, autoClefs: syntheticClefs))
    }

    func testBarRunsOverlay() {
        let base = [(start: 0, end: 4, value: "a"), (start: 4, end: 8, value: "b")]
        let out = BarRuns.overlay(base, [(start: 2, end: 6, value: "c"), (start: 7, end: 100, value: "b")])
        XCTAssertEqual(out.map { "\($0.start)-\($0.end)\($0.value)" }, ["0-2a", "2-6c", "6-8b"])
    }

    func testNotesInAPinnedKeyTakeItsSpelling() {
        func names(_ fifths: Int, _ mode: String) -> [Int: String] {
            PitchSpeller.inKeyMorphs(fifths: fifths, mode: mode).mapValues { ["C", "D", "E", "F", "G", "A", "B"][$0] }
        }
        XCTAssertEqual(names(-3, "major"), [3: "E", 5: "F", 7: "G", 8: "A", 10: "B", 0: "C", 2: "D"])
        // A minor: the scale of C major plus G♯.
        XCTAssertEqual(names(0, "minor")[8], "G")
        XCTAssertEqual(names(0, "minor").count, 8)
        XCTAssertEqual(names(0, "major")[8], nil)
    }

    // MARK: - Edits

    func testSplitMoveMergeAndReset() {
        let result = syntheticResult()
        var c = ScoreCorrections()
        func derived() -> [ScoreSection] { ScoreSection.derive(result: result, corrections: c, autoClefs: syntheticClefs) }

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

        // Merge bars 6 (3/4, E♭) into bars 3-5 (2/2 pinned, E♭): the pin covers the merged range.
        c.mergeWithPrevious(section: 2, derived: derived())
        XCTAssertEqual(derived().map(\.startBar), [0, 2, 6])
        XCTAssertEqual(c.sections[1].pins, .init(timeSignature: "2/2"))

        // Merge two automatic sections that differ in key (and time signature): the earlier one's
        // values are pinned over both.
        c.reset(section: 1, derived: derived())
        XCTAssertEqual(c.sections[1].pins, .init())
        let before = derived()
        XCTAssertEqual(before[1].timeSignature.description, "4/4")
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
        var result = syntheticResult()
        func note(_ id: String, pitch: Int, onsetSec: Double, quarter: Double) -> QuantizedNote {
            QuantizedNote(id: id, pitch: pitch, onsetSec: onsetSec, offsetSec: onsetSec + 0.4, velocity: 64, onsetBeat: quarter,
                          durationBeat: 1, onsetQuarter: quarter, durationQuarter: 1, measure: Int(quarter / 4) + 1,
                          beatInMeasure: quarter.truncatingRemainder(dividingBy: 4), staff: 1, underPedal: false, isGrace: false)
        }
        // Bar 2 starts at 3 s (quarter 4). Both notes are drawn on its first beat.
        result.notes = [note("early", pitch: 79, onsetSec: 2.2, quarter: 4), note("onTime", pitch: 63, onsetSec: 3.01, quarter: 4)]
        let scored = result
        let model = SheetMusicModel(stored: nil, score: { c, _ in sheet(scored, c) }, save: { _ in })
        await model.load()
        let early = model.noteOnset(measure: 2, quarter: 4, pitch: 79)
        XCTAssertEqual(early?.seconds, 2.2)
        XCTAssertEqual(early?.startsBar, false)
        XCTAssertEqual(model.noteOnset(measure: 2, quarter: 4, pitch: 63)?.startsBar, true)
        XCTAssertNil(model.noteOnset(measure: 2, quarter: 6, pitch: 79), "no note drawn near there")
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

    @MainActor
    func testNewerCorrectionsAreShownWithoutAndNotOverwritten() async throws {
        let newer = Data(#"{"version": 7, "sections": [], "downbeats": []}"#.utf8)
        var saved: [ScoreCorrections] = []
        let model = SheetMusicModel(stored: newer, score: { c, _ in sheet(syntheticResult(), c) }, save: { saved.append($0) })
        XCTAssertTrue(model.ignoredNewerCorrections)
        XCTAssertEqual(model.corrections, ScoreCorrections())
        await model.load()
        XCTAssertEqual(model.sections.count, 3)
        XCTAssertTrue(saved.isEmpty, "loading never writes the stored corrections")
    }

    /// Finding 2: corrections from a newer version are read-only: every edit is refused, nothing
    /// is saved, and the library never replaces them.
    @MainActor
    func testNewerCorrectionsCannotBeEdited() async throws {
        let newer = Data(#"{"version": 2, "sections": [{"start": 0, "pins": {}}], "downbeats": [3.5], "somethingNew": 1}"#.utf8)
        var saved: [ScoreCorrections] = []
        let model = SheetMusicModel(stored: newer, score: { c, _ in sheet(syntheticResult(), c) }, save: { saved.append($0) })
        await model.load()
        XCTAssertTrue(model.isReadOnly)
        XCTAssertEqual(SheetMusicModel.readOnlyMessage,
                       "These corrections were made with a newer version of PianoTranscriber. Update the app to change them.")
        model.updatePins(section: 0) { $0.rightHandClef = .bass }
        model.setPins(.init(timeSignature: "3/4"), section: 1)
        model.split(atBar: 2)
        model.moveStart(ofSection: 2, toBar: 5)
        model.mergeWithPrevious(section: 1)
        model.reset(section: 0)
        model.barStarts(atSeconds: 4.2)
        model.undo()
        await model.waitForUpdate()
        XCTAssertEqual(model.corrections, ScoreCorrections())
        XCTAssertNil(model.updating)
        XCTAssertFalse(model.canUndo)
        XCTAssertTrue(saved.isEmpty, "nothing is saved over the newer corrections")
        XCTAssertTrue(model.isReadOnly)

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
        let model = SheetMusicModel(stored: nil, score: { c, _ in
            if !c.downbeats.isEmpty { throw ReconcilerError.infeasibleLocks }
            return sheet(syntheticResult(), c)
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

    /// A change in flight is never replaced by a newer one: the newer one is refused.
    @MainActor
    func testChangeInFlightIsNotReplaced() async throws {
        let gate = AsyncGate()
        var saved: [ScoreCorrections] = []
        let model = SheetMusicModel(stored: nil, score: { c, _ in
            if c.sections.first?.pins.timeSignature == "2/2" { await gate.wait() }
            try Task.checkCancellation()
            return sheet(syntheticResult(), c)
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
        let model = SheetMusicModel(stored: nil, score: { c, _ in
            if c.sections.first?.pins == .init(timeSignature: "2/2") { await gate.wait() }
            try Task.checkCancellation()
            return sheet(syntheticResult(), c)
        }, save: { saved.append($0) })
        await model.load()
        XCTAssertTrue(model.canEdit)
        model.updatePins(section: 0) { $0.timeSignature = "2/2" }
        XCTAssertFalse(model.canEdit)
        XCTAssertNotNil(model.updating)
        let pending = model.corrections

        // Refused while the first is pending: settings, structure, bar starts and undo.
        model.updatePins(section: 0) { $0.rightHandClef = .bass }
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
        model.updatePins(section: 0) { $0.rightHandClef = .bass }
        await model.waitForUpdate()
        XCTAssertEqual(model.sheet?.corrections.sections.first?.pins, .init(timeSignature: "2/2", rightHandClef: .bass))
        XCTAssertEqual(saved.map { $0.sections.first?.pins }, [.init(timeSignature: "2/2"), .init(timeSignature: "2/2", rightHandClef: .bass)])
        model.undo()
        await model.waitForUpdate()
        XCTAssertEqual(model.sections.first?.pins, .init(timeSignature: "2/2"), "undo takes back one change")
    }

    /// Review 2, finding 7: progress reported just before a scoring finishes cannot mark the
    /// score as updating again afterwards (which kept Share disabled).
    @MainActor
    func testLateProgressDoesNotReopenTheUpdate() async throws {
        let model = SheetMusicModel(stored: nil, score: { c, progress in
            progress(.placingNotes(0.5))
            // A report that reaches the main actor only after the scoring has finished.
            Task.detached {
                try? await Task.sleep(for: .milliseconds(20))
                progress(.writingScore)
            }
            return sheet(syntheticResult(), c)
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
        let model = SheetMusicModel(stored: nil, score: { c, _ in
            if !c.downbeats.isEmpty {
                await gate.wait()
                throw ReconcilerError.infeasibleLocks
            }
            return sheet(syntheticResult(), c)
        }, save: { saved.append($0) })
        await model.load()
        model.updatePins(section: 1) { $0.rightHandClef = .bass }   // fits
        await model.waitForUpdate()
        let good = model.corrections
        XCTAssertEqual(saved, [good])

        model.barStarts(atSeconds: 4.2)                              // doesn't fit, still being scored ...
        model.updatePins(section: 2) { $0.key = ScoreKey(fifths: 2, mode: "major") }   // ... so this is refused
        await gate.open()
        await model.waitForUpdate()
        XCTAssertEqual(model.corrections, good, "the valid earlier change stays")
        XCTAssertEqual(model.sheet?.corrections, good)
        XCTAssertEqual(model.undoStack, [ScoreCorrections()], "its undo step too")
        XCTAssertEqual(model.notice, SheetMusicModel.infeasibleMessage)
        XCTAssertEqual(saved, [good])
        XCTAssertTrue(model.canEdit)

        model.updatePins(section: 2) { $0.key = ScoreKey(fifths: 2, mode: "major") }
        await model.waitForUpdate()
        XCTAssertEqual(saved.count, 2)
        XCTAssertTrue(try XCTUnwrap(saved.last).downbeats.isEmpty)
        XCTAssertEqual(saved.last?.sections[1].pins.rightHandClef, .bass)
    }

    /// Review 2, finding 4: "Try again" while a change is being scored scores the corrections last
    /// saved, so the screen never shows a change that was not saved.
    @MainActor
    func testReloadDuringAChangeScoresTheSavedCorrections() async throws {
        let gate = AsyncGate()
        var saved: [ScoreCorrections] = []
        var scored: [ScoreCorrections] = []
        let model = SheetMusicModel(stored: nil, score: { c, _ in
            await MainActor.run { scored.append(c) }
            if c.sections.first?.pins.rightHandClef == .bass { await gate.wait() }
            try Task.checkCancellation()
            return sheet(syntheticResult(), c)
        }, save: { saved.append($0) })
        await model.load()
        model.updatePins(section: 0) { $0.rightHandClef = .bass }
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
        let model = SheetMusicModel(stored: nil, score: { c, _ in sheet(syntheticResult(), c) }, save: { c in
            if c.sections.first?.pins.rightHandClef == .bass { throw StorageFull() }
            saved.append(c)
        })
        await model.load()
        model.updatePins(section: 0) { $0.rightHandClef = .bass }
        await model.waitForUpdate()
        XCTAssertEqual(model.corrections, ScoreCorrections())
        XCTAssertEqual(model.sheet?.corrections, ScoreCorrections(), "the score shown is the one saved")
        XCTAssertEqual(model.notice, SheetMusicModel.unsavedMessage)
        XCTAssertFalse(model.canUndo)
        XCTAssertTrue(model.isUpToDate)
        XCTAssertTrue(saved.isEmpty)

        model.updatePins(section: 0) { $0.leftHandClef = .treble }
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
        let model = SheetMusicModel(stored: nil, score: { c, _ in
            // Finishes even when cancelled.
            if c.sections.first?.pins.key != nil { await gate.wait() }
            return sheet(syntheticResult(), c)
        }, save: { saved.append($0) })
        await model.load()
        model.updatePins(section: 0) { $0.key = ScoreKey(fifths: 2, mode: "major") }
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
        stored.sections = [.init(start: 0), .init(start: 8.9, pins: .init(key: ScoreKey(fifths: 2, mode: "major"))),
                           .init(start: 13, pins: .init(timeSignature: "2/2"))]
        let model = SheetMusicModel(stored: try stored.encoded(), score: { c, _ in sheet(syntheticResult(), c) }, save: { _ in })
        await model.load()
        XCTAssertEqual(model.sections.map(\.startBar), [0, 4, 6])
        XCTAssertNil(model.nearbyBoundary(toBar: 4), "tapping B's bar line offers no move")
        XCTAssertEqual(model.nearbyBoundary(toBar: 7)?.index, 2)
        model.moveStart(ofSection: 2, toBar: 4)
        await model.waitForUpdate()
        XCTAssertEqual(model.corrections, stored)
        XCTAssertEqual(model.sections.map(\.startBar), [0, 4, 6])
    }

    /// The page reports a tapped note's position in the document, which starts at a pickup's first
    /// note (midi-to-score v0.4.1 trims the pickup): "Bar starts here" finds the note where the
    /// result has it, not a quarter or so off.
    @MainActor
    func testBarStartsHereFindsTheTappedNoteAfterATrimmedPickup() async {
        // A two-beat pickup whose first note is on its second beat: the document drops the first.
        var result = syntheticResult()
        let beats = [0.0, 0.5] + result.grid.beatsSec
        result.grid = BeatGrid(beatsSec: beats, downbeatIndices: result.grid.downbeatIndices.map { $0 + 2 },
                               metreSegments: result.grid.metreSegments)
        result.pickupQuarters = 2
        func note(_ id: String, pitch: Int, quarter: Double, measure: Int) -> QuantizedNote {
            let sec = beats[Int(quarter)]
            return QuantizedNote(id: id, pitch: pitch, onsetSec: sec, offsetSec: sec + 0.4, velocity: 64, onsetBeat: quarter,
                                 durationBeat: 1, onsetQuarter: quarter, durationQuarter: 1, measure: measure,
                                 beatInMeasure: 0, staff: 1, underPedal: false, isGrace: false)
        }
        result.notes = result.notes.map { var n = $0; n.onsetQuarter += 2; n.onsetBeat += 2; return n }
            + [note("pickup", pitch: 70, quarter: 1, measure: 0), note("bar1", pitch: 72, quarter: 4, measure: 1)]
        let layout = MusicXMLWriter.buildLayout(result)
        XCTAssertEqual(layout.firstMeasure, 0)
        XCTAssertEqual(layout.starts[0], MusicXMLWriter.divs(1), "the pickup is drawn from its first note")
        XCTAssertEqual(layout.resultOffsetQuarters(measure: 0), 1)
        XCTAssertEqual(layout.resultOffsetQuarters(measure: 1), 1)

        let scored = result
        let model = SheetMusicModel(stored: nil, score: { c, _ in sheet(scored, c) }, save: { _ in })
        await model.load()
        // Drawn at document quarters 0 (the pickup's note) and 3 (bar 1's second beat).
        XCTAssertEqual(model.noteOnset(measure: 0, quarter: 0, pitch: 70)?.seconds, beats[1])
        XCTAssertEqual(model.noteOnset(measure: 1, quarter: 3, pitch: 72)?.seconds, beats[4])
        XCTAssertEqual(model.noteOnset(measure: 1, quarter: 3, pitch: 72)?.startsBar, false)
        XCTAssertNil(model.noteOnset(measure: 1, quarter: 4, pitch: 72), "where the result has it is not where it is drawn")
    }

    /// Review 3, finding 9: "Bar starts here" takes the tapped note, never one of another pitch,
    /// and nothing for a grace note.
    @MainActor
    func testBarStartsHereTakesOnlyTheTappedPitch() async throws {
        var result = syntheticResult()
        func note(_ id: String, pitch: Int, quarter: Double, sec: Double, grace: Bool) -> QuantizedNote {
            QuantizedNote(id: id, pitch: pitch, onsetSec: sec, offsetSec: sec + 0.3, velocity: 64, onsetBeat: quarter,
                          durationBeat: 1, onsetQuarter: quarter, durationQuarter: grace ? 0 : 1, measure: 2,
                          beatInMeasure: 0, staff: 1, underPedal: false, isGrace: grace)
        }
        result.notes = [note("grace", pitch: 62, quarter: 5, sec: 3.45, grace: true),
                        note("main", pitch: 60, quarter: 5.125, sec: 3.6, grace: false),
                        // A grace note of the same pitch drawn just before its principal note.
                        note("grace2", pitch: 67, quarter: 7, sec: 4.9, grace: true),
                        note("main2", pitch: 67, quarter: 7, sec: 5.0, grace: false)]
        let scored = result
        let model = SheetMusicModel(stored: nil, score: { c, _ in sheet(scored, c) }, save: { _ in })
        await model.load()
        XCTAssertNil(model.noteOnset(measure: 2, quarter: 5, pitch: 62), "a grace note starts no bar")
        XCTAssertNil(model.noteOnset(measure: 2, quarter: 5, pitch: 64), "no note of that pitch")
        XCTAssertEqual(model.noteOnset(measure: 2, quarter: 5.125, pitch: 60)?.seconds, 3.6)
        XCTAssertEqual(model.noteOnset(measure: 2, quarter: 5.125, pitch: nil)?.seconds, 3.6)
        // Codex review: the tap says which of the two it was; a principal note is never the grace note.
        XCTAssertEqual(model.noteOnset(measure: 2, quarter: 7, pitch: 67)?.seconds, 5.0)
        XCTAssertNil(model.noteOnset(measure: 2, quarter: 7, pitch: 67, grace: true), "a tapped grace note starts no bar")
    }

    /// Review 3, finding 7: splits and moves are offered only at printed bar lines: on the
    /// modulation fixture the grid has a bar line after the last printed measure.
    @MainActor
    func testSplitsAreOfferedOnlyAtPrintedBars() async throws {
        let input = try fixtureInput("modulation_4_4")
        let result = try SheetMusicPipeline.score(input, title: "m", calibration: calibration(), runner: cpuModels())
        let printed = MusicXMLWriter.buildLayout(result).lastMeasure
        XCTAssertGreaterThan(result.grid.downbeatsSec.count, printed, "the case this covers")
        let model = SheetMusicModel(stored: nil, score: { c, _ in sheet(result, c) }, save: { _ in })
        await model.load()
        let last = try XCTUnwrap(model.sections.last)
        XCTAssertEqual(model.splitBarRange(of: last)?.upperBound, printed - 1, "measure \(printed) is the last")
        if let range = model.startBarRange(of: last) { XCTAssertLessThanOrEqual(range.upperBound, printed - 1) }
        XCTAssertNil(model.barLineSeconds(printed))
        XCTAssertNotNil(model.barLineSeconds(printed - 1))
    }

    /// Finding 10: sharing waits for the change being scored, whether or not adjust mode is still
    /// open, and a failure after Done is still reported.
    @MainActor
    func testSharingWaitsForTheChangeBeingScored() async throws {
        let gate = AsyncGate()
        let model = SheetMusicModel(stored: nil, score: { c, _ in
            if !c.sections.isEmpty { await gate.wait() }
            if !c.downbeats.isEmpty { throw ReconcilerError.infeasibleLocks }
            return sheet(syntheticResult(), c)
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
        let result = syntheticResult()
        var c = ScoreCorrections()
        c.downbeats = [4.2, 10.2]   // bars 1-4 and bars 5-6 (bar lines at 9 and 13 s)
        let derived = ScoreSection.derive(result: result, corrections: c, autoClefs: syntheticClefs)
        XCTAssertEqual(derived.map(\.barStarts), [1, 1, 0])
        XCTAssertEqual(derived.map(\.hasCorrections), [true, true, false])
        XCTAssertTrue(derived.allSatisfy { $0.pins.isEmpty })
        // A bar start just before a section's first bar line belongs to it, as its bar does.
        XCTAssertTrue(derived[1].covers(seconds: 8.9))
        XCTAssertFalse(derived[0].covers(seconds: 8.9))

        var saved: [ScoreCorrections] = []
        let model = SheetMusicModel(stored: try c.encoded(), score: { c, _ in sheet(result, c) }, save: { saved.append($0) })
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
        let model = SheetMusicModel(stored: nil, score: { c, _ in sheet(syntheticResult(), c) }, save: { _ in })
        await model.load()
        let sections = model.sections   // bars 1-4, 5-6, 7-10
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
    /// document, the pitch a MIDI note, and only the bundled page counts.
    func testMalformedTapsAreRejected() throws {
        func tap(_ body: [String: Any]) -> ScoreTap? { ScoreTap(message: body, measureCount: 10) }
        XCTAssertEqual(tap(["kind": "barLine", "measureIndex": 3])?.kind, .barLine)
        XCTAssertEqual(tap(["kind": "note", "measureIndex": 9, "quarter": 12.5, "pitch": 60])?.kind, .note(quarter: 12.5, pitch: 60))
        XCTAssertEqual(tap(["kind": "note", "measureIndex": 0, "quarter": 0, "pitch": NSNull()])?.kind, .note(quarter: 0, pitch: nil))
        XCTAssertEqual(tap(["kind": "note", "measureIndex": 0, "quarter": 0])?.kind, .note(quarter: 0, pitch: nil))
        XCTAssertEqual(tap(["kind": "note", "measureIndex": 0, "quarter": 0, "pitch": 60, "grace": true])?.kind,
                       .note(quarter: 0, pitch: 60, grace: true))
        XCTAssertEqual(tap(["kind": "note", "measureIndex": 0, "quarter": 0, "pitch": 60, "grace": false])?.kind, .note(quarter: 0, pitch: 60))
        XCTAssertNil(tap(["kind": "note", "measureIndex": 0, "quarter": 0, "grace": "yes"]))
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
        XCTAssertNil(tap(["kind": "note", "measureIndex": 1, "quarter": 4, "pitch": 128]))
        XCTAssertNil(tap(["kind": "note", "measureIndex": 1, "quarter": 4, "pitch": -1]))
        XCTAssertNil(tap(["kind": "note", "measureIndex": 1, "quarter": 4, "pitch": Int.max]))
        XCTAssertNil(tap(["kind": "note", "measureIndex": 1, "quarter": 4, "pitch": 1e30]))
        XCTAssertNil(tap(["kind": "note", "measureIndex": 1, "quarter": 4, "pitch": "C4"]))
        XCTAssertNil(tap(["kind": "note", "measureIndex": 1, "quarter": Double.nan]))
        XCTAssertNil(tap(["kind": "note", "measureIndex": 1, "quarter": -1]))
        XCTAssertNil(tap(["kind": "note", "measureIndex": 1, "quarter": 1e300]))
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

    /// Contradicting locks (two bar lines a tenth of a second apart) make the reconciler give up,
    /// which the screen turns into "That doesn't fit the beats here".
    func testContradictoryLocksAreInfeasible() throws {
        let input = try fixtureInput("fixture")
        let models = try cpuModels()
        let beats = try SheetMusicPipeline.findBeats(input, calibration: calibration(), runner: models)
        var c = ScoreCorrections()
        c.downbeats = [2.0, 2.1]
        XCTAssertThrowsError(try SheetMusicPipeline.score(beats, title: "f", calibration: calibration(), runner: models,
                                                          locks: c.locks())) { error in
            XCTAssertEqual(error as? ReconcilerError, .infeasibleLocks)
        }
        // A grid without usable beats counts as not fitting too.
        XCTAssertFalse(SheetMusicEngine.isUsable(BeatGrid(beatsSec: [1, 5, 9, 13, 17], downbeatIndices: [0], metreSegments: [.fallback])))
        XCTAssertTrue(SheetMusicEngine.isUsable(syntheticResult().grid))
    }

    // MARK: - Key override

    /// A key fixed by the user reaches Model 2's Pass 2 features and the spelling, and the score's
    /// key signature: on the jig (D major, with G♯ and B♭ accidentals) E♭ major gives three flats
    /// and spells A♭ where the automatic score spells G♯.
    func testKeyOverrideChangesSpellingAndKeySignature() throws {
        let input = try fixtureInput("jig_6_8")
        let models = MemoizingScoreModelRunner(try cpuModels())
        let cal = try calibration()
        let beats = try SheetMusicPipeline.findBeats(input, calibration: cal, runner: models)
        let autoTrace = SheetMusicTrace()
        let auto = try SheetMusicPipeline.score(beats, title: "jig", calibration: cal, runner: models, trace: autoTrace)
        let eFlat = ScoreKey(fifths: -3, mode: "major")
        let trace = SheetMusicTrace()
        let keyed = try SheetMusicPipeline.score(beats, title: "jig", calibration: cal, runner: models,
                                                 keyOverrides: [KeyOverride(timeSec: 0, endTimeSec: nil, key: eFlat)], trace: trace)
        XCTAssertNotEqual(auto.keyFifths, -3)
        XCTAssertEqual(keyed.keyFifths, -3)
        XCTAssertEqual(keyed.keyMode, "major")
        XCTAssertTrue(keyed.keySegments.allSatisfy { $0.fifths == -3 && $0.mode == "major" })
        XCTAssertEqual(keyed.grid.beatsSec, auto.grid.beatsSec, "a key changes no bar lines")
        let xml = MusicXMLWriter.document(for: keyed)
        XCTAssertTrue(xml.contains("<fifths>-3</fifths>"))
        XCTAssertFalse(xml.contains("<fifths>\(auto.keyFifths)</fifths>"))

        func spelled(_ r: ScoreResult, pitchClass: Int) -> [String] {
            r.notes.filter { $0.pitch % 12 == pitchClass }.map { "\($0.step)\($0.alter)" }
        }
        let autoPC8 = spelled(auto, pitchClass: 8), keyedPC8 = spelled(keyed, pitchClass: 8)
        XCTAssertFalse(autoPC8.isEmpty)
        // The jig is in D major, so its pitch class 8 notes are G♯; in E♭ major they are A♭.
        XCTAssertTrue(autoPC8.allSatisfy { $0 == "G1" }, "auto \(Set(autoPC8))")
        XCTAssertEqual(Set(keyedPC8), ["A-1"])
        // Notes outside E♭ major are spelled by ps13 in E♭ major from their context (midi-to-score
        // v0.3.0 has no neural spelling to keep): mostly F♯ in the jig's D-major lines.
        let pc6 = keyed.notes.indices.filter { keyed.notes[$0].pitch % 12 == 6 }
        let ps13 = PitchSpeller.spell(keyed.notes.map(\.pitch), keyFifths: -3,
                                      noteKeyFifths: Array(repeating: -3, count: keyed.notes.count))
        XCTAssertEqual(spelled(keyed, pitchClass: 6), pc6.map { "\(ps13[$0].step)\(ps13[$0].alter)" })
        XCTAssertTrue(Set(spelled(keyed, pitchClass: 6)).isSubset(of: ["F1", "G-1"]))
        XCTAssertGreaterThan(spelled(keyed, pitchClass: 6).filter { $0 == "F1" }.count, pc6.count / 2)
        XCTAssertTrue(spelled(auto, pitchClass: 6).allSatisfy { $0 == "F1" })

        // Pass 2 saw the key: its extra features (on the effective grid, with the lead-shifted
        // onsets, as Pass 2 gets them) differ only in the key columns.
        let m2 = try XCTUnwrap(trace.noteRefiner)
        let grid = m2.grid
        let work = beats.notes
        let onsets = m2.leadShift.onsetBeats
        let plain = NoteRefinerFeatures.pass2ExtraFeatures(work, grid: grid, onsetBeats: onsets, staffIDs: m2.staffIDs,
                                                           keyFifths: m2.keyFifths, keyMode: m2.keyMode)
        let withKeys = NoteRefinerFeatures.pass2ExtraFeatures(work, grid: grid, onsetBeats: onsets, staffIDs: m2.staffIDs,
                                                              keyFifths: m2.keyFifths, keyMode: m2.keyMode,
                                                              noteKeys: Array(repeating: eFlat, count: work.count))
        for i in 0..<work.count {
            for c in 0..<18 { XCTAssertEqual(plain[i, c], withKeys[i, c]) }
            XCTAssertEqual(withKeys[i, 18], Float(-3.0 / 7.0))
            XCTAssertEqual(withKeys[i, 19], 0)
        }
    }

    /// A key on part of the piece changes only that part's key signature.
    func testKeyOverrideOnASectionKeepsTheRestAutomatic() throws {
        let input = try fixtureInput("jig_6_8")
        let models = try cpuModels()
        let cal = try calibration()
        let beats = try SheetMusicPipeline.findBeats(input, calibration: cal, runner: models)
        let auto = try SheetMusicPipeline.score(beats, title: "jig", calibration: cal, runner: models)
        let bar8 = auto.grid.downbeatsSec[8]
        let keyed = try SheetMusicPipeline.score(beats, title: "jig", calibration: cal, runner: models,
                                                 keyOverrides: [KeyOverride(timeSec: bar8, endTimeSec: nil, key: ScoreKey(fifths: -3, mode: "major"))])
        XCTAssertEqual(keyed.keySegments.first?.startBar, 0)
        XCTAssertEqual(keyed.keySegments.first?.fifths, auto.keyFifths)
        XCTAssertEqual(keyed.keySegments.last?.startBar, 8)
        XCTAssertEqual(keyed.keySegments.last?.fifths, -3)
    }

    /// Review 3, finding 5: a key pinned on a final measure without attacks (a tied-over chord) is
    /// written there; the estimated key segments end at the last attack.
    func testPinnedKeyReachesAFinalMeasureWithoutAttacks() {
        var result = syntheticResult(bars: 4)
        // A chord in bar 3 held through bar 4.
        result.notes = [60, 64, 67].map {
            QuantizedNote(id: "n\($0)", pitch: $0, onsetSec: 7, offsetSec: 11, velocity: 64, onsetBeat: 8, durationBeat: 8,
                          onsetQuarter: 8, durationQuarter: 8, measure: 3, beatInMeasure: 0, staff: 1, underPedal: false, isGrace: false)
        }
        result.keySegments = KeyEstimation.keySegments(result.notes, initialKey: (0, "major"))
        result.keyFifths = 0
        result.keyMode = "major"
        XCTAssertEqual(result.keySegments.last?.endBar, 3, "the estimate ends with the last attack")
        XCTAssertEqual(MusicXMLWriter.buildLayout(result).lastMeasure, 4)
        let pin = KeySegment(startBar: 3, endBar: Int.max, fifths: -3, mode: "major")
        let keyed = SheetMusicPipeline.withPinnedKeys(result, keyBars: [pin])
        XCTAssertEqual(keyed.keySegments.last, KeySegment(startBar: 3, endBar: 4, fifths: -3, mode: "major"))
        XCTAssertTrue(MusicXMLWriter.document(for: keyed).contains("<fifths>-3</fifths>"))
        XCTAssertEqual(SheetMusicPipeline.withPinnedKeys(result, keyBars: []).keySegments, result.keySegments)
    }

    /// Review 3, finding 6: pinned relative keys (C major, then A minor: no change of key signature)
    /// still write the second key, so a notation editor sees A minor. Automatic segments are written
    /// as before.
    func testPinnedRelativeKeysAreWritten() {
        var result = syntheticResult()
        result.notes = [QuantizedNote(id: "last", pitch: 60, onsetSec: 20, offsetSec: 20.4, velocity: 64, onsetBeat: 33,
                                      durationBeat: 1, onsetQuarter: 33, durationQuarter: 1, measure: 10, beatInMeasure: 2,
                                      staff: 1, underPedal: false, isGrace: false)]
        result.keyFifths = 0
        result.keyMode = "major"
        result.keySegments = [KeySegment(startBar: 0, endBar: 6, fifths: 0, mode: "major"),
                              KeySegment(startBar: 6, endBar: 10, fifths: 0, mode: "minor")]
        XCTAssertEqual(MusicXMLWriter.buildLayout(result).lastMeasure, 10)
        let automatic = MusicXMLWriter.document(for: result)
        XCTAssertEqual(automatic.components(separatedBy: "<key>").count - 1, 1, "automatic: unchanged")

        let pinned = SheetMusicPipeline.withPinnedKeys(result, keyBars: [
            KeySegment(startBar: 0, endBar: 6, fifths: 0, mode: "major"), KeySegment(startBar: 6, endBar: Int.max, fifths: 0, mode: "minor"),
        ])
        let xml = MusicXMLWriter.document(for: pinned)
        XCTAssertEqual(xml.components(separatedBy: "<key>").count - 1, 2)
        let measure7 = xml.components(separatedBy: "<measure number=\"7\"").dropFirst().first?.components(separatedBy: "</measure>").first
        XCTAssertEqual(measure7?.contains("<mode>minor</mode>"), true, "A minor from measure 7")
    }

    // MARK: - Engine

    /// Review 2, finding 1: a pinned written metre stays inside its section. Adjacent 2/4 and 2/2
    /// sections (one pulse grouping, so one written-metre decision per bar): every bar shows its
    /// own section's pin, including the bar just before the boundary that the 2/2 lock (starting
    /// 0.15 s before it) overlaps.
    func testWrittenMetrePinStaysInsideItsSection() throws {
        let input = try fixtureInput("fixture")
        let models = try cpuModels()
        let cal = try calibration()
        let beats = try SheetMusicPipeline.findBeats(input, calibration: cal, runner: models)
        let auto = try SheetMusicPipeline.score(beats, title: "f", calibration: cal, runner: models)
        var c = ScoreCorrections()
        c.sections = [.init(start: 0, pins: .init(timeSignature: "2/4")),
                      .init(start: auto.grid.downbeatsSec[2], pins: .init(timeSignature: "2/2"))]
        let result = try SheetMusicPipeline.score(beats, title: "f", calibration: cal, runner: models,
                                                  locks: c.locks(), keyOverrides: c.keyOverrides())
        let sections = ScoreSection.derive(result: result, corrections: c, autoClefs: [:])
        XCTAssertEqual(sections.count, 2)
        let tsRuns = result.grid.measureTimeSignatures
        for section in sections {
            for bar in section.startBar..<min(section.endBar, result.grid.downbeatsSec.count) {
                let ts = tsRuns.first { $0.startBar <= bar && bar < $0.endBar }?.timeSignature
                XCTAssertEqual(ts?.description, section.pins.timeSignature, "bar \(bar) of the section from bar \(section.startBar)")
            }
        }
    }

    /// Review 2, finding 5: printed measures follow the writer's layout (with a pickup and an
    /// irregular first bar too), and a pinned key reaches the notes of its printed measures only.
    func testKeyOverridesFollowThePrintedMeasures() throws {
        // The writer's layout and `PrintedMeasures` agree note for note on real scores.
        let input = try fixtureInput("fixture")
        let models = try cpuModels()
        let cal = try calibration()
        let beats = try SheetMusicPipeline.findBeats(input, calibration: cal, runner: models)
        let pickup = try SheetMusicPipeline.score(beats, title: "f", calibration: cal, runner: models,
                                                  locks: [ReconcilerLock(kind: .downbeat, timeSec: 0.5000142067566048, endTimeSec: nil)])
        let plain = try SheetMusicPipeline.score(beats, title: "f", calibration: cal, runner: models)
        for result in [pickup, plain] {
            let layout = MusicXMLWriter.buildLayout(result)
            let printed = MusicXMLWriter.PrintedMeasures(grid: result.grid, pickupQuarters: result.pickupQuarters,
                                                         lastQuarter: result.notes.map(\.onsetQuarter).max() ?? 0)
            for note in result.notes {
                let on = MusicXMLWriter.pyRoundInt(note.onsetQuarter * Double(MusicXMLWriter.divisionsPerQuarter))
                XCTAssertEqual(printed.bar(atQuarter: note.onsetQuarter), max(0, layout.measureAndOffset(on).measure - 1),
                               "note at quarter \(note.onsetQuarter)")
            }
        }
        // Since midi-to-score v0.3.0 a printed measure m is grid bar m - 1: every note's grid
        // measure is the measure it is printed in (in v0.1.0 printed measures were nominal-length
        // and drifted from the grid bars after an irregular first bar).
        let pickupLayout = MusicXMLWriter.buildLayout(pickup)
        XCTAssertGreaterThan(pickup.pickupQuarters, 0, "the case this covers")
        for note in pickup.notes {
            let on = MusicXMLWriter.pyRoundInt(note.onsetQuarter * Double(MusicXMLWriter.divisionsPerQuarter))
            XCTAssertEqual(note.measure, pickupLayout.measureAndOffset(on).measure, "note \(note.id) is printed in its grid bar")
        }

        // A grid with a one-beat pickup and a three-beat first bar (bar lines at beats 1, 4, 8):
        // printed measure 1 is grid bar 0 (beats 1-3), printed measure 2 is grid bar 1 (from beat 4).
        let grid = BeatGrid(beatsSec: (0..<16).map { 0.5 * Double($0) }, downbeatIndices: [1, 4, 8, 12],
                            metreSegments: [MetreSegment(startBar: 0, endBar: 4, pulseGroupingID: 2, writtenTSID: 0, quartersPerBeat: 1)],
                            pickupBeats: 1)
        func note(_ id: String, quarter: Double) -> QuantizedNote {
            QuantizedNote(id: id, pitch: 66, onsetSec: quarter / 2, offsetSec: quarter / 2 + 0.4, velocity: 64, onsetBeat: quarter,
                          durationBeat: 1, onsetQuarter: quarter, durationQuarter: 1, measure: grid.barAndBeat(quarter).measure,
                          beatInMeasure: 0, staff: 1, underPedal: false, isGrace: false)
        }
        var qnotes = [note("measure1", quarter: 3), note("measure2Beat1", quarter: 4), note("measure2Beat2", quarter: 5)]
        XCTAssertEqual(qnotes.map(\.measure), [1, 2, 2], "grid bars 0, 1 and 1")
        let printed = MusicXMLWriter.PrintedMeasures(grid: grid, pickupQuarters: grid.beatToQuarter(1), lastQuarter: 5)
        XCTAssertEqual([4.0, 5, 3, 0.5].map { printed.bar(atQuarter: $0) }, [1, 1, 0, 0], "the pickup counts as bar 0")
        let gFlat = KeySegment(startBar: 1, endBar: Int.max, fifths: -6, mode: "major")
        let keys = NoteRefinerDecoding.noteKeys(onsetBeats: [3, 4, 5], grid: grid, keyOverrides: [gFlat],
                                                global: ScoreKey(fifths: 2, mode: "major"))
        XCTAssertEqual(keys, [ScoreKey(fifths: 2, mode: "major"), ScoreKey(fifths: -6, mode: "major"), ScoreKey(fifths: -6, mode: "major")])

        // The pinned G♭ major spells the two notes of measure 2 G♭; measure 1, in D major, keeps F♯.
        _ = PitchSpeller.spellWithKeySegments(&qnotes, keyFifths: 2, keyMode: "major", keyOverrides: [gFlat], printedMeasures: printed)
        XCTAssertEqual(qnotes.map { "\($0.step)\($0.alter)" }, ["F1", "G-1", "G-1"])
    }

    /// Finding 5: a pinned time signature governs every bar its section shows, from the first: on
    /// the fixture a section stored at 10.018 s (a bar line moves to 9.986 s when it is re-scored)
    /// shows and gets 3/4 from the same bar.
    func testPinnedTimeSignatureCoversTheWholeSectionShown() throws {
        let input = try fixtureInput("fixture")
        let models = try cpuModels()
        let cal = try calibration()
        let beats = try SheetMusicPipeline.findBeats(input, calibration: cal, runner: models)
        var c = ScoreCorrections()
        c.sections = [.init(start: 0), .init(start: 10.017549932152033, pins: .init(timeSignature: "3/4"))]
        let result = try SheetMusicPipeline.score(beats, title: "f", calibration: cal, runner: models,
                                                  locks: c.locks(), keyOverrides: c.keyOverrides())
        let sections = ScoreSection.derive(result: result, corrections: c, autoClefs: [:])
        XCTAssertEqual(sections.count, 2)
        let pinned = try XCTUnwrap(sections.last)
        // The reconciler starts 3/4 at the 14.0 s bar line (the bar from 8.5 s is before the lock);
        // the section is shown from there too, not from the 4/4 bar nearest 10.018 s.
        print("[ScoreCorrections] pinned section from bar \(pinned.startBar) at \(result.grid.downbeatsSec[pinned.startBar]) s")
        XCTAssertEqual(pinned.timeSignature.description, "3/4")
        for bar in pinned.startBar..<pinned.endBar {
            let ts = result.grid.measureTimeSignatures.first { $0.startBar <= bar && bar < $0.endBar }?.timeSignature
            XCTAssertEqual(ts?.description, "3/4", "bar \(bar)")
        }
        XCTAssertNotEqual(sections[0].timeSignature.description, "3/4")
        let layout = MusicXMLWriter.buildLayout(result)
        XCTAssertEqual(layout.timeSignatures[pinned.startBar + 1]?.description, "3/4", "the section's first printed measure")
        XCTAssertNotEqual(layout.timeSignatures[pinned.startBar]?.description, "3/4")
    }

    /// Finding 4: splitting at a printed bar line puts the change at that printed measure, also with
    /// a pickup and an irregular first bar (the fixture with a bar start on its second beat).
    /// Bar lines are stored as the reconciler's bar lines, which the writer turns into measures by
    /// index; the printed measure's own start (one beat later here) would land a bar later.
    @MainActor
    func testSplitAtAPrintedBarLineChangesThatMeasure() async throws {
        let input = try fixtureInput("fixture")
        let transcription = fixtureTranscription(input)
        let engine = SheetMusicEngine(computeUnits: .cpuOnly)
        var stored = ScoreCorrections()
        stored.downbeats = [0.5000142067566048]
        let model = SheetMusicModel(stored: try stored.encoded(), score: { c, progress in
            try await engine.sheet(for: transcription, noteOffsets: input.offsets, title: "Fixture", corrections: c, progress: progress)
        }, save: { _ in })
        await model.load()
        let before = try XCTUnwrap(model.sheet)
        XCTAssertEqual(Array(before.result.grid.downbeatIndices.prefix(3)), [1, 4, 8], "a three-beat first bar")
        XCTAssertGreaterThan(before.result.pickupQuarters, 0)
        XCTAssertEqual(model.firstMeasureNumber, 0, "measure 0 is the pickup")

        // The bar line before printed measure 2 (document measure index 2).
        let bar = model.firstMeasureNumber + 2 - 1
        XCTAssertEqual(model.barLineSeconds(bar), before.result.grid.downbeatsSec[1])
        model.split(atBar: bar)
        await model.waitForUpdate()
        model.updatePins(section: 1) { $0.timeSignature = "3/4" }
        await model.waitForUpdate()
        XCTAssertNil(model.notice)
        let after = try XCTUnwrap(model.sheet)
        XCTAssertEqual(model.sections.map(\.startBar), [0, 1])
        let layout = MusicXMLWriter.buildLayout(after.result)
        XCTAssertEqual(layout.timeSignatures[2]?.description, "3/4", "the change starts at the tapped measure")
        // Measure 1 stays the first section's bar: in 4/4, three beats long between the bar start at
        // 0.5 s and the section's bar line. Before the split it is printed in the 4/4 of the pickup
        // and measure 2; after it, measure 2 is 3/4, so measure 1 is printed with the time signature
        // of its length and the pickup shares it (midi-to-score v0.4.2: OSMD never draws a time
        // signature on measure 1 when the pickup has its own, so the two print one).
        XCTAssertEqual(after.result.grid.measureTimeSignatures.first { $0.startBar <= 0 && 0 < $0.endBar }?.timeSignature.description, "4/4")
        XCTAssertEqual(after.result.grid.downbeatIndices[1] - after.result.grid.downbeatIndices[0], 3)
        XCTAssertEqual(MusicXMLWriter.buildLayout(before.result).timeSignatures[1]?.description, "4/4")
        XCTAssertEqual(layout.timeSignatures[1]?.description, "3/4")
        XCTAssertEqual(layout.timeSignatures[0], layout.timeSignatures[1])
        XCTAssertEqual(model.sections[0].timeSignature.description, "4/4")
        XCTAssertEqual(model.firstMeasureNumber + model.measureIndices(of: model.sections[1]).lowerBound, 2,
                       "and the tint starts there")
    }

    // MARK: - Pinned metres at section edges

    /// A model scoring `input` through the engine, as the sheet music screen does.
    @MainActor
    private func engineModel(_ input: ScorerInput, title: String) -> SheetMusicModel {
        let engine = SheetMusicEngine(computeUnits: .cpuOnly)
        let transcription = fixtureTranscription(input)
        return SheetMusicModel(stored: nil, score: { c, progress in
            try await engine.sheet(for: transcription, noteOffsets: input.offsets, title: title, corrections: c, progress: progress)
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
        let result = try XCTUnwrap(model.sheet, file: file, line: line).result
        let grid = result.grid
        let layout = MusicXMLWriter.buildLayout(result)
        let sections = model.sections
        XCTAssertEqual(sections.map(\.timeSignature.description), expected, "\(name): the strip", file: file, line: line)
        guard sections.count == expected.count else { return }
        for (i, section) in sections.enumerated() {
            let what = "\(name): section \(i) (bars \(section.startBar)..<\(section.endBar))"
            guard section.startBar < grid.downbeatsSec.count else {
                XCTFail("\(what) has no bar line", file: file, line: line)
                continue
            }
            if i > 0, section.pins.timeSignature != nil || sections[i - 1].pins.timeSignature != nil {
                XCTAssertEqual(grid.downbeatsSec[section.startBar], section.startSec, accuracy: 0.03,
                               "\(what) starts on its own bar line", file: file, line: line)
            }
            var irregular: [Int] = []
            for bar in section.startBar..<min(section.endBar, grid.downbeatsSec.count) {
                let measureStart = MusicXMLWriter.divs(grid.beatToQuarter(Double(grid.downbeatIndices[bar])))
                let printed = layout.measureAndOffset(measureStart)
                XCTAssertEqual(printed.measure, bar + 1, "\(what): bar \(bar) is printed measure \(bar + 1)", file: file, line: line)
                XCTAssertEqual(printed.offset, 0, "\(what): bar \(bar)", file: file, line: line)
                let nominal = try XCTUnwrap(grid.measureTimeSignatures.first { $0.startBar <= bar && bar < $0.endBar }?.timeSignature)
                XCTAssertEqual(nominal.description, expected[i], "\(what): bar \(bar)", file: file, line: line)
                let shown = try XCTUnwrap(layout.timeSignatures[bar + 1])
                if shown != nominal {
                    irregular.append(bar)
                    XCTAssertNotEqual(layout.length(bar + 1), MusicXMLWriter.divs(nominal.quartersPerBar), "\(what): bar \(bar)", file: file, line: line)
                    XCTAssertEqual(shown, MusicXMLWriter.syncTimeSignature(layout.length(bar + 1), nominal: nominal),
                                   "\(what): bar \(bar) is labelled with its length", file: file, line: line)
                }
            }
            XCTAssertLessThanOrEqual(irregular.count, 1, "\(what): irregular bars \(irregular)", file: file, line: line)
            if !irregular.isEmpty { print("[ScoreCorrections] \(what): bar \(irregular[0]) is irregular (\(layout.timeSignatures[irregular[0] + 1]!))") }
        }
    }

    /// The owner's report on Rush E (a two-four piece): a stretch of an odd number of 2/4 bars
    /// pinned to 4/4 printed the next section's first bar inside the last 4/4 bar ("for 1 bar the
    /// sheet music still shows 4/4"), and the 4/4 bars didn't start where the section did. Here a
    /// generated piece pinned to 2/4, then 21 of its bars (an odd number) pinned to 4/4: the 4/4
    /// starts and ends on the section's bar lines, and the half bar left over is printed as such.
    @MainActor
    func testFourFourOverAnOddNumberOfTwoFourBarsKeepsToItsSection() async throws {
        let model = engineModel(generatedPiece(beats: 96), title: "Two-four")
        await model.load()
        model.updatePins(section: 0) { $0.timeSignature = "2/4" }
        await model.waitForUpdate()
        try assertSectionsPrint(["2/4"], model, "all 2/4")
        model.split(atBar: 20)
        await model.waitForUpdate()
        model.split(atBar: 41)
        await model.waitForUpdate()
        XCTAssertEqual(model.sections.map(\.startBar), [0, 20, 41])
        model.updatePins(section: 1) { $0.timeSignature = "4/4" }
        await model.waitForUpdate()
        try assertSectionsPrint(["2/4", "4/4", "2/4"], model, "21 bars of 2/4 as 4/4")
        XCTAssertEqual(model.sections[1].endBar - model.sections[1].startBar, 11, "ten 4/4 bars and the half bar left over")
    }

    /// A pinned time signature stays in its section; the automatic sections beside it keep theirs,
    /// from their first bar to their last: a section in the middle (11 bars of 4/4 as 3/4, so beats
    /// are left over), at the start and at the end.
    @MainActor
    func testPinnedTimeSignatureDoesNotSpreadIntoAutomaticSections() async throws {
        let input = generatedPiece(beats: 96)
        for (splits, pinned, label, expected) in [([10, 21], 1, "3/4", ["4/4", "3/4", "4/4"]),
                                                  ([10], 0, "3/4", ["3/4", "4/4"]),
                                                  ([14], 1, "2/4", ["4/4", "2/4"])] {
            let model = engineModel(input, title: "Generated")
            await model.load()
            try assertSectionsPrint(["4/4"], model, "automatic")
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
    /// `pickup_4_4` up to measure 5.
    @MainActor
    func testPinnedTimeSignatureAfterAPickupKeepsToItsSection() async throws {
        let model = engineModel(try fixtureInput("pickup_4_4"), title: "Pickup")
        await model.load()
        XCTAssertEqual(model.firstMeasureNumber, 0, "the case this covers")
        model.split(atBar: 3)
        await model.waitForUpdate()
        model.split(atBar: 5)
        await model.waitForUpdate()
        model.updatePins(section: 1) { $0.timeSignature = "3/4" }
        await model.waitForUpdate()
        try assertSectionsPrint(["4/4", "3/4", "4/4"], model, "pickup_4_4")
        XCTAssertEqual(model.firstMeasureNumber + model.measureIndices(of: model.sections[1]).lowerBound, 4)
    }

    // MARK: - Pickups

    /// A pickup is printed as measure 0. It belongs to bar 0 and the first section (tinted with it),
    /// has no bar line of its own to split at, and its notes can start a bar. Every printed measure
    /// m from 1 is grid bar m - 1, so bar-line taps give the grid's bar lines. On `pickup_4_4` the
    /// pickup comes from an opening beat the reconciler missed (three beats with v0.4.x); on
    /// `lead_in_4_4` from Model 2's lead shift (one beat).
    @MainActor
    func testAPickupIsMeasureZeroOfTheFirstSection() async throws {
        var closingBarLineCovered = false
        for (name, pickup) in [("pickup_4_4", 3), ("lead_in_4_4", 1)] {
            let input = try fixtureInput(name)
            let engine = SheetMusicEngine(computeUnits: .cpuOnly)
            let model = SheetMusicModel(stored: nil, score: { c, progress in
                try await engine.sheet(for: fixtureTranscription(input), noteOffsets: input.offsets, title: name, corrections: c,
                                       progress: progress)
            }, save: { _ in })
            await model.load()
            let sheet = try XCTUnwrap(model.sheet, name)
            let result = sheet.result
            let grid = result.grid
            let layout = MusicXMLWriter.buildLayout(result)
            XCTAssertEqual(grid.pickupBeats, pickup, "\(name): the case this covers")
            XCTAssertEqual(result.pickupQuarters, Double(pickup), name)
            XCTAssertTrue(sheet.document.contains("<measure number=\"0\" implicit=\"yes\">"), name)
            XCTAssertEqual(model.firstMeasureNumber, 0, "\(name): measure 0 is the pickup")
            XCTAssertEqual(model.documentMeasureCount, layout.lastMeasure + 1, name)

            // The pickup is bar 0 of the first section; the section starts at the piece's start.
            let first = try XCTUnwrap(model.sections.first)
            XCTAssertEqual(first.startBar, 0, name)
            XCTAssertEqual(model.sectionIndex(containingBar: 0), 0, name)
            XCTAssertEqual(model.measureIndices(of: first).lowerBound, 0, "\(name): the pickup is tinted with the first section")
            XCTAssertEqual(model.measureIndices(of: model.sections.last!).upperBound, layout.lastMeasure, "\(name): up to the last measure")
            // The strip ends at the last printed measure, not at the grid's closing bar line (when it has one).
            if grid.downbeatsSec.count == layout.lastMeasure + 1 { closingBarLineCovered = true }
            XCTAssertEqual(model.sections.last?.lastMeasure, layout.lastMeasure, name)
            XCTAssertEqual(model.sections.last?.endBar, layout.lastMeasure, name)
            let pickupNotes = result.notes.filter { $0.measure == 0 }
            XCTAssertFalse(pickupNotes.isEmpty, name)
            XCTAssertTrue(pickupNotes.allSatisfy { $0.onsetSec < grid.downbeatsSec[0] + SheetMusicModel.sameOnsetSeconds }, name)
            XCTAssertTrue(pickupNotes.allSatisfy { first.covers(seconds: $0.onsetSec) }, name)

            // No split before measure 1; the bar line before measure m (m >= 2) is grid bar line m - 1.
            XCTAssertNil(model.barLineSeconds(0), "\(name): the pickup has no bar line to split at")
            XCTAssertEqual(model.splitBarRange(of: first)?.lowerBound, 1, name)
            for bar in 1..<min(grid.downbeatsSec.count, layout.lastMeasure) {
                XCTAssertEqual(model.barLineSeconds(bar), grid.downbeatsSec[bar], "\(name): bar line before measure \(bar + 1)")
                let measureStart = MusicXMLWriter.divs(grid.beatToQuarter(Double(grid.downbeatIndices[bar])))
                XCTAssertEqual(layout.measureAndOffset(measureStart).measure, bar + 1, name)
                XCTAssertEqual(layout.measureAndOffset(measureStart).offset, 0, name)
            }

            // A pickup note's onset can be marked as a bar start (the tap names it a note in the pickup).
            // The page reports where the note is drawn: the document starts at the (trimmed) pickup.
            let note = try XCTUnwrap(pickupNotes.first { !$0.isGrace })
            let drawn = note.onsetQuarter - Double(layout.starts[layout.firstMeasure]!) / Double(MusicXMLWriter.divisionsPerQuarter)
            if name == "lead_in_4_4" {
                XCTAssertEqual(drawn, 0, "the pickup is trimmed to its first note, drawn first")
                XCTAssertGreaterThan(note.onsetQuarter, 0.26, "a lookup by the result's quarter would miss it")
            }
            let onset = try XCTUnwrap(model.noteOnset(measure: 0, quarter: drawn, pitch: note.pitch), name)
            XCTAssertEqual(onset.seconds, note.onsetSec)
            XCTAssertFalse(onset.startsBar, name)
        }
        XCTAssertTrue(closingBarLineCovered, "a grid with a closing bar line after the last printed measure is covered")
    }

    /// With a lead shift the printed grid has a beat before the grid the reconciler and BeatMetre
    /// found: sections, bar-line anchors and pinned keys use the printed grid, and a bar start the
    /// user marks (in recording seconds) is where they put it.
    @MainActor
    func testCorrectionsFollowTheLeadShiftedGrid() async throws {
        let input = try fixtureInput("lead_in_4_4")
        let models = try cpuModels()
        let cal = try calibration()
        let beats = try SheetMusicPipeline.findBeats(input, calibration: cal, runner: models)
        let trace = SheetMusicTrace()
        let auto = try SheetMusicPipeline.score(beats, title: "lead in", calibration: cal, runner: models, trace: trace)
        let m2 = try XCTUnwrap(trace.noteRefiner)
        XCTAssertEqual(m2.leadShift.leadShift, 1, "the case this covers")
        XCTAssertEqual(try XCTUnwrap(trace.refinedGrid).beatsSec.count + 1, auto.grid.beatsSec.count)
        XCTAssertEqual(auto.grid.pickupBeats, 1)

        let engine = SheetMusicEngine(computeUnits: .cpuOnly)
        let transcription = fixtureTranscription(input)
        let model = SheetMusicModel(stored: nil, score: { c, progress in
            try await engine.sheet(for: transcription, noteOffsets: input.offsets, title: "lead in", corrections: c, progress: progress)
        }, save: { _ in })
        await model.load()
        XCTAssertEqual(model.sheet?.result.grid.beatsSec, auto.grid.beatsSec)

        // Split at the bar line before measure 3 and pin E♭ major there: the key changes at
        // measure 3 of the printed score (the key bars, found on BeatMetre's grid, move with the shift).
        let bar3 = try XCTUnwrap(model.barLineSeconds(2))
        XCTAssertEqual(bar3, auto.grid.downbeatsSec[2])
        model.split(atBar: 2)
        await model.waitForUpdate()
        model.updatePins(section: 1) { $0.key = ScoreKey(fifths: -3, mode: "major") }
        await model.waitForUpdate()
        XCTAssertNil(model.notice)
        let keyed = try XCTUnwrap(model.sheet)
        XCTAssertEqual(keyed.result.grid.beatsSec, auto.grid.beatsSec, "a key changes no bar lines")
        XCTAssertEqual(model.sections.map(\.startBar), [0, 2])
        XCTAssertEqual(model.sections[1].startSec, bar3)
        XCTAssertEqual(model.firstMeasureNumber + model.measureIndices(of: model.sections[1]).lowerBound, 3)
        XCTAssertEqual(keyed.result.keySegments.last?.startBar, 2)
        XCTAssertEqual(keyed.result.keySegments.last?.fifths, -3)
        let measure3 = keyed.document.components(separatedBy: "<measure number=\"3\"").dropFirst().first?
            .components(separatedBy: "</measure>").first
        XCTAssertEqual(measure3?.contains("<fifths>-3</fifths>"), true, "E♭ major from measure 3")
        let measure2 = keyed.document.components(separatedBy: "<measure number=\"2\"").dropFirst().first?
            .components(separatedBy: "</measure>").first
        XCTAssertEqual(measure2?.contains("<fifths>-3</fifths>"), false)

        // "Bar starts here" on a note inside measure 4 (not on its first beat): a bar line is
        // drawn at that note (a downbeat lock also turns the lead shift off).
        let target = try XCTUnwrap(auto.notes.first { n in
            n.measure == 4 && !n.isGrace && !auto.grid.downbeatsSec.contains { abs($0 - n.onsetSec) < 0.2 }
        })
        // Tapped where it is drawn: the document starts at the trimmed pickup.
        let layout = MusicXMLWriter.buildLayout(keyed.result)
        let drawn = target.onsetQuarter - Double(layout.starts[layout.firstMeasure]!) / Double(MusicXMLWriter.divisionsPerQuarter)
        let onset = try XCTUnwrap(model.noteOnset(measure: 4, quarter: drawn, pitch: target.pitch))
        XCTAssertFalse(onset.startsBar)
        model.barStarts(atSeconds: onset.seconds)
        await model.waitForUpdate()
        XCTAssertNil(model.notice)
        let marked = try XCTUnwrap(model.sheet)
        XCTAssertTrue(marked.result.grid.downbeatsSec.contains { abs($0 - target.onsetSec) < 0.03 },
                      "bar lines \(marked.result.grid.downbeatsSec), note at \(target.onsetSec)")
        XCTAssertEqual(model.sections.count, 2)
        XCTAssertEqual(model.sections[1].pins.key, ScoreKey(fifths: -3, mode: "major"))
    }

    /// Without corrections the engine writes exactly what the uncorrected scorer writes. A change
    /// re-uses the beat tracker's output, and the cached network outputs give the same document as
    /// scoring from scratch.
    func testEngineMatchesTheScorerAndReusesWorkAcrossChanges() async throws {
        let input = try fixtureInput("modulation_4_4")
        let transcription = fixtureTranscription(input)
        let engine = SheetMusicEngine(computeUnits: .cpuOnly)
        let scorerInput = SheetMusicPipeline.input(from: transcription, offsets: input.offsets)
        let models = try cpuModels()
        let cal = try calibration()

        let plain = try await engine.sheet(for: transcription, noteOffsets: input.offsets, title: "Modulation", progress: { _ in })
        let reference = MusicXMLWriter.document(for: try SheetMusicPipeline.score(scorerInput, title: "Modulation",
                                                                                calibration: cal, runner: models))
        XCTAssertEqual(plain.document, reference)
        let firstTimings = await engine.lastTimings
        XCTAssertEqual(firstTimings?.reusedBeats, false)

        var c = ScoreCorrections()
        c.sections = [.init(start: 0, pins: .init(timeSignature: "2/2", key: ScoreKey(fifths: 2, mode: "major"), leftHandClef: .treble))]
        c.downbeats = [plain.result.grid.downbeatsSec[2]]
        let corrected = try await engine.sheet(for: transcription, noteOffsets: input.offsets, title: "Modulation", corrections: c, progress: { _ in })
        let timings = await engine.lastTimings
        XCTAssertEqual(timings?.reusedBeats, true)
        print("[ScoreCorrections] first score \(firstTimings?.seconds ?? 0) s, re-score after a change \(timings?.seconds ?? 0) s")

        let fromScratch = try SheetMusicPipeline.score(scorerInput, title: "Modulation", calibration: cal,
                                                       runner: models, locks: c.locks(), keyOverrides: c.keyOverrides())
        XCTAssertEqual(corrected.result.notes, fromScratch.notes)
        XCTAssertTrue(corrected.document.contains("<beat-type>2</beat-type>"))
        XCTAssertTrue(corrected.document.contains("<fifths>2</fifths>"))
        XCTAssertFalse(corrected.document.contains("<sign>F</sign>"), "the left hand is pinned to treble everywhere")
        XCTAssertTrue(corrected.result.grid.downbeatsSec.contains { abs($0 - c.downbeats[0]) < 0.03 })
        XCTAssertEqual(corrected.sections.count, 1)
        XCTAssertEqual(corrected.sections[0].pins, c.sections[0].pins)

        // Undoing every change gives the uncorrected document again.
        let again = try await engine.sheet(for: transcription, noteOffsets: input.offsets, title: "Modulation", progress: { _ in })
        XCTAssertEqual(again.document, reference)
    }

    // MARK: - Notation marks with corrections

    /// A generated piece with what the v0.4.3 marks are made of: the right hand two octaves up for
    /// 16 beats (an 8va bracket), a crescendo, and rolled left-hand chords (four notes 30 ms apart).
    private func notationPiece(beats: Int) -> ScorerInput {
        var input = generatedPiece(beats: beats)
        var notes: [ScorerNote] = []
        for n in input.notes {
            var n = n
            let pair = Int((n.onset - 0.5).rounded(.down))
            if n.pitch >= 60 && (8..<16).contains(pair) { n.pitch += 24 }
            if (20..<36).contains(pair) { n.velocity = min(127, 30 + (pair - 20) * 6) }
            notes.append(n)
        }
        for pair in [4, 18, 40] where pair < beats / 2 {
            let t = 0.5 + Double(pair)
            notes.removeAll { $0.pitch < 60 && abs($0.onset - t) < 0.01 }
            for (i, p) in [36, 43, 48, 52].enumerated() {
                notes.append(ScorerNote(id: "roll\(pair)_\(i)", onset: t + 0.03 * Double(i), offset: t + 0.9, pitch: p, velocity: 80))
            }
        }
        notes.sort { ($0.onset, $0.pitch) < ($1.onset, $1.pitch) }
        input.notes = notes
        return input
    }

    /// Octave brackets and hairpins open and close in pairs (per number), and every roll mark is
    /// on a sounding note: what OSMD needs to draw them.
    private func assertMarksBalanced(_ xml: String, _ what: String, file: StaticString = #filePath, line: UInt = #line) {
        final class Collector: NSObject, XMLParserDelegate {
            var open: [String: Int] = [:]
            var unbalanced: [String] = []
            var inNote = false, noteHasPitch = false, noteHasArp = false, arpOnRest = 0
            var counts: [String: Int] = [:]
            func parser(_ parser: XMLParser, didStartElement name: String, namespaceURI: String?, qualifiedName: String?,
                        attributes: [String: String] = [:]) {
                switch name {
                case "note": inNote = true; noteHasPitch = false; noteHasArp = false
                case "pitch": noteHasPitch = true
                case "arpeggiate": noteHasArp = true; counts["arpeggiate", default: 0] += 1
                case "octave-shift", "wedge":
                    let key = "\(name)#\(attributes["number"] ?? "1")"
                    let type = attributes["type"] ?? ""
                    if type == "stop" {
                        if (open[key] ?? 0) == 0 { unbalanced.append("\(key) stop without start") } else { open[key]! -= 1 }
                    } else if type != "continue" {
                        if (open[key] ?? 0) > 0 { unbalanced.append("\(key) start inside another") }
                        open[key, default: 0] += 1
                        counts[name, default: 0] += 1
                    }
                case "dynamics": counts["dynamics", default: 0] += 1
                default: break
                }
            }
            func parser(_ parser: XMLParser, didEndElement name: String, namespaceURI: String?, qualifiedName: String?) {
                if name == "note" {
                    if noteHasArp && !noteHasPitch { arpOnRest += 1 }
                    inNote = false
                }
            }
        }
        let parser = XMLParser(data: Data(xml.utf8))
        let collector = Collector()
        parser.delegate = collector
        XCTAssertTrue(parser.parse(), "\(what): well-formed", file: file, line: line)
        XCTAssertEqual(collector.unbalanced, [], "\(what)", file: file, line: line)
        XCTAssertEqual(collector.open.values.filter { $0 != 0 }, [], "\(what): left open \(collector.open)", file: file, line: line)
        XCTAssertEqual(collector.arpOnRest, 0, "\(what): roll marks on rests", file: file, line: line)
        print("[ScoreCorrections] \(what): marks \(collector.counts.sorted { $0.key < $1.key })")
    }

    /// The v0.4.3 marks with corrections: splits inside an 8va bracket and a crescendo, a pinned
    /// time signature and key, and both clefs pinned (the bracket follows the pinned clef). Every
    /// document keeps its brackets and hairpins in pairs, and "Reset all" is the uncorrected score.
    @MainActor
    func testNotationMarksStayBalancedWithCorrections() async throws {
        let input = notationPiece(beats: 96)
        let model = engineModel(input, title: "Marks")
        await model.load()
        let reference = try XCTUnwrap(model.document)
        assertMarksBalanced(reference, "uncorrected")
        XCTAssertTrue(reference.contains("<octave-shift"), "the high melody is under an 8va bracket")
        XCTAssertTrue(reference.contains("<arpeggiate"), "the rolled chords are marked")
        let sheet = try XCTUnwrap(model.sheet)
        let firstHigh = try XCTUnwrap(sheet.result.notes.first { $0.pitch >= 84 })
        let bar = try XCTUnwrap(sheet.result.grid.downbeatsSec.lastIndex { $0 <= firstHigh.onsetSec + 1.5 })

        model.split(atBar: bar)
        await model.waitForUpdate()
        assertMarksBalanced(try XCTUnwrap(model.document), "split inside the bracket")
        model.split(atBar: bar + 5)
        await model.waitForUpdate()
        model.updatePins(section: 1) {
            $0.timeSignature = "3/4"
            $0.key = ScoreKey(fifths: -2, mode: "major")
            $0.rightHandClef = .bass
        }
        await model.waitForUpdate()
        XCTAssertNil(model.notice)
        let pinned = try XCTUnwrap(model.document)
        assertMarksBalanced(pinned, "pinned metre, key and bass clef")
        model.updatePins(section: 1) { $0.rightHandClef = .treble }
        await model.waitForUpdate()
        assertMarksBalanced(try XCTUnwrap(model.document), "pinned treble clef")

        // A tap on a note drawn under the bracket finds it (the page reports sounding pitches; the
        // bracket only moves where the note is drawn).
        // The brackets are planned with the pinned clefs, as the document is written.
        let corrected = try XCTUnwrap(model.sheet)
        let clefs = try XCTUnwrap(corrected.corrections.clefSegments(sections: corrected.sections, autoClefs: corrected.autoClefs))
        let plan = MusicXMLWriter.plan(corrected.result, clefSegments: clefs)
        let bracket = try XCTUnwrap(plan.ottava.first { $0.staff == 1 && $0.shiftType == "down" }, "the 8va survives the corrections")
        XCTAssertEqual(try XCTUnwrap(model.document).components(separatedBy: "<octave-shift type=\"stop\"").count - 1, plan.ottava.count,
                       "the document draws the planned brackets")
        let drawn = corrected.drawn
        let layout = MusicXMLWriter.buildLayout(drawn)
        func position(_ n: QuantizedNote) -> (measure: Int, offset: Int) { layout.measureAndOffset(MusicXMLWriter.divs(n.onsetQuarter)) }
        let inside = try XCTUnwrap(drawn.notes.first { n in
            let at = position(n)
            return n.staff == 1 && !n.isGrace && (at.measure, at.offset) >= (bracket.startMeasure, bracket.startDiv)
                && (at.measure, at.offset) < (bracket.endMeasure, bracket.endDiv)
        })
        let measure = position(inside).measure
        let offset = try XCTUnwrap(layout.resultOffsetQuarters(measure: measure))
        XCTAssertEqual(model.noteOnset(measure: measure, quarter: inside.onsetQuarter - offset, pitch: inside.pitch)?.seconds,
                       inside.onsetSec)

        model.resetAll()
        await model.waitForUpdate()
        XCTAssertEqual(model.document, reference, "the uncorrected score, byte for byte")
    }

    /// A tap on any note of a rolled chord finds it where the chord is drawn (on one onset), though
    /// the result has the later notes up to a dotted eighth after it.
    @MainActor
    func testTapOnARolledChordNoteFindsIt() async throws {
        var result = syntheticResult(bars: 8)
        func note(_ id: String, _ pitch: Int, _ sec: Double, _ quarter: Double, staff: Int) -> QuantizedNote {
            QuantizedNote(id: id, pitch: pitch, onsetSec: sec, offsetSec: sec + 0.9, velocity: 70, onsetBeat: quarter, durationBeat: 2,
                          onsetQuarter: quarter, durationQuarter: 2, measure: Int(quarter / 4) + 1,
                          beatInMeasure: quarter.truncatingRemainder(dividingBy: 4), staff: staff, underPedal: false, isGrace: false)
        }
        // Bar 2 starts at 3 s (quarter 4): C3 E3... rolled 30 ms apart, quantised a 32nd apart.
        let roll = [48, 55, 60, 64].enumerated().map { i, p in note("r\(i)", p, 3.0 + 0.03 * Double(i), 4 + 0.125 * Double(i), staff: 2) }
        result.notes = roll + [note("top", 72, 3.0, 4, staff: 1)] + result.notes
        let scored = result
        let model = SheetMusicModel(stored: nil, score: { c, _ in sheet(scored, c) }, save: { _ in })
        await model.load()
        let drawn = try XCTUnwrap(model.sheet).drawn
        XCTAssertEqual(drawn.notes.prefix(4).map(\.onsetQuarter), [4, 4, 4, 4], "the roll is drawn on one onset")
        for n in roll {
            XCTAssertEqual(model.noteOnset(measure: 2, quarter: 4, pitch: n.pitch)?.seconds, n.onsetSec, n.id)
        }
        // Each note keeps its played time, so "already starts a bar" (within 80 ms of the bar line) holds
        // for the first three notes of the roll and not for the last, 90 ms late.
        XCTAssertEqual(roll.map { model.noteOnset(measure: 2, quarter: 4, pitch: $0.pitch)?.startsBar }, [true, true, true, false])
        XCTAssertTrue(MusicXMLWriter.document(for: result).contains("<arpeggiate"))
    }

    /// A rolled chord at the very end, its notes quantised a 32nd apart and two quarters long, reaches
    /// into a second bar; drawn on its first note it ends at the bar line, and the document has one
    /// measure. The sections cover the bars drawn, not the bars before the roll was snapped.
    @MainActor
    func testSectionsEndWithTheDrawnBarsAfterAFinalRoll() async throws {
        var result = syntheticResult(bars: 4)
        let roll = [48, 55, 60, 64].enumerated().map { i, p in
            let quarter = 2 + 0.125 * Double(i), sec = 2.0 + 0.03 * Double(i)
            return QuantizedNote(id: "r\(i)", pitch: p, onsetSec: sec, offsetSec: sec + 1.0, velocity: 70, onsetBeat: quarter,
                                 durationBeat: 2, onsetQuarter: quarter, durationQuarter: 2, measure: 1, beatInMeasure: quarter,
                                 staff: 2, underPedal: false, isGrace: false)
        }
        result.notes = roll
        XCTAssertEqual(MusicXMLWriter.buildLayout(result).lastMeasure, 2, "before snapping, the roll reaches bar 2")
        let drawn = MusicXMLWriter.applyArpeggioDetection(result).result
        XCTAssertEqual(MusicXMLWriter.buildLayout(drawn).lastMeasure, 1, "drawn, it ends at the bar line")
        XCTAssertEqual(MusicXMLWriter.document(for: result).components(separatedBy: "<measure ").count - 1, 1)
        let sections = ScoreSection.derive(result: result, corrections: ScoreCorrections(), autoClefs: syntheticClefs)
        XCTAssertEqual(sections.last?.endBar, 1)
        let scored = result
        let model = SheetMusicModel(stored: nil, score: { c, _ in sheet(scored, c) }, save: { _ in })
        await model.load()
        XCTAssertEqual(model.documentMeasureCount, 1)
        XCTAssertEqual(model.sections.last?.endBar, 1)
    }

    // MARK: - Reset all

    /// "Reset all to auto" removes every kind of correction in one change: the score is then
    /// byte for byte the uncorrected one, that is what is saved, and one undo brings every
    /// correction back.
    @MainActor
    func testResetAllGivesTheUncorrectedScoreAndOneUndoBringsEverythingBack() async throws {
        let input = generatedPiece(beats: 96)
        let engine = SheetMusicEngine(computeUnits: .cpuOnly)
        let transcription = fixtureTranscription(input)
        let reference = try await engine.sheet(for: transcription, noteOffsets: input.offsets, title: "Reset", progress: { _ in }).document
        var saved: [ScoreCorrections] = []
        let model = SheetMusicModel(stored: nil, score: { c, progress in
            try await engine.sheet(for: transcription, noteOffsets: input.offsets, title: "Reset", corrections: c, progress: progress)
        }, save: { saved.append($0) })
        await model.load()
        XCTAssertEqual(model.document, reference)
        XCTAssertFalse(model.hasCorrections)
        model.resetAll()
        XCTAssertFalse(model.canUndo, "nothing to reset: no change, no undo step")

        // A split, a pinned time signature, beat, key and clefs, and a bar start.
        model.split(atBar: 6)
        await model.waitForUpdate()
        model.updatePins(section: 1) { $0.timeSignature = "3/4" }
        await model.waitForUpdate()
        model.updatePins(section: 0) {
            $0.key = ScoreKey(fifths: 2, mode: "major")
            $0.rightHandClef = .bass
            $0.leftHandClef = .treble
            $0.beatScale = 2
        }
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

    /// A reset that can't be saved is undone like any other change.
    @MainActor
    func testResetAllThatCannotBeSavedIsUndone() async throws {
        struct StorageFull: Error {}
        let model = SheetMusicModel(stored: nil, score: { c, _ in sheet(syntheticResult(), c) }, save: { c in
            if c == ScoreCorrections() { throw StorageFull() }
        })
        await model.load()
        model.updatePins(section: 0) { $0.rightHandClef = .bass }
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
