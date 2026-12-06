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

/// A fixture's scorer input (`Fixtures/SheetMusic/<name>/input.json`).
private func fixtureInput(_ name: String) throws -> (notes: [ScorerNote], pedals: [ScorerPedal]) {
    guard let url = Bundle(for: ScoreCorrectionsTests.self).url(forResource: "input", withExtension: "json",
                                                                 subdirectory: "Fixtures/SheetMusic/\(name)") else {
        throw XCTSkip("Fixtures/SheetMusic/\(name) is not in the test bundle")
    }
    struct Input: Decodable {
        struct Note: Decodable { var id: String; var onset: Double; var offset: Double; var pitch: Int; var velocity: Int }
        struct Pedal: Decodable { var onset: Double; var offset: Double; var value: Double }
        var notes: [Note]
        var pedals: [Pedal]
    }
    let input = try JSONDecoder().decode(Input.self, from: Data(contentsOf: url))
    return (input.notes.map { ScorerNote(id: $0.id, onset: $0.onset, offset: $0.offset, pitch: $0.pitch, velocity: $0.velocity) },
            input.pedals.map { ScorerPedal(onset: $0.onset, offset: $0.offset, value: $0.value) })
}

/// A scored piece without notes: `bars` bars of four beats, a beat every half second from 1 s (bar
/// lines at 1, 3, 5, ... s), 4/4 then 3/4 from bar 4, E♭ major then A minor from bar 6, and tempo
/// changes that must not start sections.
private func syntheticResult(bars: Int = 10, offset: Double = 1.0, beatSeconds: Double = 0.5) -> ScoreResult {
    let beats = (0..<(bars * 4)).map { offset + Double($0) * beatSeconds }
    let grid = BeatGrid(beatsSec: beats, downbeatIndices: Array(stride(from: 0, to: bars * 4, by: 4)), metreSegments: [
        MetreSegment(startBar: 0, endBar: 4, pulseGroupingID: 2, writtenTSID: 0, quartersPerBeat: 1),
        MetreSegment(startBar: 4, endBar: bars, pulseGroupingID: 1, writtenTSID: 1, quartersPerBeat: 1),
    ])
    return ScoreResult(grid: grid, keyFifths: -3, keyMode: "major", notes: [], pedalLines: [], title: "Synthetic", composer: "",
                       pickupQuarters: 0,
                       keySegments: [KeySegment(startBar: 0, endBar: 6, fifths: -3, mode: "major"),
                                     KeySegment(startBar: 6, endBar: bars, fifths: 0, mode: "minor")],
                       tempoSegments: [TempoSegment(startBar: 0, endBar: 2, bpm: 60), TempoSegment(startBar: 2, endBar: 7, bpm: 90),
                                       TempoSegment(startBar: 7, endBar: bars, bpm: 70)])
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

    func testNearestBarSnapsToTheClosestBarLine() {
        let grid = syntheticResult().grid
        // Bar lines at 1, 3, 5, ..., 19 s.
        XCTAssertEqual(grid.nearestBar(toSeconds: -4), 0)
        XCTAssertEqual(grid.nearestBar(toSeconds: 1.9), 0)
        XCTAssertEqual(grid.nearestBar(toSeconds: 2.0), 0, "a tie goes to the earlier bar")
        XCTAssertEqual(grid.nearestBar(toSeconds: 2.1), 1)
        XCTAssertEqual(grid.nearestBar(toSeconds: 9), 4)
        XCTAssertEqual(grid.nearestBar(toSeconds: 500), 9)
        XCTAssertEqual(BeatGrid.empty.nearestBar(toSeconds: 3), 0)
    }

    /// Sections are stored in seconds; after re-scoring moves the bar lines each start snaps to the
    /// nearest bar line, and a start that lands on the same bar as the one before is not shown.
    func testStoredSectionStartsSnapToBarLinesAfterBarsMove() {
        var corrections = ScoreCorrections()
        corrections.sections = [.init(start: 0), .init(start: 4.9), .init(start: 9.05), .init(start: 9.6)]
        let sections = ScoreSection.derive(result: syntheticResult(), corrections: corrections, autoClefs: syntheticClefs)
        XCTAssertEqual(sections.map(\.startBar), [0, 2, 4], "4.9 s → the 5 s line, 9.05 and 9.6 s → the 9 s line once")
        XCTAssertEqual(sections.map(\.endBar), [2, 4, 10])
        XCTAssertEqual(sections.map(\.startSec), [0, 4.9, 9.05], "the stored anchors are kept, not rewritten")

        // The same corrections against a slower, later grid (bar lines at 1.6, 4.0, 6.4, 8.8, 11.2, ... s).
        let moved = syntheticResult(bars: 8, offset: 1.6, beatSeconds: 0.6)
        let after = ScoreSection.derive(result: moved, corrections: corrections, autoClefs: syntheticClefs)
        XCTAssertEqual(after.map(\.startBar), [0, 1, 3])
        XCTAssertEqual(after.map(\.barsLabel), ["Bar 1", "Bars 2–3", "Bars 4–8"])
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
        XCTAssertEqual(corrections.locks(), [
            ReconcilerLock(kind: .grouping(5), timeSec: 0, endTimeSec: 40),
            ReconcilerLock(kind: .writtenTS(5), timeSec: 0, endTimeSec: 40),
            ReconcilerLock(kind: .tempoScale(0.5), timeSec: 0, endTimeSec: 40),
            ReconcilerLock(kind: .grouping(1), timeSec: 75.5, endTimeSec: nil),
            ReconcilerLock(kind: .writtenTS(1), timeSec: 75.5, endTimeSec: nil),
            ReconcilerLock(kind: .downbeat, timeSec: 6.5, endTimeSec: nil),
            ReconcilerLock(kind: .downbeat, timeSec: 12.25, endTimeSec: nil),
        ])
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

    @MainActor
    func testNewerChangeCancelsTheReScoreInFlight() async throws {
        let gate = AsyncGate()
        let model = SheetMusicModel(stored: nil, score: { c, _ in
            if c.sections.first?.pins.timeSignature == "2/2" { await gate.wait() }
            try Task.checkCancellation()
            return sheet(syntheticResult(), c)
        }, save: { _ in })
        await model.load()
        model.setPins(.init(timeSignature: "2/2"), section: 0)
        model.setPins(.init(timeSignature: "3/4"), section: 0)
        await gate.open()
        await model.waitForUpdate()
        XCTAssertEqual(model.sheet?.corrections.sections.first?.pins.timeSignature, "3/4")
        XCTAssertEqual(model.undoStack.count, 2)
    }

    /// Contradicting locks (two bar lines a tenth of a second apart) make the reconciler give up,
    /// which the screen turns into "That doesn't fit the beats here".
    func testContradictoryLocksAreInfeasible() throws {
        let input = try fixtureInput("fixture")
        let models = try cpuModels()
        let beats = try SheetMusicPipeline.findBeats(notes: input.notes, pedals: input.pedals, calibration: calibration(), runner: models)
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
        let beats = try SheetMusicPipeline.findBeats(notes: input.notes, pedals: input.pedals, calibration: cal, runner: models)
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
        // Notes outside E♭ major keep the model's spelling (F♯ stays F♯, not G♭).
        XCTAssertEqual(spelled(keyed, pitchClass: 6), spelled(auto, pitchClass: 6))

        // Pass 2 saw the key: its extra features differ only in the key columns.
        let grid = try XCTUnwrap(trace.refinedGrid)
        let m2 = try XCTUnwrap(trace.noteRefiner)
        let work = beats.notes
        let plain = NoteRefinerFeatures.pass2ExtraFeatures(work, grid: grid, onsetBeats: m2.onsets.onsetBeats, staffIDs: m2.staffIDs,
                                                           keyFifths: m2.keyFifths, keyMode: m2.keyMode)
        let withKeys = NoteRefinerFeatures.pass2ExtraFeatures(work, grid: grid, onsetBeats: m2.onsets.onsetBeats, staffIDs: m2.staffIDs,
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
        let beats = try SheetMusicPipeline.findBeats(notes: input.notes, pedals: input.pedals, calibration: cal, runner: models)
        let auto = try SheetMusicPipeline.score(beats, title: "jig", calibration: cal, runner: models)
        let bar8 = auto.grid.downbeatsSec[8]
        let keyed = try SheetMusicPipeline.score(beats, title: "jig", calibration: cal, runner: models,
                                                 keyOverrides: [KeyOverride(timeSec: bar8, endTimeSec: nil, key: ScoreKey(fifths: -3, mode: "major"))])
        XCTAssertEqual(keyed.keySegments.first?.startBar, 0)
        XCTAssertEqual(keyed.keySegments.first?.fifths, auto.keyFifths)
        XCTAssertEqual(keyed.keySegments.last?.startBar, 8)
        XCTAssertEqual(keyed.keySegments.last?.fifths, -3)
    }

    // MARK: - Engine

    /// Without corrections the engine writes exactly what the uncorrected scorer writes. A change
    /// re-uses the beat tracker's output, and the cached network outputs give the same document as
    /// scoring from scratch.
    func testEngineMatchesTheScorerAndReusesWorkAcrossChanges() async throws {
        let input = try fixtureInput("modulation_4_4")
        let transcription = Transcription(audioFileUrl: URL(filePath: "/dev/null"), notes: input.notes.map {
            TranscribedNote(onset: $0.onset, offset: $0.offset, key: $0.pitch, velocity: $0.velocity)
        }, pedals: input.pedals.map { SustainPedalEvent(onset: $0.onset, offset: $0.offset) })
        let engine = SheetMusicEngine(computeUnits: .cpuOnly)
        let (notes, pedals) = SheetMusicPipeline.notes(from: transcription)
        let models = try cpuModels()
        let cal = try calibration()

        let plain = try await engine.sheet(for: transcription, title: "Modulation", progress: { _ in })
        let reference = MusicXMLWriter.document(for: try SheetMusicPipeline.score(notes: notes, pedals: pedals, title: "Modulation",
                                                                                calibration: cal, runner: models))
        XCTAssertEqual(plain.document, reference)
        let firstTimings = await engine.lastTimings
        XCTAssertEqual(firstTimings?.reusedBeats, false)

        var c = ScoreCorrections()
        c.sections = [.init(start: 0, pins: .init(timeSignature: "2/2", key: ScoreKey(fifths: 2, mode: "major"), leftHandClef: .treble))]
        c.downbeats = [plain.result.grid.downbeatsSec[2]]
        let corrected = try await engine.sheet(for: transcription, title: "Modulation", corrections: c, progress: { _ in })
        let timings = await engine.lastTimings
        XCTAssertEqual(timings?.reusedBeats, true)
        print("[ScoreCorrections] first score \(firstTimings?.seconds ?? 0) s, re-score after a change \(timings?.seconds ?? 0) s")

        let fromScratch = try SheetMusicPipeline.score(notes: notes, pedals: pedals, title: "Modulation", calibration: cal,
                                                       runner: models, locks: c.locks(), keyOverrides: c.keyOverrides())
        XCTAssertEqual(corrected.result.notes, fromScratch.notes)
        XCTAssertTrue(corrected.document.contains("<beat-type>2</beat-type>"))
        XCTAssertTrue(corrected.document.contains("<fifths>2</fifths>"))
        XCTAssertFalse(corrected.document.contains("<sign>F</sign>"), "the left hand is pinned to treble everywhere")
        XCTAssertTrue(corrected.result.grid.downbeatsSec.contains { abs($0 - c.downbeats[0]) < 0.03 })
        XCTAssertEqual(corrected.sections.count, 1)
        XCTAssertEqual(corrected.sections[0].pins, c.sections[0].pins)

        // Undoing every change gives the uncorrected document again.
        let again = try await engine.sheet(for: transcription, title: "Modulation", progress: { _ in })
        XCTAssertEqual(again.document, reference)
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
