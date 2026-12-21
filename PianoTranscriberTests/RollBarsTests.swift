//
//  RollBarsTests.swift
//  PianoTranscriberTests
//
//  The printed bars the piano roll draws (`ScoreBars`), what is saved of them (`ScoreStore`), and
//  how the roll gets them (`RollBarsSource`).
//

import CryptoKit
import SwiftData
import XCTest
@testable import PianoTranscriber

/// A reference case as an app transcription (its `noteEnd` matching the case's input mode), and the
/// events bytes a record would hold for it.
private func barsTranscription(_ name: String) throws -> (Transcription, Data) {
    let transcription = try EngineReference.load(name).transcription
    let events = try TranscriptionEvents(notes: transcription.notes, pedals: transcription.pedals, noteEnd: transcription.noteEnd).encoded()
    return (transcription, events)
}

/// One of the Swift port's scorer fixtures (`Fixtures/SheetMusic/<name>/input.json`: notes and
/// pedals, `input_mode` sustain_extended or finger_release) as an app transcription.
func sheetMusicFixtureTranscription(_ name: String) throws -> Transcription {
    let url = try XCTUnwrap(Bundle(for: RollBarsTests.self).url(forResource: "input", withExtension: "json",
                                                                 subdirectory: "Fixtures/SheetMusic/\(name)"), name)
    struct Input: Decodable {
        struct Note: Decodable { var onset: Double; var offset: Double; var pitch: Int; var velocity: Int }
        struct Pedal: Decodable { var onset: Double; var offset: Double }
        var notes: [Note]
        var pedals: [Pedal]
        var input_mode: String
    }
    let input = try JSONDecoder().decode(Input.self, from: Data(contentsOf: url))
    return Transcription(audioFileUrl: URL(filePath: "/dev/null"),
                         notes: input.notes.map { TranscribedNote(onset: $0.onset, offset: $0.offset, key: $0.pitch, velocity: $0.velocity) },
                         pedals: input.pedals.map { SustainPedalEvent(onset: $0.onset, offset: $0.offset) },
                         noteEnd: input.input_mode == "finger_release" ? .keyRelease : .soundEnd)
}

final class RollBarsTests: XCTestCase {
    static let fixtures = ["fixture", "waltz_3_4", "jig_6_8", "etude_4_4", "modulation_4_4", "pickup_4_4", "lead_in_4_4",
                           "sections_4_4", "waltz_3_4_fr", "etude_4_4_fr", "modulation_4_4_fr", "fixture_fr"]

    // MARK: - Bars are the printed measures

    /// Every printed measure is one bar with the sheet's number (a pickup is measure 0), at the
    /// engine's measure map (where the sheet's Adjust mode puts it) with the time signature the
    /// sheet prints, and every grid beat in the bars belongs to exactly one.
    static func checkBarsArePrintedMeasures(_ sheet: ScoredSheet, _ label: String) throws {
        let bars = sheet.bars
        let map = sheet.score.metadata.measureMap
        let beats = try XCTUnwrap(sheet.score.score?.beatGrid.beatsSec, label)
        XCTAssertTrue(bars.isWellFormed, label)
        XCTAssertFalse(bars.bars.isEmpty, label)
        XCTAssertEqual(bars.bars.map(\.number), MusicXMLMeasures.numbers(in: sheet.document), "\(label): the sheet's printed numbers")
        for bar in bars.bars {
            let row = try XCTUnwrap(map.first { $0.measure == bar.number }, "\(label): measure \(bar.number)")
            XCTAssertEqual(bar.isPickup, row.isPickup, "\(label): measure \(bar.number)")
            XCTAssertEqual(bar.start, row.startSec, accuracy: 1e-9, "\(label): measure \(bar.number)")
            XCTAssertEqual(bar.timeSignatureLabel, row.displayTimeSignature, "\(label): measure \(bar.number)")
        }
        XCTAssertEqual(sheet.barLines, bars.bars.filter { !$0.isPickup }.map(\.start), label)
        // Measure m starts at the engine grid's bar line m - 1 (where Adjust mode puts it).
        let downbeats = sheet.gridDownbeats
        for bar in bars.bars where bar.number >= 1 && bar.number <= downbeats.count {
            XCTAssertEqual(bar.start, downbeats[bar.number - 1], accuracy: 1e-6, "\(label): measure \(bar.number)")
        }
        let first = try XCTUnwrap(bars.bars.first), last = try XCTUnwrap(bars.bars.last)
        // Every beat drawn is a grid beat (none extrapolated).
        for bar in bars.bars {
            for beat in bar.beats {
                XCTAssertTrue(beats.contains { abs($0 - beat) < 1e-9 }, "\(label): beat \(beat) of measure \(bar.number) is a grid beat")
            }
        }
        for beat in beats where beat >= first.start + 1e-6 && beat < last.end - 1e-6 {
            let holders = bars.bars.filter { $0.beats.contains { abs($0 - beat) < 1e-6 } }
            XCTAssertEqual(holders.count, 1, "\(label): grid beat \(beat)")
            XCTAssertTrue(holders.first?.contains(beat) ?? false, "\(label): grid beat \(beat) in its bar")
        }
    }

    /// On every reference case, scored as upstream scores it (networks replayed).
    func testBarsAreThePrintedMeasuresOnEveryReferenceCase() async throws {
        for name in EngineReference.names {
            let (sheet, _) = try await ScoreEngineTests.score(EngineReference.load(name))
            try Self.checkBarsArePrintedMeasures(sheet, name)
            let bars = sheet.bars
            switch name {
            case "pickup":
                XCTAssertEqual(bars.bars.first?.number, 0, "a pickup is measure 0")
                XCTAssertEqual(bars.bars.first?.end, sheet.gridDownbeats.first, "up to the grid's first bar line")
                XCTAssertEqual(bars.bars.first?.beats, [], "a quarter note in 2/2: no beat falls in it")
            case "fixture_locks":
                // Pinned 3/4 with a halved beat from 10 s: the bars follow the corrected grid.
                XCTAssertEqual(bars.bars.first?.timeSignatureLabel, "3/4")
                XCTAssertTrue(bars.bars.contains { $0.timeSignatureLabel == "2/4" })
            default: break
            }
        }
    }

    /// On the Swift port's scorer fixtures (a waltz, a jig in 6/8, a pickup, a lead-in, sections,
    /// key-release inputs), scored by the app's whole path on Core ML.
    func testBarsAreThePrintedMeasuresOnEveryFixture() async throws {
        let engine = try networkEngine()
        for name in Self.fixtures {
            let transcription = try sheetMusicFixtureTranscription(name)
            let sheet = try await engine.sheet(for: transcription, noteOffsets: SheetMusicPipeline.noteOffsets(for: transcription.noteEnd),
                                               title: name)
            try Self.checkBarsArePrintedMeasures(sheet, name)
            let bars = sheet.bars
            switch name {
            case "pickup_4_4":
                XCTAssertEqual(bars.bars.first?.number, 0, "a pickup is measure 0")
                XCTAssertEqual(bars.bars.first?.end, sheet.gridDownbeats.first, "up to the grid's first bar line")
            case "lead_in_4_4":
                XCTAssertEqual(bars.bars.first(where: { $0.number == 1 })?.start, sheet.gridDownbeats.first)
            case "jig_6_8":
                XCTAssertTrue(bars.bars.filter { !$0.isPickup }.allSatisfy { $0.timeSignatureLabel == "6/8" || $0 == bars.bars.last },
                              "\(bars.bars.map(\.timeSignatureLabel))")
            default: break
            }
        }
    }

    /// Corrections move the bars, and the corrected bars are the corrected sheet's printed measures
    /// (Core ML: the corrections change what the networks are asked): a bar start between bar
    /// lines, a pinned time signature from the middle, and halved beats.
    func testCorrectionsChangeTheBarsAsTheyChangeTheSheet() async throws {
        let engine = try networkEngine()
        let (transcription, events) = try barsTranscription("fixture_twice")
        let offsets = SheetMusicPipeline.noteOffsets(for: transcription.noteEnd)
        let plain = try await engine.sheet(for: transcription, noteOffsets: offsets, title: "Twice", progress: { _ in })
        try Self.checkBarsArePrintedMeasures(plain, "plain")
        let lines = plain.gridDownbeats
        XCTAssertGreaterThan(lines.count, 6)

        var barStart = ScoreCorrections()
        let between = (lines[2] + lines[3]) / 2
        barStart.addDownbeat(at: transcription.notes.map(\.onset).min { abs($0 - between) < abs($1 - between) }!)
        var pinned = ScoreCorrections()
        pinned.sections = [.init(start: 0), .init(start: lines[lines.count / 2], pins: .init(timeSignature: "3/4"))]
        var halved = ScoreCorrections()
        halved.sections = [.init(start: 0, pins: .init(beatScale: 0.5))]

        for (label, corrections) in [("bar start", barStart), ("pinned 3/4", pinned), ("beats ÷2", halved)] {
            let sheet = try await engine.sheet(for: transcription, noteOffsets: offsets, title: "Twice", corrections: corrections,
                                               progress: { _ in })
            try Self.checkBarsArePrintedMeasures(sheet, label)
            let bars = sheet.bars
            XCTAssertNotEqual(bars, plain.bars, "\(label) moves the bars")
            // The roll's request gives exactly these bars, saved under the corrections' key.
            let key = ScoreStoreKey.bars(eventsData: events, corrections: corrections)
            let (rollBars, data) = await RollBarsSource.bars(of: sheet, key: key)
            XCTAssertEqual(rollBars, bars, label)
            XCTAssertEqual(StoredScoreBars.bars(from: data, key: key), bars, label)
            if label == "pinned 3/4" {
                let measure = try XCTUnwrap(bars.bar(at: lines[lines.count / 2] + 0.01))
                XCTAssertEqual(measure.timeSignatureLabel, "3/4")
                XCTAssertTrue(bars.showsTimeSignature(at: bars.bars.firstIndex(of: measure)!), "a changed time signature is labelled")
            }
        }
    }

    // MARK: - Lookup

    private static func sample() -> ScoreBars {
        ScoreBars(bars: [
            ScoreBar(number: 0, start: 0.5, end: 1, beats: [0.5], numerator: 4, denominator: 4),
            ScoreBar(number: 1, start: 1, end: 3, beats: [1, 1.5, 2, 2.5], numerator: 4, denominator: 4),
            ScoreBar(number: 2, start: 3, end: 4.5, beats: [3, 3.5, 4], numerator: 3, denominator: 4),
            ScoreBar(number: 3, start: 4.5, end: 6, beats: [4.5, 5, 5.5], numerator: 3, denominator: 4),
        ])
    }

    func testLookupByTimeAndNumber() {
        let bars = Self.sample()
        XCTAssertTrue(bars.isWellFormed)
        XCTAssertNil(bars.bar(at: 0.2), "before the first bar")
        XCTAssertEqual(bars.bar(at: 0.5)?.number, 0)
        XCTAssertEqual(bars.bar(at: 1)?.number, 1, "half-open: a bar line belongs to the bar it starts")
        XCTAssertEqual(bars.bar(at: 2.999)?.number, 1)
        XCTAssertEqual(bars.bar(at: 5.9)?.number, 3)
        XCTAssertNil(bars.bar(at: 6), "after the last bar")
        XCTAssertEqual(bars.bar(numbered: 2)?.start, 3)
        XCTAssertNil(bars.bar(numbered: 4))
        var visited: [Int] = []
        bars.forEachBar(from: 2, to: 4.5) { _, bar in visited.append(bar.number) }
        XCTAssertEqual(visited, [1, 2])
        bars.forEachBar(from: 2, to: 2) { _, bar in visited.append(bar.number) }
        XCTAssertEqual(visited, [1, 2], "an empty interval visits nothing")
        XCTAssertNil(bars.bar(numbered: Int.min))
        XCTAssertNil(bars.bar(numbered: Int.max))
        XCTAssertEqual((0..<4).map(bars.showsTimeSignature(at:)), [false, true, true, false])
    }

    func testMalformedBarsAreRejected() {
        var gap = Self.sample()
        gap.bars[2].start = 3.2
        XCTAssertFalse(gap.isWellFormed)
        var skipped = Self.sample()
        skipped.bars[3].number = 5
        XCTAssertFalse(skipped.isWellFormed)
        var outside = Self.sample()
        outside.bars[1].beats.append(3.5)
        XCTAssertFalse(outside.isWellFormed)
        var nonFinite = Self.sample()
        nonFinite.bars[3].end = .nan
        XCTAssertFalse(nonFinite.isWellFormed)
        var latePickup = Self.sample()
        latePickup.bars[1].number = 0
        XCTAssertFalse(latePickup.isWellFormed)
    }

    func testNumbersThinOutWhenBarsAreClose() {
        XCTAssertEqual(RollBarLines.numberStride(barSpacing: 100, minimumSpacing: 30), 1)
        XCTAssertEqual(RollBarLines.numberStride(barSpacing: 20, minimumSpacing: 30), 2)
        XCTAssertEqual(RollBarLines.numberStride(barSpacing: 5, minimumSpacing: 30), 8)
        XCTAssertEqual(RollBarLines.numberStride(barSpacing: 0, minimumSpacing: 30), 1024)
        let bars = Self.sample()
        XCTAssertEqual(RollBarLines.typicalBarLength(bars, near: 0), 1.5, "the median full bar; the pickup is left out")
        XCTAssertTrue(RollBarLines.isNumbered(bars.bars[1], stride: 4), "bar 1 always")
        XCTAssertFalse(RollBarLines.isNumbered(bars.bars[3], stride: 2))
        XCTAssertFalse(RollBarLines.isNumbered(bars.bars[0], stride: 1), "never the pickup")
    }

    // MARK: - Stored bars

    func testStoredBarsRoundTripOnlyForTheirKey() throws {
        let key = Data(repeating: 7, count: 32)
        let data = try StoredScoreBars(key: key, bars: Self.sample()).encoded()
        XCTAssertEqual(StoredScoreBars.bars(from: data, key: key), Self.sample())
        XCTAssertNil(StoredScoreBars.bars(from: data, key: Data(repeating: 8, count: 32)), "another key")
        XCTAssertNil(StoredScoreBars.bars(from: nil, key: key), "nothing stored (a record from before)")
        XCTAssertNil(StoredScoreBars.bars(from: Data("garbage".utf8), key: key))
        var newer = StoredScoreBars(key: key, bars: Self.sample())
        newer.formatVersion = StoredScoreBars.formatVersion + 1
        XCTAssertNil(StoredScoreBars.bars(from: try newer.encoded(), key: key), "a newer format")
        var tampered = StoredScoreBars(key: key, bars: Self.sample())
        tampered.bars.bars[2].numerator = 5
        XCTAssertNil(StoredScoreBars.bars(from: try tampered.encoded(), key: key), "a changed value fails the checksum")
        var broken = Self.sample()
        broken.bars[2].start = 9
        XCTAssertNil(StoredScoreBars.bars(from: try StoredScoreBars(key: key, bars: broken).encoded(), key: key), "malformed")
    }

    /// Keys follow what the stored bars depend on: the events bytes (notes, pedals and what their
    /// offsets mean) and the applied corrections.
    func testKeysFollowEventsAndCorrections() throws {
        let notes = [TranscribedNote(onset: 1, offset: 2, key: 60, velocity: 80)]
        let sustain = try TranscriptionEvents(notes: notes, pedals: [], noteEnd: .soundEnd).encoded()
        let release = try TranscriptionEvents(notes: notes, pedals: [], noteEnd: .keyRelease).encoded()
        var pinned = ScoreCorrections()
        pinned.sections = [.init(start: 0, pins: .init(timeSignature: "3/4"))]
        let none = ScoreCorrections()

        XCTAssertEqual(ScoreStoreKey.bars(eventsData: sustain, corrections: none), ScoreStoreKey.bars(eventsData: sustain, corrections: none))
        XCTAssertNotEqual(ScoreStoreKey.bars(eventsData: sustain, corrections: none), ScoreStoreKey.bars(eventsData: release, corrections: none),
                          "sustain-extended and key-release offsets")
        XCTAssertNotEqual(ScoreStoreKey.bars(eventsData: sustain, corrections: none), ScoreStoreKey.bars(eventsData: sustain, corrections: pinned))
        // Bars saved by the v0.4.3 port (key "score-bars/1") never match: here even one computed the
        // old way with this build's fingerprint (an older build's differs as well).
        var old = SHA256()
        old.update(data: Data("score-bars/1".utf8))
        old.update(data: ScoreStoreKey.scorerFingerprint)
        old.update(data: Data(SHA256.hash(data: sustain)))
        let oldKey = Data(old.finalize())
        let current = ScoreStoreKey.bars(eventsData: sustain, corrections: none)
        XCTAssertNotEqual(oldKey, current)
        let oldBars = try StoredScoreBars(key: oldKey, bars: Self.sample()).encoded()
        XCTAssertNil(StoredScoreBars.bars(from: oldBars, key: current), "bars saved by the port are scored again")
        XCTAssertEqual(ScoreStoreKey.scorerFingerprint.count, 32)

        // Corrections the sheet cannot read count as none, as the sheet scores them.
        XCTAssertEqual(ScoreStoreKey.appliedCorrections(Data("not json".utf8)), none)
        var newer = try JSONSerialization.jsonObject(with: try pinned.encoded()) as! [String: Any]
        newer["version"] = ScoreCorrections.currentVersion + 1
        XCTAssertEqual(ScoreStoreKey.appliedCorrections(try JSONSerialization.data(withJSONObject: newer)), none)
        XCTAssertEqual(ScoreStoreKey.appliedCorrections(try pinned.encoded()), pinned)
        XCTAssertEqual(ScoreStoreKey.appliedCorrections(nil), none)
    }

    // MARK: - The shared scoring and the roll's source

    @MainActor
    final class Saved {
        var bars: [Data] = []
    }

    /// The corrections whose networks' outputs are recorded with `fixture`'s.
    private static func recordedCorrections() throws -> ScoreCorrections { try EngineReference.load("fixture_locks").corrections }

    /// A session for the transcription, scoring with the networks' recorded outputs of `cases`,
    /// each given after `networkSeconds`.
    @MainActor
    private func session(_ transcription: Transcription, cases: String..., networkSeconds: Double = 0) throws -> SheetScoreSession {
        let replay = ReplayScoreModels(try cases.map { try EngineReference.load($0) })
        replay.afterCall = { _ in Thread.sleep(forTimeInterval: networkSeconds) }
        let session = SheetScoreSession(engine: SheetMusicEngine(computeUnits: .cpuOnly) { _ in replay },
                                        memory: ScoringMemory(totalMemory: 0))
        session.subject = SheetScoreSession.Subject(transcription: transcription,
                                                    noteOffsets: SheetMusicPipeline.noteOffsets(for: transcription.noteEnd))
        return session
    }

    @MainActor
    func testSourceScoresOnceThenUsesWhatWasSaved() async throws {
        let (transcription, events) = try barsTranscription("fixture")
        let saved = Saved()
        let source = RollBarsSource()
        let scores = try session(transcription, cases: "fixture")
        var request = RollBarsSource.Request(title: "Fixture", eventsData: events, corrections: nil, storedBars: nil)
        await source.update(request, session: scores) { saved.bars.append($0) }
        let bars = try XCTUnwrap(source.bars)
        XCTAssertEqual(saved.bars.count, 1)
        let key = ScoreStoreKey.bars(eventsData: events, corrections: ScoreCorrections())
        XCTAssertEqual(StoredScoreBars.bars(from: saved.bars[0], key: key), bars)

        // Reopened (a new source, session and engine): the saved bars, without scoring.
        let reopened = RollBarsSource()
        let reopenedScores = try session(transcription, cases: "fixture", "fixture_locks")
        let idle = reopenedScores.engine
        request.storedBars = saved.bars[0]
        await reopened.update(request, session: reopenedScores) { saved.bars.append($0) }
        XCTAssertEqual(reopened.bars, bars)
        let idleTimings = await idle.lastTimings
        XCTAssertNil(idleTimings, "nothing was scored")
        XCTAssertEqual(reopenedScores.scoringsStarted, 0)

        // A correction: the saved bars are stale, so they are not shown; the new ones are scored
        // and saved.
        let corrections = try Self.recordedCorrections()
        request.corrections = try corrections.encoded()
        await reopened.update(request, session: reopenedScores) { saved.bars.append($0) }
        let corrected = try XCTUnwrap(reopened.bars)
        XCTAssertNotEqual(corrected, bars)
        let timings = await idle.lastTimings
        XCTAssertNotNil(timings, "scored")
        XCTAssertEqual(StoredScoreBars.bars(from: saved.bars.last,
                                            key: ScoreStoreKey.bars(eventsData: events, corrections: corrections)), corrected)
    }

    @MainActor
    func testSourceHidesStaleBarsAndStopsWhenCancelled() async throws {
        let (transcription, events) = try barsTranscription("fixture")
        let saved = Saved()
        let source = RollBarsSource()
        let scores = try session(transcription, cases: "fixture", "fixture_locks", networkSeconds: 0.1)
        source.coldStartDelay = .zero
        var request = RollBarsSource.Request(title: "Fixture", eventsData: events, corrections: nil, storedBars: nil)
        await source.update(request, session: scores) { saved.bars.append($0) }
        XCTAssertNotNil(source.bars)

        request.corrections = try Self.recordedCorrections().encoded()
        let task = Task { await source.update(request, session: scores) { saved.bars.append($0) } }
        await Task.yield()
        XCTAssertNil(source.bars, "bars for other corrections are hidden before anything is awaited")
        // Cancelled while the scorer runs: the roll stops waiting at once.
        try await Task.sleep(for: .milliseconds(150))
        XCTAssertTrue(source.isScoring)
        task.cancel()
        await task.value
        XCTAssertNil(source.bars)
        XCTAssertFalse(source.isScoring)
        XCTAssertEqual(saved.bars.count, 1, "a cancelled update saves nothing")

        // An older update that resumes after a newer one published changes nothing.
        let older = Task { await source.update(request, session: scores) { saved.bars.append($0) } }
        await Task.yield()
        request.corrections = nil
        await source.update(request, session: scores) { saved.bars.append($0) }
        let newest = source.bars
        XCTAssertNotNil(newest)
        await older.value
        XCTAssertEqual(source.bars, newest)
    }

    /// Options other than the default are part of the bars' key; the default adds nothing.
    func testBarsKeyFollowsTheOptions() throws {
        let events = Data("events".utf8)
        let plain = ScoreStoreKey.bars(eventsData: events, corrections: ScoreCorrections())
        XCTAssertEqual(ScoreStoreKey.bars(eventsData: events, corrections: ScoreCorrections(), options: ScoreOptions()), plain)
        let easy = ScoreStoreKey.bars(eventsData: events, corrections: ScoreCorrections(), options: ScoreOptions(notes: .easy))
        let clean = ScoreStoreKey.bars(eventsData: events, corrections: ScoreCorrections(), options: ScoreOptions(notes: .clean))
        XCTAssertEqual(Set([plain, easy, clean]).count, 3)
    }

    /// The roll shows the bars of the score as the sheet reads it (the piece's notes option);
    /// changing the option hides the bars before anything is awaited and never shows the other
    /// option's bars; the scoring is shared.
    @MainActor
    func testSourceShowsTheBarsOfThePiecesOptions() async throws {
        let (transcription, events) = try barsTranscription("fixture_twice")
        let saved = Saved()
        let scores = try session(transcription, cases: "fixture_twice")
        let source = RollBarsSource()
        source.coldStartDelay = .zero
        var request = RollBarsSource.Request(title: "Twice", options: ScoreOptions(notes: .easy), eventsData: events,
                                             corrections: nil, storedBars: nil)
        await source.update(request, session: scores) { saved.bars.append($0) }
        let sheet = try await scores.sheet(title: "Twice", corrections: ScoreCorrections())
        let easy = try await scores.rendition(of: sheet, .init(notes: .easy, foldRepeats: true, title: "Twice", composer: ""))
        XCTAssertEqual(source.bars, easy.bars)
        let easyKey = ScoreStoreKey.bars(eventsData: events, corrections: ScoreCorrections(), options: ScoreOptions(notes: .easy))
        XCTAssertEqual(StoredScoreBars.bars(from: saved.bars.last, key: easyKey), source.bars, "saved under the option's key")
        XCTAssertNil(StoredScoreBars.bars(from: saved.bars.last, key: ScoreStoreKey.bars(eventsData: events, corrections: ScoreCorrections())))

        // Back to every note: the easy bars are hidden at once, then the default's are shown.
        request.options = ScoreOptions()
        let task = Task { await source.update(request, session: scores) { saved.bars.append($0) } }
        await Task.yield()
        XCTAssertNil(source.bars, "bars for another option are hidden before anything is awaited")
        await task.value
        let all = try await scores.rendition(of: sheet, .init(notes: .all, foldRepeats: true, title: "Twice", composer: ""))
        XCTAssertEqual(source.bars, all.bars)
        XCTAssertTrue(all.bars.bars.contains { $0.pass == 2 }, "repeats are folded by default")
        // With repeats written out, the bars are the sheet's own.
        request.options = ScoreOptions(foldRepeats: false)
        await source.update(request, session: scores) { saved.bars.append($0) }
        XCTAssertEqual(source.bars, sheet.bars)
        XCTAssertEqual(scores.scoringsStarted, 1, "one scoring for all")

        // The easy bars saved are used again without writing.
        request.options = ScoreOptions(notes: .easy)
        request.storedBars = try XCTUnwrap(saved.bars.first)
        await source.update(request, session: scores) { saved.bars.append($0) }
        XCTAssertEqual(source.bars, easy.bars)
    }

    /// The roll scores; the sheet, opened while that scoring runs (the roll stops waiting when it
    /// is covered), joins it; opened after, it takes the sheet scored. One scoring either way, and
    /// the roll's bars are that sheet's printed measures.
    @MainActor
    func testRollThenSheetScoresOnce() async throws {
        let (transcription, events) = try barsTranscription("fixture_twice")
        let saved = Saved()
        let scores = try session(transcription, cases: "fixture_twice", networkSeconds: 0.1)
        let source = RollBarsSource()
        source.coldStartDelay = .zero
        let request = RollBarsSource.Request(title: "Twice", eventsData: events, corrections: nil, storedBars: nil)
        let roll = Task { await source.update(request, session: scores) { saved.bars.append($0) } }
        try await Task.sleep(for: .milliseconds(100))
        XCTAssertEqual(scores.scoringsStarted, 1)
        // The sheet is pushed over the roll: the roll stops waiting at once, the sheet joins.
        let opened = Task { try await scores.sheet(title: "Twice", corrections: ScoreCorrections()) }
        roll.cancel()
        await roll.value
        XCTAssertTrue(scores.isScoring(title: "Twice", corrections: ScoreCorrections()),
                      "the cancelled roll returned while the scoring goes on")
        XCTAssertNil(source.bars)
        let sheet = try await opened.value
        XCTAssertEqual(scores.scoringsStarted, 1, "the sheet joined the roll's scoring")
        let again = try await scores.sheet(title: "Twice", corrections: ScoreCorrections())
        XCTAssertEqual(again.document, sheet.document)
        XCTAssertEqual(scores.scoringsStarted, 1, "and the sheet opened again takes it")
        // Back on the roll: its bars are the sheet's, without scoring.
        await source.update(request, session: scores) { saved.bars.append($0) }
        let read = try await scores.rendition(of: sheet, .init(notes: .all, foldRepeats: true, title: "Twice", composer: ""))
        XCTAssertEqual(source.bars, read.bars)
        XCTAssertEqual(scores.scoringsStarted, 1)
    }

    /// A correction scored (and saved) in the sheet is what the roll shows on coming back,
    /// without scoring; a roll request that failed before is answered by the sheet's score.
    @MainActor
    func testCorrectionInTheSheetGivesTheRollItsBars() async throws {
        let (transcription, events) = try barsTranscription("fixture")
        let saved = Saved()
        let scores = try session(transcription, cases: "fixture", "fixture_locks")
        let plain = try await scores.sheet(title: "Fixture", corrections: ScoreCorrections())
        let corrections = try Self.recordedCorrections()
        let corrected = try await scores.sheet(title: "Fixture", corrections: corrections)
        XCTAssertEqual(scores.scoringsStarted, 2)
        XCTAssertNotEqual(corrected.document, plain.document)

        let source = RollBarsSource()
        source.coldStartDelay = .zero
        let request = RollBarsSource.Request(title: "Fixture", eventsData: events, corrections: try corrections.encoded(), storedBars: nil)
        await source.update(request, session: scores) { saved.bars.append($0) }
        XCTAssertEqual(source.bars, corrected.bars)
        XCTAssertEqual(scores.scoringsStarted, 2, "the roll took the sheet's score")
        XCTAssertEqual(StoredScoreBars.bars(from: saved.bars.last,
                                            key: ScoreStoreKey.bars(eventsData: events, corrections: corrections)), source.bars)
        // The sheet before the correction is still held (a correction whose save failed leaves it current).
        XCTAssertNotNil(scores.finishedSheet(title: "Fixture", corrections: ScoreCorrections()))
        // Another title is another document.
        XCTAssertNil(scores.finishedSheet(title: "Renamed", corrections: corrections))
    }

    /// Of two callers waiting for one scoring, one cancelled leaves the other its sheet; scoring
    /// nobody waits for is cancelled when other scoring starts, and asking for it again scores
    /// it afresh rather than joining the cancelled task.
    @MainActor
    func testCancellingOneCallerAndRestartingAfterCancellation() async throws {
        let (transcription, _) = try barsTranscription("fixture")
        let scores = try session(transcription, cases: "fixture", "fixture_locks", networkSeconds: 0.1)
        let first = Task { try await scores.sheet(title: "Twice", corrections: ScoreCorrections(), priority: .utility) }
        let second = Task { try await scores.sheet(title: "Twice", corrections: ScoreCorrections()) }
        try await Task.sleep(for: .milliseconds(100))
        first.cancel()
        let sheet = try await second.value
        XCTAssertFalse(sheet.document.isEmpty)
        XCTAssertEqual(scores.scoringsStarted, 1)

        let pinned = try Self.recordedCorrections()
        let abandoned = Task { try await scores.sheet(title: "Twice", corrections: pinned) }
        try await Task.sleep(for: .milliseconds(50))
        abandoned.cancel()
        _ = try? await abandoned.value
        // Other corrections start: the abandoned scoring is cancelled and left.
        var other = ScoreCorrections()
        other.sections = [.init(start: 0, pins: .init(key: ScoreKey(fifths: 2, mode: "major")))]
        _ = try await scores.sheet(title: "Twice", corrections: other)
        let started = scores.scoringsStarted
        let again = try await scores.sheet(title: "Twice", corrections: pinned)
        XCTAssertFalse(again.document.isEmpty, "asked again, it is scored afresh")
        XCTAssertGreaterThanOrEqual(scores.scoringsStarted, started)
    }
}

// MARK: - The library

/// The record as stored before the score's bars (and the beat tracker output of the v0.4.3 port) were saved with it.
private enum StoreBeforeBars {
    @Model
    final class TranscriptionRecord {
        @Attribute(.unique) var id: UUID
        var title: String
        var createdAt: Date
        var duration: Double
        var sourceRawValue: String
        var audioFilename: String
        var noteCount: Int
        var modelIdentifier: String
        @Attribute(.externalStorage) var eventsData: Data
        var isTranscribed: Bool = true
        var scoreCorrections: Data?

        init(id: UUID, eventsData: Data) {
            self.id = id
            title = "Old"
            createdAt = .now
            duration = 10
            sourceRawValue = TranscriptionSource.imported.rawValue
            audioFilename = "old.m4a"
            noteCount = 1
            modelIdentifier = "v0.4.0"
            self.eventsData = eventsData
        }
    }
}

/// The record as stored before sheet music options and the composer existed (by the v0.4.3 port,
/// which also saved its beat tracker output).
private enum StoreBeforeOptions {
    @Model
    final class TranscriptionRecord {
        @Attribute(.unique) var id: UUID
        var title: String
        var createdAt: Date
        var duration: Double
        var sourceRawValue: String
        var audioFilename: String
        var noteCount: Int
        var modelIdentifier: String
        @Attribute(.externalStorage) var eventsData: Data
        var isTranscribed: Bool = true
        var scoreCorrections: Data?
        var scoreBars: Data?
        @Attribute(.externalStorage) var scorerBeats: Data?

        init(id: UUID, eventsData: Data, corrections: Data, bars: Data, beats: Data? = nil) {
            self.id = id
            title = "Old"
            createdAt = .now
            duration = 10
            sourceRawValue = TranscriptionSource.imported.rawValue
            audioFilename = "old.m4a"
            noteCount = 1
            modelIdentifier = "v0.4.0"
            self.eventsData = eventsData
            scoreCorrections = corrections
            scoreBars = bars
            scorerBeats = beats
        }
    }
}

final class ScoreOptionsLibraryTests: XCTestCase {
    /// A store from before options and the composer opens with every note and no composer, its
    /// corrections and bars kept; options and composer save, reopen and clear.
    @MainActor
    func testAStoreFromBeforeOptionsOpensWithTheDefaults() throws {
        let folder = FileManager.default.temporaryDirectory.appending(path: "OptionsStore-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let url = folder.appending(path: "default.store")
        let id = UUID()
        let events = try TranscriptionEvents(notes: [TranscribedNote(onset: 1, offset: 2, key: 60, velocity: 80)], pedals: []).encoded()
        var corrections = ScoreCorrections()
        corrections.sections = [.init(start: 0, pins: .init(timeSignature: "3/4"))]
        let correctionsData = try corrections.encoded()
        let barsData = try StoredScoreBars(key: Data(repeating: 2, count: 32), bars: .empty).encoded()
        do {
            let old = try ModelContainer(for: Schema([StoreBeforeOptions.TranscriptionRecord.self]), configurations: ModelConfiguration(url: url))
            old.mainContext.insert(StoreBeforeOptions.TranscriptionRecord(id: id, eventsData: events, corrections: correctionsData, bars: barsData))
            try old.mainContext.save()
        }
        let audio = folder.appending(path: "Audio", directoryHint: .isDirectory)
        do {
            let container = try ModelContainer(for: TranscriptionRecord.self, configurations: ModelConfiguration(url: url))
            let library = try TranscriptionLibrary(modelContext: container.mainContext, audioDirectory: audio)
            let record = try XCTUnwrap(try container.mainContext.fetch(FetchDescriptor<TranscriptionRecord>()).first)
            XCTAssertEqual(record.id, id)
            XCTAssertNil(record.scoreOptions)
            XCTAssertNil(record.composer)
            XCTAssertEqual(ScoreOptions.decode(record.scoreOptions), ScoreOptions(), "every note, repeats folded")
            XCTAssertEqual(record.scoreCorrections, correctionsData, "corrections kept")
            XCTAssertEqual(try ScoreCorrections.decode(try XCTUnwrap(record.scoreCorrections)), corrections)
            XCTAssertEqual(record.scoreBars, barsData)
            try library.saveScoreOptions(ScoreOptions(notes: .easy), for: record)
            try library.rename(record, to: "  Rondo alla Turca ", composer: " W. A. Mozart ")
        }
        do {
            let container = try ModelContainer(for: TranscriptionRecord.self, configurations: ModelConfiguration(url: url))
            let library = try TranscriptionLibrary(modelContext: container.mainContext, audioDirectory: audio)
            let record = try XCTUnwrap(try container.mainContext.fetch(FetchDescriptor<TranscriptionRecord>()).first)
            XCTAssertEqual(ScoreOptions.decode(record.scoreOptions), ScoreOptions(notes: .easy))
            XCTAssertEqual(record.title, "Rondo alla Turca")
            XCTAssertEqual(record.composer, "W. A. Mozart")
            XCTAssertEqual(record.scoreCorrections, correctionsData)
            // Only the composer changes; an empty one clears it; an empty title is ignored.
            try library.rename(record, to: "Rondo alla Turca", composer: "Mozart")
            XCTAssertEqual(record.composer, "Mozart")
            try library.rename(record, to: "  ", composer: "")
            XCTAssertNil(record.composer)
            XCTAssertEqual(record.title, "Rondo alla Turca")
            try library.saveScoreOptions(ScoreOptions(foldRepeats: false), for: record)
            XCTAssertEqual(ScoreOptions.decode(record.scoreOptions), ScoreOptions(foldRepeats: false), "off is a choice, so it is stored")
            try library.saveScoreOptions(ScoreOptions(), for: record)
            XCTAssertNil(record.scoreOptions, "the default is stored as nothing")
        }
    }
}

final class RollBarsLibraryTests: XCTestCase {
    /// A store written before the score's bars were saved opens with them empty; they save and
    /// reopen; a deleted record takes them with it.
    @MainActor
    func testAnOlderStoreOpensAndKeepsWhatIsSaved() async throws {
        let folder = FileManager.default.temporaryDirectory.appending(path: "RollBarsStore-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let url = folder.appending(path: "default.store")
        let id = UUID()
        let events = try TranscriptionEvents(notes: [TranscribedNote(onset: 1, offset: 2, key: 60, velocity: 80)], pedals: [],
                                             noteEnd: .soundEnd).encoded()
        do {
            let old = try ModelContainer(for: Schema([StoreBeforeBars.TranscriptionRecord.self]), configurations: ModelConfiguration(url: url))
            old.mainContext.insert(StoreBeforeBars.TranscriptionRecord(id: id, eventsData: events))
            try old.mainContext.save()
        }

        let audio = folder.appending(path: "Audio", directoryHint: .isDirectory)
        let barsData = try StoredScoreBars(key: Data(repeating: 1, count: 32), bars: .empty).encoded()
        do {
            let container = try ModelContainer(for: TranscriptionRecord.self, configurations: ModelConfiguration(url: url))
            let library = try TranscriptionLibrary(modelContext: container.mainContext, audioDirectory: audio)
            let record = try XCTUnwrap(try container.mainContext.fetch(FetchDescriptor<TranscriptionRecord>()).first)
            XCTAssertEqual(record.id, id)
            XCTAssertEqual(record.eventsData, events)
            XCTAssertNil(record.scoreBars)
            XCTAssertNil(record.scorerBeats)
            try library.saveScoreBars(barsData, for: record)
        }
        do {
            let container = try ModelContainer(for: TranscriptionRecord.self, configurations: ModelConfiguration(url: url))
            let library = try TranscriptionLibrary(modelContext: container.mainContext, audioDirectory: audio)
            let record = try XCTUnwrap(try container.mainContext.fetch(FetchDescriptor<TranscriptionRecord>()).first)
            XCTAssertEqual(record.scoreBars, barsData)
            XCTAssertNil(record.scorerBeats)
            try library.delete(record)
            XCTAssertNoThrow(try library.saveScoreBars(barsData, for: record), "saving for a deleted record does nothing")
            XCTAssertTrue(try container.mainContext.fetch(FetchDescriptor<TranscriptionRecord>()).isEmpty)
        }
    }

    /// A record the v0.4.3 port saved, with its beat tracker output and bars: it opens with its
    /// corrections; the old bars never match (the roll scores again); saving the new bars clears
    /// the beat tracker output, which stays cleared after reopening.
    @MainActor
    func testARecordWithThePortsBeatsOpensAndSavingBarsClearsThem() async throws {
        let folder = FileManager.default.temporaryDirectory.appending(path: "RollBarsStore-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let url = folder.appending(path: "default.store")
        let id = UUID()
        let beatsData = Data((0..<300_000).map { UInt8(truncatingIfNeeded: $0 &* 31) })
        let events = try TranscriptionEvents(notes: [TranscribedNote(onset: 1, offset: 2, key: 60, velocity: 80)], pedals: []).encoded()
        var corrections = ScoreCorrections()
        corrections.sections = [.init(start: 0, pins: .init(timeSignature: "3/4"))]
        let correctionsData = try corrections.encoded()
        // Bars as the port saved them: its key prefix ("score-bars/1") over its own fingerprint.
        var portKey = SHA256()
        portKey.update(data: Data("score-bars/1".utf8))
        portKey.update(data: Data("PianoTranscriber score store 1; midi-to-score v0.4.3 port".utf8))
        portKey.update(data: Data(SHA256.hash(data: events)))
        let oldBars = try StoredScoreBars(key: Data(portKey.finalize()), bars: .empty).encoded()
        do {
            let old = try ModelContainer(for: Schema([StoreBeforeOptions.TranscriptionRecord.self]), configurations: ModelConfiguration(url: url))
            old.mainContext.insert(StoreBeforeOptions.TranscriptionRecord(id: id, eventsData: events, corrections: correctionsData,
                                                                         bars: oldBars, beats: beatsData))
            try old.mainContext.save()
        }

        let audio = folder.appending(path: "Audio", directoryHint: .isDirectory)
        let newBars = try StoredScoreBars(key: Data(repeating: 1, count: 32), bars: .empty).encoded()
        do {
            let container = try ModelContainer(for: TranscriptionRecord.self, configurations: ModelConfiguration(url: url))
            let library = try TranscriptionLibrary(modelContext: container.mainContext, audioDirectory: audio)
            let record = try XCTUnwrap(try container.mainContext.fetch(FetchDescriptor<TranscriptionRecord>()).first)
            XCTAssertEqual(record.id, id)
            XCTAssertEqual(record.scorerBeats, beatsData, "the port's beats are still there: the store opens unchanged")
            XCTAssertEqual(try ScoreCorrections.decode(try XCTUnwrap(record.scoreCorrections)), corrections)
            let opened = try await library.transcription(for: record)
            XCTAssertEqual(opened.notes.count, 1, "the piece opens")
            let key = ScoreStoreKey.bars(eventsData: record.eventsData, corrections: ScoreStoreKey.appliedCorrections(record.scoreCorrections))
            XCTAssertNil(StoredScoreBars.bars(from: record.scoreBars, key: key), "the port's bars never match")
            try library.saveScoreBars(newBars, for: record)
            XCTAssertEqual(record.scoreBars, newBars)
            XCTAssertNil(record.scorerBeats, "cleared with the new bars")
        }
        do {
            let container = try ModelContainer(for: TranscriptionRecord.self, configurations: ModelConfiguration(url: url))
            let record = try XCTUnwrap(try container.mainContext.fetch(FetchDescriptor<TranscriptionRecord>()).first)
            XCTAssertEqual(record.scoreBars, newBars)
            XCTAssertNil(record.scorerBeats)
            XCTAssertEqual(record.scoreCorrections, correctionsData)
        }
    }
}
