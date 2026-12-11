//
//  RollBarsTests.swift
//  PianoTranscriberTests
//
//  The printed bars the piano roll draws (`ScoreBars`), what is saved of them and of the beat
//  tracker (`ScoreStore`), and how the roll gets them (`RollBarsSource`).
//

import SwiftData
import XCTest
@testable import PianoTranscriber

private func barsFixtureInput(_ name: String) throws -> ScorerInput {
    guard let url = Bundle(for: RollBarsTests.self).url(forResource: "input", withExtension: "json",
                                                         subdirectory: "Fixtures/SheetMusic/\(name)") else {
        throw XCTSkip("Fixtures/SheetMusic/\(name) is not in the test bundle")
    }
    struct Input: Decodable {
        struct Note: Decodable { var id: String; var onset: Double; var offset: Double; var pitch: Int; var velocity: Int }
        struct Pedal: Decodable { var onset: Double; var offset: Double }
        var notes: [Note]
        var pedals: [Pedal]
        var input_mode: String
    }
    let input = try JSONDecoder().decode(Input.self, from: Data(contentsOf: url))
    return ScorerInput(notes: input.notes.map { ScorerNote(id: $0.id, onset: $0.onset, offset: $0.offset, pitch: $0.pitch, velocity: $0.velocity) },
                       pedals: input.pedals.map { ScorerPedal(onset: $0.onset, offset: $0.offset) },
                       offsets: input.input_mode == "finger_release" ? .keyRelease : .sustainExtended)
}

/// The fixture as an app transcription (its `noteEnd` matching the fixture's input mode), and the
/// events bytes a record would hold for it.
private func barsFixtureTranscription(_ name: String) throws -> (Transcription, Data) {
    let input = try barsFixtureInput(name)
    let notes = input.notes.map { TranscribedNote(onset: $0.onset, offset: $0.offset, key: $0.pitch, velocity: $0.velocity) }
    let pedals = input.pedals.map { SustainPedalEvent(onset: $0.onset, offset: $0.offset) }
    let noteEnd: NoteEnd = input.offsets == .keyRelease ? .keyRelease : .soundEnd
    let transcription = Transcription(audioFileUrl: URL(filePath: "/dev/null"), notes: notes, pedals: pedals, noteEnd: noteEnd)
    let events = try TranscriptionEvents(notes: transcription.notes, pedals: transcription.pedals, noteEnd: noteEnd).encoded()
    return (transcription, events)
}

final class RollBarsTests: XCTestCase {
    static let fixtures = ["fixture", "waltz_3_4", "jig_6_8", "etude_4_4", "modulation_4_4", "pickup_4_4", "lead_in_4_4",
                           "sections_4_4", "waltz_3_4_fr", "etude_4_4_fr", "modulation_4_4_fr", "fixture_fr"]

    // MARK: - Bars are the printed measures

    /// Every printed measure is one bar with the sheet's number (a pickup is measure 0), measure m
    /// starts at the grid's bar line m - 1 (where the sheet's Adjust mode puts it), each bar has
    /// the time signature the document prints, and every grid beat in the bars belongs to exactly one.
    /// Under v0.4.3 the document is drawn from `sheet.drawn` (rolled chords snapped onto one onset).
    static func checkBarsArePrintedMeasures(_ sheet: ScoredSheet, _ label: String) throws {
        // The result as the document draws it (rolled chords snapped) and the writer's own layout of it.
        let result = sheet.drawn
        let bars = ScoreBars(sheet: sheet)
        let layout = MusicXMLWriter.printedRecords(sheet.result).layout
        XCTAssertEqual(result.grid.beatsSec, sheet.result.grid.beatsSec, "\(label): drawing keeps the grid")
        XCTAssertTrue(bars.isWellFormed, label)
        XCTAssertEqual(bars.bars.map(\.number), Array(layout.firstMeasure...layout.lastMeasure), label)
        // The document's measure numbers.
        let printed = sheet.document.components(separatedBy: "<measure number=\"").dropFirst()
            .compactMap { Int($0.prefix { $0.isNumber }) }
        XCTAssertEqual(Array(Set(printed)).sorted(), bars.bars.map(\.number), "\(label): the sheet's printed numbers")
        let downbeats = result.grid.downbeatsSec
        for bar in bars.bars where bar.number >= 1 && bar.number <= downbeats.count {
            XCTAssertEqual(bar.start, downbeats[bar.number - 1], accuracy: 1e-6, "\(label): measure \(bar.number)")
        }
        for bar in bars.bars {
            let ts = try XCTUnwrap(layout.timeSignatures[bar.number])
            XCTAssertEqual([bar.numerator, bar.denominator], [ts.numerator, ts.denominator], "\(label): measure \(bar.number)")
        }
        let first = try XCTUnwrap(bars.bars.first), last = try XCTUnwrap(bars.bars.last)
        // Every beat drawn is a grid beat (none extrapolated).
        for bar in bars.bars {
            for beat in bar.beats {
                XCTAssertTrue(result.grid.beatsSec.contains { abs($0 - beat) < 1e-9 }, "\(label): beat \(beat) of measure \(bar.number) is a grid beat")
            }
        }
        for beat in result.grid.beatsSec where beat >= first.start + 1e-6 && beat < last.end - 1e-6 {
            let holders = bars.bars.filter { $0.beats.contains { abs($0 - beat) < 1e-6 } }
            XCTAssertEqual(holders.count, 1, "\(label): grid beat \(beat)")
            XCTAssertTrue(holders.first?.contains(beat) ?? false, "\(label): grid beat \(beat) in its bar")
        }
    }

    func testBarsAreThePrintedMeasuresOnEveryFixture() async throws {
        let engine = SheetMusicEngine(computeUnits: .cpuOnly)
        for name in Self.fixtures {
            let (transcription, _) = try barsFixtureTranscription(name)
            let sheet = try await engine.sheet(for: transcription, noteOffsets: SheetMusicPipeline.noteOffsets(for: transcription.noteEnd),
                                               title: name, progress: { _ in })
            try Self.checkBarsArePrintedMeasures(sheet, name)
            let bars = ScoreBars(sheet: sheet)
            switch name {
            case "pickup_4_4":
                XCTAssertEqual(bars.bars.first?.number, 0, "a pickup is measure 0")
                XCTAssertEqual(bars.bars.first?.end, sheet.result.grid.downbeatsSec.first, "up to the first bar line")
                XCTAssertGreaterThan(bars.bars.first?.beats.count ?? 0, 0)
            case "lead_in_4_4":
                // Pass 1's lead shift moves the opening: the bars follow the shifted grid.
                XCTAssertEqual(bars.bars.first(where: { $0.number == 1 })?.start, sheet.result.grid.downbeatsSec.first)
            case "jig_6_8":
                XCTAssertTrue(bars.bars.filter { !$0.isPickup }.allSatisfy { $0.timeSignatureLabel == "6/8" || $0 == bars.bars.last })
            default: break
            }
        }
    }

    /// Corrections move the bars, and the corrected bars are the corrected sheet's printed measures:
    /// a bar start between bar lines, a pinned time signature from the middle, and halved beats.
    func testCorrectionsChangeTheBarsAsTheyChangeTheSheet() async throws {
        let engine = SheetMusicEngine(computeUnits: .cpuOnly)
        let (transcription, _) = try barsFixtureTranscription("etude_4_4")
        let offsets = SheetMusicPipeline.noteOffsets(for: transcription.noteEnd)
        let plain = try await engine.sheet(for: transcription, noteOffsets: offsets, title: "Etude", progress: { _ in })
        let plainBars = ScoreBars(sheet: plain)
        let lines = plain.result.grid.downbeatsSec
        XCTAssertGreaterThan(lines.count, 6)

        var barStart = ScoreCorrections()
        let between = (lines[2] + lines[3]) / 2
        barStart.addDownbeat(at: transcription.notes.map(\.onset).min { abs($0 - between) < abs($1 - between) }!)
        var pinned = ScoreCorrections()
        pinned.sections = [.init(start: 0), .init(start: lines[lines.count / 2], pins: .init(timeSignature: "3/4"))]
        var halved = ScoreCorrections()
        halved.sections = [.init(start: 0, pins: .init(beatScale: 0.5))]

        for (label, corrections) in [("bar start", barStart), ("pinned 3/4", pinned), ("beats ÷2", halved)] {
            let sheet = try await engine.sheet(for: transcription, noteOffsets: offsets, title: "Etude", corrections: corrections,
                                               progress: { _ in })
            try Self.checkBarsArePrintedMeasures(sheet, label)
            let bars = ScoreBars(sheet: sheet)
            XCTAssertNotEqual(bars, plainBars, "\(label) moves the bars")
            // The roll's request gives exactly these bars.
            let outcome = try await engine.scoredSheet(for: transcription, noteOffsets: offsets, title: "Etude", corrections: corrections,
                                                       storedBeats: nil, storedKey: nil, beatsKey: Data())
            XCTAssertEqual(ScoreBars(sheet: outcome.sheet), bars, label)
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

    /// Keys follow what the stored data depends on: the events bytes (notes, pedals and what
    /// their offsets mean) for both, and the applied corrections for the bars only.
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
        XCTAssertNotEqual(ScoreStoreKey.beats(eventsData: sustain), ScoreStoreKey.beats(eventsData: release))
        XCTAssertNotEqual(ScoreStoreKey.beats(eventsData: sustain), ScoreStoreKey.bars(eventsData: sustain, corrections: none))
        XCTAssertEqual(ScoreStoreKey.scorerFingerprint.count, 32)

        // Corrections the sheet cannot read count as none, as the sheet scores them.
        XCTAssertEqual(ScoreStoreKey.appliedCorrections(Data("not json".utf8)), none)
        var newer = try JSONSerialization.jsonObject(with: try pinned.encoded()) as! [String: Any]
        newer["version"] = ScoreCorrections.currentVersion + 1
        XCTAssertEqual(ScoreStoreKey.appliedCorrections(try JSONSerialization.data(withJSONObject: newer)), none)
        XCTAssertEqual(ScoreStoreKey.appliedCorrections(try pinned.encoded()), pinned)
        XCTAssertEqual(ScoreStoreKey.appliedCorrections(nil), none)
    }

    // MARK: - Stored beat tracker output

    /// Scoring from the stored beat tracker output gives the same document, byte for byte, and
    /// the same bars as scoring from scratch, for sustain-extended and key-release transcriptions.
    func testStoredBeatsGiveTheSameSheetAsScoringFromScratch() async throws {
        for name in ["waltz_3_4", "waltz_3_4_fr", "pickup_4_4"] {
            let (transcription, events) = try barsFixtureTranscription(name)
            let offsets = SheetMusicPipeline.noteOffsets(for: transcription.noteEnd)
            let key = ScoreStoreKey.beats(eventsData: events)
            var corrections = ScoreCorrections()
            corrections.sections = [.init(start: 0, pins: .init(beatScale: 2))]

            let fresh = SheetMusicEngine(computeUnits: .cpuOnly)
            let first = try await fresh.scoredSheet(for: transcription, noteOffsets: offsets, title: name, corrections: ScoreCorrections(),
                                                    storedBeats: nil, storedKey: nil, beatsKey: key)
            XCTAssertFalse(first.restoredBeats)
            let toStore = StoredScorerBeats(key: key, beats: try XCTUnwrap(first.beatsToStore, "\(name): computed beats are handed back for storing"))
            let freshSheet = try await fresh.sheet(for: transcription, noteOffsets: offsets, title: name, progress: { _ in })
            let freshCorrected = try await fresh.sheet(for: transcription, noteOffsets: offsets, title: name, corrections: corrections,
                                                       progress: { _ in })

            let data = try toStore.encoded()
            let stored = try XCTUnwrap(StoredScorerBeats.decode(data, key: key), name)
            XCTAssertEqual(stored, toStore)
            // A second launch: a new engine, a new `Transcription` value of the same events.
            let reloaded = Transcription(audioFileUrl: transcription.audioFileUrl, notes: transcription.notes,
                                         pedals: transcription.pedals, noteEnd: transcription.noteEnd)
            let restoring = SheetMusicEngine(computeUnits: .cpuOnly)
            let second = try await restoring.scoredSheet(for: reloaded, noteOffsets: offsets, title: name, corrections: ScoreCorrections(),
                                                         storedBeats: stored, storedKey: stored.key, beatsKey: key)
            XCTAssertTrue(second.restoredBeats, name)
            XCTAssertNil(second.beatsToStore, "\(name): nothing new to store")
            XCTAssertEqual(ScoreBars(sheet: second.sheet), ScoreBars(sheet: first.sheet), name)
            XCTAssertEqual(second.sheet.document, first.sheet.document, "\(name): byte-identical from the stored beats")
            let restoredSheet = try await restoring.sheet(for: reloaded, noteOffsets: offsets, title: name, progress: { _ in })
            let timings = await restoring.lastTimings
            XCTAssertEqual(timings?.reusedBeats, true, "\(name): the beat tracker did not run")
            XCTAssertEqual(restoredSheet.document, freshSheet.document, "\(name): byte-identical")
            let restoredCorrected = try await restoring.sheet(for: reloaded, noteOffsets: offsets, title: name, corrections: corrections,
                                                              progress: { _ in })
            XCTAssertEqual(restoredCorrected.document, freshCorrected.document, "\(name): byte-identical after a correction")
        }
    }

    func testStoredBeatsAreRefusedUnlessTheyMatch() async throws {
        let (transcription, events) = try barsFixtureTranscription("waltz_3_4")
        let offsets = SheetMusicPipeline.noteOffsets(for: transcription.noteEnd)
        let key = ScoreStoreKey.beats(eventsData: events)
        let engine = SheetMusicEngine(computeUnits: .cpuOnly)
        let outcome = try await engine.scoredSheet(for: transcription, noteOffsets: offsets, title: "W", corrections: ScoreCorrections(),
                                                   storedBeats: nil, storedKey: nil, beatsKey: key)
        let stored = StoredScorerBeats(key: key, beats: try XCTUnwrap(outcome.beatsToStore))
        let data = try stored.encoded()
        XCTAssertNil(StoredScorerBeats.decode(data, key: ScoreStoreKey.beats(eventsData: Data([1, 2, 3]))), "another key")
        var damaged = stored
        damaged.arrays[2][17] ^= 0xFF
        XCTAssertNil(StoredScorerBeats.decode(try damaged.encoded(), key: key), "a changed byte")
        var short = stored
        short.arrays[0].removeLast(4)
        XCTAssertNil(StoredScorerBeats.decode(try short.encoded(), key: key), "a wrong length")
        var newer = stored
        newer.formatVersion += 1
        XCTAssertNil(StoredScorerBeats.decode(try newer.encoded(), key: key), "a newer format")
        var huge = stored
        huge.frames = Int.max
        XCTAssertNil(StoredScorerBeats.decode(try huge.encoded(), key: key), "absurd sizes are refused, without overflow")

        // Restoring for other notes (a key collision would need this) is refused too, also for
        // notes that trim alike (one velocity changed).
        let (other, _) = try barsFixtureTranscription("etude_4_4")
        let fresh = SheetMusicEngine(computeUnits: .cpuOnly)
        let restored = await fresh.restoreBeats(stored, key: key, for: other, noteOffsets: offsets)
        XCTAssertFalse(restored)
        var notes = transcription.notes
        notes[notes.count / 2].velocity = notes[notes.count / 2].velocity == 1 ? 2 : 1
        let louder = Transcription(audioFileUrl: transcription.audioFileUrl, notes: notes, pedals: transcription.pedals,
                                   noteEnd: transcription.noteEnd)
        let restoredLouder = await fresh.restoreBeats(stored, key: key, for: louder, noteOffsets: offsets)
        XCTAssertFalse(restoredLouder)
        let restoredSame = await fresh.restoreBeats(stored, key: key, for: transcription, noteOffsets: offsets)
        XCTAssertTrue(restoredSame)
        let wrongKey = await fresh.restoreBeats(stored, key: Data(), for: transcription, noteOffsets: offsets)
        XCTAssertFalse(wrongKey)
    }

    // MARK: - The shared scoring and the roll's source

    @MainActor
    final class Saved {
        var bars: [Data] = []
        var beats: [Data] = []
        var beatsLoads = 0
    }

    /// A session for the fixture whose saved beats live in `saved`.
    @MainActor
    private func session(_ transcription: Transcription, events: Data, saved: Saved,
                         engine: SheetMusicEngine = SheetMusicEngine(computeUnits: .cpuOnly)) -> SheetScoreSession {
        let session = SheetScoreSession(engine: engine)
        let latest = { @MainActor in saved.beats.last }
        session.subject = SheetScoreSession.Subject(
            transcription: transcription, noteOffsets: SheetMusicPipeline.noteOffsets(for: transcription.noteEnd), eventsData: events,
            loadBeats: { @Sendable in
                await MainActor.run { saved.beatsLoads += 1 }
                return await latest()
            },
            saveBeats: { saved.beats.append($0); return true })
        return session
    }

    @MainActor
    func testSourceScoresOnceThenUsesWhatWasSaved() async throws {
        let (transcription, events) = try barsFixtureTranscription("pickup_4_4")
        let saved = Saved()
        let source = RollBarsSource()
        let scores = session(transcription, events: events, saved: saved)
        var request = RollBarsSource.Request(title: "Pickup", eventsData: events, corrections: nil, storedBars: nil)
        await source.update(request, session: scores) { saved.bars.append($0) }
        let bars = try XCTUnwrap(source.bars)
        XCTAssertEqual(bars.bars.first?.number, 0)
        XCTAssertEqual(saved.bars.count, 1)
        XCTAssertEqual(saved.beats.count, 1)
        let key = ScoreStoreKey.bars(eventsData: events, corrections: ScoreCorrections())
        XCTAssertEqual(StoredScoreBars.bars(from: saved.bars[0], key: key), bars)

        // Reopened (a new source, session and engine): the saved bars, without scoring.
        let idle = SheetMusicEngine(computeUnits: .cpuOnly)
        let reopened = RollBarsSource()
        let reopenedScores = session(transcription, events: events, saved: saved, engine: idle)
        request.storedBars = saved.bars[0]
        await reopened.update(request, session: reopenedScores) { saved.bars.append($0) }
        XCTAssertEqual(reopened.bars, bars)
        let idleTimings = await idle.lastTimings
        XCTAssertNil(idleTimings, "nothing was scored")

        // A correction: the saved bars are stale, so they are not shown; the new ones are scored
        // from the saved beat tracker output and saved.
        var corrections = ScoreCorrections()
        corrections.sections = [.init(start: 0, pins: .init(beatScale: 0.5))]
        request.corrections = try corrections.encoded()
        await reopened.update(request, session: reopenedScores) { saved.bars.append($0) }
        let corrected = try XCTUnwrap(reopened.bars)
        XCTAssertNotEqual(corrected, bars)
        let timings = await idle.lastTimings
        XCTAssertEqual(timings?.reusedBeats, true, "the saved beat tracker output was used")
        XCTAssertEqual(saved.beats.count, 1, "and not saved again")
        XCTAssertEqual(StoredScoreBars.bars(from: saved.bars.last,
                                            key: ScoreStoreKey.bars(eventsData: events, corrections: corrections)), corrected)
    }

    @MainActor
    func testSourceHidesStaleBarsAndStopsWhenCancelled() async throws {
        let (transcription, events) = try barsFixtureTranscription("waltz_3_4")
        let saved = Saved()
        let source = RollBarsSource()
        let scores = session(transcription, events: events, saved: saved)
        source.coldStartDelay = .zero
        var request = RollBarsSource.Request(title: "Waltz", eventsData: events, corrections: nil, storedBars: nil)
        await source.update(request, session: scores) { saved.bars.append($0) }
        XCTAssertNotNil(source.bars)

        var corrections = ScoreCorrections()
        corrections.sections = [.init(start: 0, pins: .init(timeSignature: "4/4"))]
        request.corrections = try corrections.encoded()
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

    /// Options other than the default are part of the bars' key; the default adds nothing, so
    /// bars saved before options existed keep their key.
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
        let (transcription, events) = try barsFixtureTranscription("etude_4_4")
        let saved = Saved()
        let scores = session(transcription, events: events, saved: saved)
        let source = RollBarsSource()
        source.coldStartDelay = .zero
        var request = RollBarsSource.Request(title: "Etude", options: ScoreOptions(notes: .easy), eventsData: events,
                                             corrections: nil, storedBars: nil)
        await source.update(request, session: scores) { saved.bars.append($0) }
        let sheet = try await scores.sheet(title: "Etude", corrections: ScoreCorrections())
        let easy = try await scores.rendition(of: sheet, .init(notes: .easy, title: "Etude", composer: ""))
        XCTAssertEqual(source.bars, ScoreBars(rendition: easy))
        let easyKey = ScoreStoreKey.bars(eventsData: events, corrections: ScoreCorrections(), options: ScoreOptions(notes: .easy))
        XCTAssertEqual(StoredScoreBars.bars(from: saved.bars.last, key: easyKey), source.bars, "saved under the option's key")
        XCTAssertNil(StoredScoreBars.bars(from: saved.bars.last, key: ScoreStoreKey.bars(eventsData: events, corrections: ScoreCorrections())))

        // Back to every note: the easy bars are hidden at once, then the sheet's own are shown.
        request.options = ScoreOptions()
        let task = Task { await source.update(request, session: scores) { saved.bars.append($0) } }
        await Task.yield()
        XCTAssertNil(source.bars, "bars for another option are hidden before anything is awaited")
        await task.value
        XCTAssertEqual(source.bars, ScoreBars(sheet: sheet))
        XCTAssertEqual(scores.scoringsStarted, 1, "one scoring for both")

        // The easy bars saved are used again without writing.
        request.options = ScoreOptions(notes: .easy)
        request.storedBars = try XCTUnwrap(saved.bars.first)
        await source.update(request, session: scores) { saved.bars.append($0) }
        XCTAssertEqual(source.bars, ScoreBars(rendition: easy))
    }

    /// The roll scores; the sheet, opened while that scoring runs (the roll stops waiting when it
    /// is covered), joins it; opened after, it takes the sheet scored. One scoring either way, and
    /// the roll's bars are that sheet's printed measures.
    @MainActor
    func testRollThenSheetScoresOnce() async throws {
        let (transcription, events) = try barsFixtureTranscription("waltz_3_4")
        let saved = Saved()
        let scores = session(transcription, events: events, saved: saved)
        let source = RollBarsSource()
        source.coldStartDelay = .zero
        let request = RollBarsSource.Request(title: "Waltz", eventsData: events, corrections: nil, storedBars: nil)
        let roll = Task { await source.update(request, session: scores) { saved.bars.append($0) } }
        try await Task.sleep(for: .milliseconds(100))
        XCTAssertEqual(scores.scoringsStarted, 1)
        // The sheet is pushed over the roll: the roll stops waiting at once, the sheet joins.
        let opened = Task { try await scores.sheet(title: "Waltz", corrections: ScoreCorrections()) }
        roll.cancel()
        await roll.value
        XCTAssertTrue(scores.isScoring(title: "Waltz", corrections: ScoreCorrections()),
                      "the cancelled roll returned while the scoring goes on")
        XCTAssertNil(source.bars)
        let sheet = try await opened.value
        XCTAssertEqual(scores.scoringsStarted, 1, "the sheet joined the roll's scoring")
        let again = try await scores.sheet(title: "Waltz", corrections: ScoreCorrections())
        XCTAssertEqual(again.document, sheet.document)
        XCTAssertEqual(scores.scoringsStarted, 1, "and the sheet opened again takes it")
        // Back on the roll: its bars are the sheet's, without scoring.
        await source.update(request, session: scores) { saved.bars.append($0) }
        XCTAssertEqual(source.bars, ScoreBars(sheet: sheet))
        XCTAssertEqual(scores.scoringsStarted, 1)
        XCTAssertEqual(saved.beats.count, 1, "the beat tracker output is saved once")
    }

    /// A correction scored (and saved) in the sheet is what the roll shows on coming back,
    /// without scoring; a roll request that failed before is answered by the sheet's score.
    @MainActor
    func testCorrectionInTheSheetGivesTheRollItsBars() async throws {
        let (transcription, events) = try barsFixtureTranscription("etude_4_4")
        let saved = Saved()
        let scores = session(transcription, events: events, saved: saved)
        let plain = try await scores.sheet(title: "Etude", corrections: ScoreCorrections())
        var corrections = ScoreCorrections()
        corrections.sections = [.init(start: 0, pins: .init(beatScale: 0.5))]
        let corrected = try await scores.sheet(title: "Etude", corrections: corrections)
        XCTAssertEqual(scores.scoringsStarted, 2)
        XCTAssertNotEqual(corrected.document, plain.document)

        let source = RollBarsSource()
        source.coldStartDelay = .zero
        let request = RollBarsSource.Request(title: "Etude", eventsData: events, corrections: try corrections.encoded(), storedBars: nil)
        await source.update(request, session: scores) { saved.bars.append($0) }
        XCTAssertEqual(source.bars, ScoreBars(sheet: corrected))
        XCTAssertEqual(scores.scoringsStarted, 2, "the roll took the sheet's score")
        XCTAssertEqual(StoredScoreBars.bars(from: saved.bars.last,
                                            key: ScoreStoreKey.bars(eventsData: events, corrections: corrections)), source.bars)
        // The sheet before the correction is still held (a correction whose save failed leaves it current).
        XCTAssertNotNil(scores.finishedSheet(title: "Etude", corrections: ScoreCorrections()))
        // Another title is another document.
        XCTAssertNil(scores.finishedSheet(title: "Renamed", corrections: corrections))
    }

    /// Of two callers waiting for one scoring, one cancelled leaves the other its sheet; scoring
    /// nobody waits for is cancelled when other scoring starts, and asking for it again scores
    /// it afresh rather than joining the cancelled task.
    @MainActor
    func testCancellingOneCallerAndRestartingAfterCancellation() async throws {
        let (transcription, events) = try barsFixtureTranscription("etude_4_4")
        let saved = Saved()
        let scores = session(transcription, events: events, saved: saved)
        let first = Task { try await scores.sheet(title: "Etude", corrections: ScoreCorrections(), priority: .utility) }
        let second = Task { try await scores.sheet(title: "Etude", corrections: ScoreCorrections()) }
        try await Task.sleep(for: .milliseconds(100))
        first.cancel()
        let sheet = try await second.value
        XCTAssertFalse(sheet.document.isEmpty)
        XCTAssertEqual(scores.scoringsStarted, 1)

        var pinned = ScoreCorrections()
        pinned.sections = [.init(start: 0, pins: .init(timeSignature: "3/4"))]
        let abandoned = Task { try await scores.sheet(title: "Etude", corrections: pinned) }
        try await Task.sleep(for: .milliseconds(50))
        abandoned.cancel()
        _ = try? await abandoned.value
        // Other corrections start: the abandoned scoring is cancelled and left.
        var halved = ScoreCorrections()
        halved.sections = [.init(start: 0, pins: .init(beatScale: 0.5))]
        _ = try await scores.sheet(title: "Etude", corrections: halved)
        let started = scores.scoringsStarted
        let again = try await scores.sheet(title: "Etude", corrections: pinned)
        XCTAssertFalse(again.document.isEmpty, "asked again, it is scored afresh")
        XCTAssertGreaterThanOrEqual(scores.scoringsStarted, started)
        XCTAssertEqual(saved.beats.count, 1)
    }
}

// MARK: - The library

/// The record as stored before the score's bars and beat tracker output were saved with it.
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

/// The record as stored before sheet music options and the composer existed.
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

        init(id: UUID, eventsData: Data, corrections: Data, bars: Data) {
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
            XCTAssertEqual(ScoreOptions.decode(record.scoreOptions), ScoreOptions(), "every note")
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
            try library.saveScoreOptions(ScoreOptions(), for: record)
            XCTAssertNil(record.scoreOptions, "the default is stored as nothing")
        }
    }
}

final class RollBarsLibraryTests: XCTestCase {
    /// A store written before the new properties opens with them empty; they save and reopen; a
    /// deleted record takes them with it.
    @MainActor
    func testAnOlderStoreOpensAndKeepsWhatIsSaved() async throws {
        let folder = FileManager.default.temporaryDirectory.appending(path: "RollBarsStore-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let url = folder.appending(path: "default.store")
        let id = UUID()
        let beatsData = Data((0..<300_000).map { UInt8(truncatingIfNeeded: $0 &* 31) })
        /// Files beside the store holding exactly `beatsData`.
        func blobFiles() -> [URL] {
            (FileManager.default.enumerator(at: folder, includingPropertiesForKeys: nil)?.compactMap { $0 as? URL } ?? [])
                .filter { (try? Data(contentsOf: $0)) == beatsData }
        }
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
            try library.saveScorerBeats(beatsData, for: record)
        }
        do {
            let container = try ModelContainer(for: TranscriptionRecord.self, configurations: ModelConfiguration(url: url))
            let library = try TranscriptionLibrary(modelContext: container.mainContext, audioDirectory: audio)
            let record = try XCTUnwrap(try container.mainContext.fetch(FetchDescriptor<TranscriptionRecord>()).first)
            XCTAssertEqual(record.scoreBars, barsData)
            XCTAssertEqual(record.scorerBeats, beatsData)
            XCTAssertFalse(blobFiles().isEmpty, "the large blob is stored beside the store")
            // Read off the main actor, in a context of its own.
            let load = library.scorerBeatsLoader(for: record)
            let offMain = await Task.detached { await load() }.value
            XCTAssertEqual(offMain, beatsData)
            try library.delete(record)
            let afterDelete = await Task.detached { await load() }.value
            XCTAssertNil(afterDelete, "a deleted record reads as nothing")
            XCTAssertNoThrow(try library.saveScoreBars(barsData, for: record), "saving for a deleted record does nothing")
            XCTAssertTrue(try container.mainContext.fetch(FetchDescriptor<TranscriptionRecord>()).isEmpty)
        }
        XCTAssertTrue(blobFiles().isEmpty, "the external blob went with the record")
    }
}
