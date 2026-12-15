//
//  RollBarsMeasurementTests.swift
//  PianoTranscriberTests
//
//  Measurements behind the roll's bar lines (not a regression test): the bars with corrections,
//  what the shared scoring saves, what is saved and what drawing the bars costs. Runs only with
//  `TEST_RUNNER_PT_MEASURE_BARS=1`; library pieces are read from `TEST_RUNNER_PT_MEASURE_PIECES`
//  (a directory of `TranscriptionEvents` plists and `*.events.json` exports).
//

import SwiftUI
import XCTest
@testable import PianoTranscriber

private extension Duration {
    var seconds: Double { Double(components.seconds) + Double(components.attoseconds) / 1e18 }
}

final class RollBarsMeasurementTests: XCTestCase {
    private var enabled: Bool { ProcessInfo.processInfo.environment["PT_MEASURE_BARS"] == "1" }

    static func time(_ body: () throws -> Void) rethrows -> Double {
        let t = ContinuousClock.now
        try body()
        return (ContinuousClock.now - t).seconds
    }

    private func f(_ x: Double) -> String { String(format: "%.3f", x) }
    private func f1(_ x: Double) -> String { String(format: "%.1f", x) }
    private func kb(_ n: Int) -> String { String(format: "%.0fKB", Double(n) / 1024) }

    // MARK: - Shared scoring

    /// The library pieces as the app holds them: events bytes and the decoded transcription.
    private func libraryTranscriptions() throws -> [(name: String, transcription: Transcription, events: Data)] {
        guard let dir = ProcessInfo.processInfo.environment["PT_MEASURE_PIECES"] else { return [] }
        let files = try FileManager.default.contentsOfDirectory(atPath: dir)
            .filter { $0.hasSuffix(".plist") || $0.hasSuffix(".events.json") }.sorted()
        return try files.map { file in
            let raw = try Data(contentsOf: URL(filePath: dir).appending(path: file))
            let events: TranscriptionEvents
            if file.hasSuffix(".json") {
                struct Export: Decodable {
                    struct N: Decodable { var midi_note: Int; var midi_velocity: Int; var onset_sec: Double; var offset_sec: Double }
                    struct P: Decodable { var onset_sec: Double; var offset_sec: Double }
                    var input_mode: String
                    var notes: [N]
                    var pedals: [P]
                }
                let e = try JSONDecoder().decode(Export.self, from: raw)
                events = try TranscriptionEvents(
                    notes: e.notes.map { TranscribedNote(onset: $0.onset_sec, offset: $0.offset_sec, key: $0.midi_note, velocity: $0.midi_velocity) },
                    pedals: e.pedals.map { SustainPedalEvent(onset: $0.onset_sec, offset: $0.offset_sec) },
                    noteEnd: e.input_mode == "finger_release" ? .keyRelease : .soundEnd)
            } else {
                events = try TranscriptionEvents.decode(raw)
            }
            let data = file.hasSuffix(".json") ? try events.encoded() : raw
            let t = Transcription(audioFileUrl: URL(filePath: "/dev/null"), notes: events.notes, pedals: events.pedals, noteEnd: events.noteEnd)
            return (file.components(separatedBy: ".").first ?? file, t, data)
        }
    }

    /// On the library pieces (Hedwig's rolled chords among them): the bars are the printed
    /// measures with and without corrections, and what opening the sheet after the roll, coming
    /// back to the roll after a correction, or opening the sheet during the roll's scoring costs
    /// with the shared session.
    @MainActor
    func testMeasureSharedScoringOnLibraryPieces() async throws {
        try XCTSkipUnless(enabled, "set TEST_RUNNER_PT_MEASURE_BARS=1")
        var lines: [String] = []
        func log(_ s: String) { lines.append(s); print("SHARED " + s) }
        let pieces = try libraryTranscriptions()
        try XCTSkipIf(pieces.isEmpty, "no pieces")
        for (name, t, _) in pieces {
            let offsets = SheetMusicPipeline.noteOffsets(for: t.noteEnd)

            // Printed measures, without and with corrections.
            let engine = SheetMusicEngine(computeUnits: .cpuOnly)
            var started = ContinuousClock.now
            let plain = try await engine.sheet(for: t, noteOffsets: offsets, title: name, progress: { _ in })
            let cold = (ContinuousClock.now - started).seconds
            try RollBarsTests.checkBarsArePrintedMeasures(plain, "\(name) plain")
            let lines0 = plain.barLines
            var barStart = ScoreCorrections()
            if lines0.count > 4 {
                let between = (lines0[2] + lines0[3]) / 2
                barStart.addDownbeat(at: t.notes.map(\.onset).min { abs($0 - between) < abs($1 - between) }!)
            }
            var pinned = ScoreCorrections()
            pinned.sections = [.init(start: 0), .init(start: lines0[lines0.count / 2], pins: .init(timeSignature: "3/4"))]
            var halved = ScoreCorrections()
            halved.sections = [.init(start: 0, pins: .init(beatScale: 0.5))]
            var checked: [String] = []
            for (label, c) in [("bar start", barStart), ("pinned 3/4", pinned), ("beats /2", halved)] {
                do {
                    started = ContinuousClock.now
                    let sheet = try await engine.sheet(for: t, noteOffsets: offsets, title: name, corrections: c, progress: { _ in })
                    let seconds = (ContinuousClock.now - started).seconds
                    try RollBarsTests.checkBarsArePrintedMeasures(sheet, "\(name) \(label)")
                    checked.append("\(label) \(sheet.bars.bars.count) bars in \(f(seconds)) s")
                } catch SheetMusicError.infeasibleCorrections {
                    checked.append("\(label) infeasible (the sheet refuses it too)")
                }
            }
            let bars = plain.bars
            let rolls = plain.document.components(separatedBy: "<arpeggiate").count - 1
            log("\(name): \(t.notes.count) notes, measures \(bars.bars.first?.number ?? -1)...\(bars.bars.last?.number ?? -1) "
                + "(pickup: \(bars.bars.first?.isPickup == true)), rolled-chord marks \(rolls), cold \(f(cold)) s; printed measures hold: plain, "
                + checked.joined(separator: ", "))

            // Roll, then the sheet: the session's sheet.
            let session = SheetScoreSession(engine: SheetMusicEngine(computeUnits: .cpuOnly))
            session.subject = .init(transcription: t, noteOffsets: offsets)
            let rolled = try await session.sheet(title: name, corrections: ScoreCorrections())
            _ = await RollBarsSource.bars(of: rolled, key: Data())
            started = ContinuousClock.now
            _ = try await session.sheet(title: name, corrections: ScoreCorrections())
            let rollToSheet = (ContinuousClock.now - started).seconds

            // A correction in the sheet, then back to the roll.
            started = ContinuousClock.now
            _ = try await session.sheet(title: name, corrections: halved)
            let correction = (ContinuousClock.now - started).seconds
            started = ContinuousClock.now
            let held = try XCTUnwrap(session.finishedSheet(title: name, corrections: halved))
            _ = await RollBarsSource.bars(of: held, key: Data())
            let correctionToRoll = (ContinuousClock.now - started).seconds

            // The sheet opened 1 s into the roll's cold scoring: it joins.
            let coldSession = SheetScoreSession(engine: SheetMusicEngine(computeUnits: .cpuOnly))
            coldSession.subject = .init(transcription: t, noteOffsets: offsets)
            let rollJoin = Task { try await coldSession.sheet(title: name, corrections: ScoreCorrections()) }
            try await Task.sleep(for: .seconds(1))
            rollJoin.cancel()
            started = ContinuousClock.now
            _ = try await coldSession.sheet(title: name, corrections: ScoreCorrections())
            let midRoll = (ContinuousClock.now - started).seconds
            XCTAssertEqual(coldSession.scoringsStarted, 1, name)

            log("  roll -> sheet \(f(rollToSheet * 1000)) ms; sheet opened 1 s into the roll's cold scoring \(f(midRoll)) s; "
                + "correction (beats /2) \(f(correction)) s, then -> roll \(f(correctionToRoll * 1000)) ms")
        }
        let out = URL(filePath: ProcessInfo.processInfo.environment["PT_MEASURE_OUT"] ?? NSTemporaryDirectory()).appending(path: "roll-bars-shared.txt")
        try lines.joined(separator: "\n").write(to: out, atomically: true, encoding: .utf8)
    }

    // MARK: - Saving and drawing

    /// For each library piece: the size and encode/decode times of the saved bars, scoring time
    /// cold and for a correction; then the time to render a frame of each design while playing,
    /// with and without the bars.
    @MainActor
    func testMeasureStoreAndDrawCosts() async throws {
        try XCTSkipUnless(enabled, "set TEST_RUNNER_PT_MEASURE_BARS=1")
        var lines: [String] = []
        func log(_ s: String) { lines.append(s) }
        guard let dir = ProcessInfo.processInfo.environment["PT_MEASURE_PIECES"] else { throw XCTSkip("no pieces") }
        let files = try FileManager.default.contentsOfDirectory(atPath: dir).filter { $0.hasSuffix(".plist") }.sorted()
        for file in files {
            let eventsData = try Data(contentsOf: URL(filePath: dir).appending(path: file))
            let events = try TranscriptionEvents.decode(eventsData)
            let t = Transcription(audioFileUrl: URL(filePath: "/dev/null"), notes: events.notes, pedals: events.pedals, noteEnd: events.noteEnd)
            let offsets = SheetMusicPipeline.noteOffsets(for: t.noteEnd)
            _ = Self.time { _ = ScoreStoreKey.scorerFingerprint }
            var key = Data()
            let tKey = Self.time { key = ScoreStoreKey.bars(eventsData: eventsData, corrections: ScoreCorrections()) }

            let engine = SheetMusicEngine(computeUnits: .cpuOnly)
            var started = ContinuousClock.now
            let sheet = try await engine.sheet(for: t, noteOffsets: offsets, title: file, progress: { _ in })
            let tCold = (ContinuousClock.now - started).seconds
            var barsData = Data()
            let tBarsEncode = try Self.time { barsData = try StoredScoreBars(key: key, bars: sheet.bars).encoded() }
            let tBarsDecode = Self.time { _ = StoredScoreBars.bars(from: barsData, key: key) }
            var c = ScoreCorrections()
            c.sections = [.init(start: 0, pins: .init(beatScale: 0.5))]
            started = ContinuousClock.now
            _ = try await engine.sheet(for: t, noteOffsets: offsets, title: file, corrections: c, progress: { _ in })
            let tCorrection = (ContinuousClock.now - started).seconds
            log("\(file): notes \(t.notes.count), bars \(sheet.bars.bars.count); key \(f(tKey * 1000)) ms; bars blob \(kb(barsData.count)), encode \(f(tBarsEncode * 1000)) ms, decode+check \(f(tBarsDecode * 1000)) ms; bars cold \(f(tCold)) s, then a correction \(f(tCorrection)) s")

            // Drawing while playing.
            let playback = RollPlayback()
            try playback.load(t, on: MeasureSilentEngine(duration: t.notes.last.map { $0.offset + 1 } ?? 10))
            for (id, size) in [(RollDesignID.waterfall, CGSize(width: 1032, height: 1376)), (.editor, CGSize(width: 1376, height: 1032)),
                               (.waterfall, CGSize(width: 402, height: 874)), (.editor, CGSize(width: 874, height: 402))] {
                let design = id.makeDesign(playback: playback)
                var results: [String] = []
                for withBars in [false, true] {
                    var drawTotal = 0.0, frameTotal = 0.0
                    let frames = 240
                    for i in 0..<frames {
                        let position = 60 + Double(i) / 60
                        playback.seek(to: position)
                        let content = Canvas { context, canvasSize in
                            var frame = RollFrame(size: canvasSize, occupiedInsets: EdgeInsets(top: 60, leading: 0, bottom: 90, trailing: 0),
                                                  position: position, isPlaying: true, time: Double(i) / 60,
                                                  palette: RollPalette.resolve(.light), reduceMotion: true, labelSize: 11)
                            frame.bars = withBars ? sheet.bars : nil
                            let t0 = ContinuousClock.now
                            design.draw(in: &context, frame: frame)
                            drawTotal += (ContinuousClock.now - t0).seconds
                        }
                        .frame(width: size.width, height: size.height)
                        let t0 = ContinuousClock.now
                        let renderer = ImageRenderer(content: content)
                        _ = renderer.cgImage
                        frameTotal += (ContinuousClock.now - t0).seconds
                    }
                    results.append("\(withBars ? "with" : "without") bars: draw \(f(drawTotal / Double(frames) * 1000)) ms, render \(f(frameTotal / Double(frames) * 1000)) ms")
                }
                log("  \(id.rawValue) \(Int(size.width))x\(Int(size.height)): " + results.joined(separator: "; "))
            }
        }
        let out = URL(filePath: ProcessInfo.processInfo.environment["PT_MEASURE_OUT"] ?? NSTemporaryDirectory()).appending(path: "roll-bars-store-draw.txt")
        try lines.joined(separator: "\n").write(to: out, atomically: true, encoding: .utf8)
    }
}

@MainActor
private final class MeasureSilentEngine: PlaybackEngine {
    weak var transport: PlaybackTransport?
    var isPlaying = false
    var originalAudioDuration: Double
    var playbackPosition: TimeInterval = 0
    var outputLatency: TimeInterval = 0
    init(duration: Double) { originalAudioDuration = duration }
    func stage(_ transcription: Transcription) throws {}
    func play() throws { isPlaying = true }
    func pause() { isPlaying = false }
    func setPlaybackTime(_ time: TimeInterval) { playbackPosition = time }
}
