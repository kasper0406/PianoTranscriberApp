//
//  RollBarsMeasurementTests.swift
//  PianoTranscriberTests
//
//  Measurements behind the roll's bar lines (not a regression test): what the beat grid of the
//  printed score depends on, what each scorer stage costs, and how large each candidate for saving
//  is. Runs only with `TEST_RUNNER_PT_MEASURE_BARS=1`; library pieces are read from
//  `TEST_RUNNER_PT_MEASURE_PIECES` (a directory of `TranscriptionEvents` plists).
//

import SwiftUI
import XCTest
import Darwin
@testable import PianoTranscriber

/// Times and counts the networks' calls and output sizes.
private final class MeasuringRunner: ScoreModelRunner, @unchecked Sendable {
    let base: ScoreModelRunner
    var seconds: [String: Double] = [:]
    var outputFloats: [String: Int] = [:]
    var calls: [String: Int] = [:]
    init(_ base: ScoreModelRunner) { self.base = base }

    private func time<T>(_ kind: String, floats: (T) -> Int, _ run: () throws -> T) rethrows -> T {
        let t0 = ContinuousClock.now
        let out = try run()
        seconds[kind, default: 0] += (ContinuousClock.now - t0).seconds
        outputFloats[kind, default: 0] += floats(out)
        calls[kind, default: 0] += 1
        return out
    }

    func beatTracker(x: [Float], mask: [Float], globalX: [Float], globalMask: [Float]) throws -> BeatTrackerWindowOutputs {
        try time("m1", floats: { o in o.eventLogits.count + o.groupingLogits.count + o.ibiLogits.count + o.phaseSC.count
            + o.subbeatLogits.count + o.subframe.count + o.tsChangeLogits.count + o.writtenTSLogits.count }) {
            try base.beatTracker(x: x, mask: mask, globalX: globalX, globalMask: globalMask)
        }
    }
    func beatMetre(x: [Float], mask: [Float]) throws -> BeatMetreWindowOutputs {
        try time("bm", floats: { o in o.downbeatLogits.count + o.groupingLogits.count + o.writtenTSLogits.count + o.octaveLogits.count }) {
            try base.beatMetre(x: x, mask: mask)
        }
    }
    func noteRefinerPass1(x: [Float], mask: [Float]) throws -> NoteRefinerPass1Outputs {
        try time("p1", floats: { o in o.onsetLogits.count + o.scaleLogits.count + o.staffLogits.count }) {
            try base.noteRefinerPass1(x: x, mask: mask)
        }
    }
    func noteRefinerPass2(x: [Float], mask: [Float]) throws -> NoteRefinerPass2Outputs {
        try time("p2", floats: { o in o.durationLogQ.count + o.durationLogits.count + o.spellingLogits.count + o.voiceLogits.count }) {
            try base.noteRefinerPass2(x: x, mask: mask)
        }
    }
}

/// Samples the process footprint every 2 ms while a stage runs.
private final class FootprintSampler: @unchecked Sendable {
    private let lock = NSLock()
    private var peak: UInt64 = 0
    private var running = true

    static func footprint() -> UInt64 {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
        }
        return kr == KERN_SUCCESS ? info.phys_footprint : 0
    }

    /// Peak footprint above the footprint at the start, in MB, and the result.
    static func measure<T>(_ body: () throws -> T) rethrows -> (T, Double) {
        let sampler = FootprintSampler()
        let start = footprint()
        sampler.peak = start
        let thread = Thread {
            while true {
                sampler.lock.lock()
                let go = sampler.running
                let f = footprint()
                if f > sampler.peak { sampler.peak = f }
                sampler.lock.unlock()
                if !go { break }
                usleep(2000)
            }
        }
        thread.start()
        defer {
            sampler.lock.lock()
            sampler.running = false
            sampler.lock.unlock()
        }
        let out = try body()
        sampler.lock.lock()
        sampler.running = false
        let f = footprint()
        if f > sampler.peak { sampler.peak = f }
        let peak = sampler.peak
        sampler.lock.unlock()
        return (out, Double(peak &- min(start, peak)) / 1_048_576)
    }
}

private extension Duration {
    var seconds: Double { Double(components.seconds) + Double(components.attoseconds) / 1e18 }
}

final class RollBarsMeasurementTests: XCTestCase {
    private var enabled: Bool { ProcessInfo.processInfo.environment["PT_MEASURE_BARS"] == "1" }

    private struct Piece {
        var name: String
        var input: ScorerInput
    }

    private func fixturePieces() throws -> [Piece] {
        let names = ["fixture", "waltz_3_4", "jig_6_8", "etude_4_4", "modulation_4_4", "pickup_4_4", "lead_in_4_4", "sections_4_4",
                     "waltz_3_4_fr", "etude_4_4_fr", "modulation_4_4_fr", "fixture_fr"]
        return try names.map { name in
            let url = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "input", withExtension: "json", subdirectory: "Fixtures/SheetMusic/\(name)"))
            struct Input: Decodable {
                struct N: Decodable { var id: String; var onset: Double; var offset: Double; var pitch: Int; var velocity: Int }
                struct P: Decodable { var onset: Double; var offset: Double; var value: Double }
                var input_mode: String
                var notes: [N]
                var pedals: [P]
            }
            let i = try JSONDecoder().decode(Input.self, from: Data(contentsOf: url))
            return Piece(name: name, input: ScorerInput(
                notes: i.notes.map { ScorerNote(id: $0.id, onset: $0.onset, offset: $0.offset, pitch: $0.pitch, velocity: $0.velocity) },
                pedals: i.pedals.map { ScorerPedal(onset: $0.onset, offset: $0.offset, value: $0.value) },
                offsets: i.input_mode == "finger_release" ? .keyRelease : .sustainExtended))
        }
    }

    private func libraryPieces() throws -> [Piece] {
        guard let dir = ProcessInfo.processInfo.environment["PT_MEASURE_PIECES"] else { return [] }
        let files = try FileManager.default.contentsOfDirectory(atPath: dir).filter { $0.hasSuffix(".plist") }.sorted()
        return try files.map { file in
            let events = try TranscriptionEvents.decode(Data(contentsOf: URL(filePath: dir).appending(path: file)))
            let t = Transcription(audioFileUrl: URL(filePath: "/dev/null"), notes: events.notes, pedals: events.pedals, noteEnd: events.noteEnd)
            return Piece(name: (file as NSString).deletingPathExtension, input: SheetMusicPipeline.input(from: t))
        }
    }

    /// Bar lines in seconds of the printed measures of `result` (`buildLayout`): measure number and
    /// recording time of its start, mapped through the grid from the layout's quarter positions.
    static func printedMeasureStarts(_ result: ScoreResult) -> [(measure: Int, seconds: Double)] {
        let layout = MusicXMLWriter.buildLayout(result)
        let grid = result.grid
        return (layout.firstMeasure...layout.lastMeasure).compactMap { m in
            guard let start = layout.starts[m] else { return nil }
            let q = Double(start) / Double(MusicXMLWriter.divisionsPerQuarter)
            return (m, seconds(ofQuarter: q, grid))
        }
    }

    static func seconds(ofQuarter q: Double, _ grid: BeatGrid) -> Double {
        let cq = grid.beatCumulativeQuarter
        let b = grid.beatsSec
        guard b.count >= 2 else { return b.first ?? 0 }
        var beat: Double
        if q <= cq[0] {
            beat = (q - cq[0]) / grid.segment(atBeat: 0).quartersPerBeat
        } else if q >= cq[cq.count - 1] {
            beat = Double(cq.count - 1) + (q - cq[cq.count - 1]) / grid.segment(atBeat: cq.count - 1).quartersPerBeat
        } else {
            var lo = 0, hi = cq.count - 1
            while lo + 1 < hi { let mid = (lo + hi) / 2; if cq[mid] <= q { lo = mid } else { hi = mid } }
            beat = Double(lo) + (q - cq[lo]) / max(1e-9, cq[lo + 1] - cq[lo])
        }
        if beat <= 0 { return b[0] + beat * (b[1] - b[0]) }
        let n = b.count
        if beat >= Double(n - 1) { return b[n - 1] + (beat - Double(n - 1)) * (b[n - 1] - b[n - 2]) }
        let i = Int(beat)
        return b[i] + (beat - Double(i)) * (b[i + 1] - b[i])
    }

    private func compress(_ floats: [Float], half: Bool) -> (raw: Int, lzfse: Int) {
        let data: Data = half
            ? floats.map { Float16($0) }.withUnsafeBytes { Data($0) }
            : floats.withUnsafeBytes { Data($0) }
        let c = (try? (data as NSData).compressed(using: .lzfse) as Data)?.count ?? -1
        return (data.count, c)
    }

    func testMeasureGridStagesAndCosts() throws {
        try XCTSkipUnless(enabled, "set TEST_RUNNER_PT_MEASURE_BARS=1")
        let calibration = try SheetMusicEngine.loadCalibration(bundle: Bundle(for: SheetMusicEngine.self))
        let coreML = try CoreMLScoreModels(computeUnits: .cpuOnly, bundle: Bundle(for: SheetMusicEngine.self))
        var lines: [String] = []
        func log(_ s: String) { print("[BARS] " + s); lines.append(s) }
        let pieces = try fixturePieces() + libraryPieces()
        for piece in pieces {
            let runner = MeasuringRunner(coreML)
            let trace = SheetMusicTrace()
            let t0 = ContinuousClock.now
            let (found, m1Peak) = try FootprintSampler.measure {
                try SheetMusicPipeline.findBeats(piece.input, calibration: calibration, runner: runner, trace: trace)
            }
            let tFind = (ContinuousClock.now - t0).seconds
            let t1 = ContinuousClock.now
            let (result, scorePeak) = try FootprintSampler.measure {
                try SheetMusicPipeline.score(found, title: piece.name, calibration: calibration, runner: runner, trace: trace)
            }
            let tScore = (ContinuousClock.now - t1).seconds
            let t2 = ContinuousClock.now
            let (doc, writerPeak) = FootprintSampler.measure { MusicXMLWriter.document(for: result) }
            let tWriter = (ContinuousClock.now - t2).seconds
            let net = runner.seconds
            let t3 = ContinuousClock.now
            let reconciled = try Reconciler.reconcile(found.emissions, calibration: calibration, locks: [])
            _ = Reconciler.prependOpeningBeats(reconciled, notes: found.notes)
            let tReconcile = (ContinuousClock.now - t3).seconds
            log("  reconciler+prepend alone: \(f(tReconcile)) s; sections+clefs: \(f(Self.time { _ = ScoreSection.derive(result: result, corrections: ScoreCorrections(), autoClefs: MusicXMLWriter.estimateClefSegments(for: result)) }))")

            // The grid before Model 2 (subset), on recording time.
            let trim = found.trimOffsetSec
            let refined = try XCTUnwrap(trace.refinedGrid).shiftingTime(by: trim)
            let m2 = try XCTUnwrap(trace.noteRefiner)
            let effective = result.grid
            let printed = Self.printedMeasureStarts(result)
            let layout = MusicXMLWriter.buildLayout(result)
            // Downbeat k (from 0) is measure k + 1.
            let fromDownbeats = effective.downbeatsSec.enumerated().map { ($0.offset + 1, $0.element) }
            let fromRefined = refined.downbeatsSec.enumerated().map { ($0.offset + 1, $0.element) }
            func agree(_ a: [(Int, Double)], _ b: [(measure: Int, seconds: Double)], upTo last: Int) -> (Int, Int, Double) {
                var same = 0, total = 0, worst = 0.0
                let bm = Dictionary(b.map { ($0.measure, $0.seconds) }, uniquingKeysWith: { x, _ in x })
                for (m, s) in a where m >= 1 && m <= last {
                    total += 1
                    if let t = bm[m] { worst = max(worst, abs(t - s)); if abs(t - s) < 0.002 { same += 1 } }
                }
                return (same, total, worst)
            }
            let effVsPrinted = agree(fromDownbeats, printed, upTo: layout.lastMeasure)
            let subsetVsPrinted = agree(fromRefined, printed, upTo: layout.lastMeasure)
            let gridSame = refined.beatsSec.count == effective.beatsSec.count
                && zip(refined.beatsSec, effective.beatsSec).allSatisfy { abs($0 - $1) < 1e-9 }
                && refined.downbeatIndices == effective.downbeatIndices

            let em = found.emissions
            let frameFloats = em.eventLogits + em.eventProbs + em.ibiProbs + em.phaseSC + em.subframe + em.subbeatProbs
            let tokenFloats = em.groupingLogits + em.writtenTSLogits + em.tsChangeProbs
            let all = frameFloats + tokenFloats
            let e32 = compress(all, half: false)
            let e16 = compress(all, half: true)
            let duration = (piece.input.notes.map(\.offset).max() ?? 0)
            log("\(piece.name): notes=\(piece.input.notes.count) dur=\(String(format: "%.0f", duration))s offsets=\(piece.input.offsets)")
            log("  time: findBeats=\(f(tFind)) (m1 net \(f(net["m1"] ?? 0)) x\(runner.calls["m1"] ?? 0)) score=\(f(tScore)) [bm \(f(net["bm"] ?? 0)) p1 \(f(net["p1"] ?? 0)) x\(runner.calls["p1"] ?? 0) p2 \(f(net["p2"] ?? 0)) glue \(f(tScore - (net["bm"] ?? 0) - (net["p1"] ?? 0) - (net["p2"] ?? 0)))] writer=\(f(tWriter)) total=\(f(tFind + tScore + tWriter))")
            log("  peak MB above start: findBeats=\(f1(m1Peak)) score=\(f1(scorePeak)) writer=\(f1(writerPeak))")
            log("  sizes: emissions f32 \(kb(e32.raw)) (lzfse \(kb(e32.lzfse))) f16 \(kb(e16.raw)) (lzfse \(kb(e16.lzfse))); bm out \(kb(4 * (runner.outputFloats["bm"] ?? 0))); p1 out \(kb(4 * (runner.outputFloats["p1"] ?? 0))); p2 out \(kb(4 * (runner.outputFloats["p2"] ?? 0))); m1 raw out \(kb(4 * (runner.outputFloats["m1"] ?? 0))); musicxml \(kb(doc.utf8.count)); beats=\(effective.beatsSec.count) bars=\(effective.downbeatIndices.count)")
            log("  grid: leadShift=\(m2.leadShift.leadShift) extraBars=\(m2.leadShift.extraBars) prepended=\(Int(trace.prependedGrid?.debug["prepended_opening_beats"] ?? 0)) refined==effective \(gridSame); layout measures \(layout.firstMeasure)...\(layout.lastMeasure), downbeats \(effective.downbeatIndices.count), pickupQ \(result.pickupQuarters)")
            log("  printed vs effective downbeats: \(effVsPrinted.0)/\(effVsPrinted.1) (worst \(f(effVsPrinted.2)) s); printed vs subset downbeats: \(subsetVsPrinted.0)/\(subsetVsPrinted.1) (worst \(f(subsetVsPrinted.2)) s)")

            // With corrections: a bar start at a note between bar lines, and a pinned metre from the middle.
            let lines = effective.downbeatsSec
            guard lines.count > 6 else { continue }
            let mid = lines[lines.count / 2]
            let between = (lines[lines.count / 3] + lines[lines.count / 3 + 1]) / 2
            let onset = piece.input.notes.map(\.onset).min { abs($0 - between) < abs($1 - between) }!
            var withBarStart = ScoreCorrections()
            withBarStart.addDownbeat(at: onset)
            var withPin = ScoreCorrections()
            let ts = effective.timeSignature.beatsPerBar == 3 ? "4/4" : "3/4"
            withPin.sections = [.init(start: 0), .init(start: mid, pins: .init(timeSignature: ts))]
            var halved = ScoreCorrections()
            halved.sections = [.init(start: 0, pins: .init(beatScale: 0.5))]
            for (label, c) in [("bar start", withBarStart), ("pin \(ts) from bar \(lines.count / 2 + 1)", withPin), ("beat ÷2", halved)] {
                do {
                    let r = try SheetMusicPipeline.score(found, title: piece.name, calibration: calibration, runner: runner,
                                                         locks: c.locks(), keyOverrides: c.keyOverrides(), sectionMetre: c.sectionMetre)
                    let p = Self.printedMeasureStarts(r)
                    let lay = MusicXMLWriter.buildLayout(r)
                    let a = agree(r.grid.downbeatsSec.enumerated().map { ($0.offset + 1, $0.element) }, p, upTo: lay.lastMeasure)
                    let moved = r.grid.downbeatsSec.count != lines.count || zip(r.grid.downbeatsSec, lines).contains { abs($0 - $1) > 0.01 }
                    log("  corrected (\(label)): bars \(r.grid.downbeatsSec.count) (was \(lines.count)), lines moved \(moved), printed vs downbeats \(a.0)/\(a.1) worst \(f(a.2)) s, measures \(lay.firstMeasure)...\(lay.lastMeasure)")
                } catch {
                    log("  corrected (\(label)): \(error)")
                }
            }
        }
        let out = URL(filePath: ProcessInfo.processInfo.environment["PT_MEASURE_OUT"] ?? NSTemporaryDirectory()).appending(path: "roll-bars-measure.txt")
        try lines.joined(separator: "\n").write(to: out, atomically: true, encoding: .utf8)
        print("[BARS] wrote \(out.path)")
    }

    static func time(_ body: () throws -> Void) rethrows -> Double {
        let t = ContinuousClock.now
        try body()
        return (ContinuousClock.now - t).seconds
    }

    private func f(_ x: Double) -> String { String(format: "%.3f", x) }
    private func f1(_ x: Double) -> String { String(format: "%.1f", x) }
    private func kb(_ n: Int) -> String { String(format: "%.0fKB", Double(n) / 1024) }

    // MARK: - Saving and drawing

    /// For each library piece: blob sizes and encode/decode times of what is saved, scoring time
    /// cold, from the saved beat tracker output, and with it in memory (a correction); then the
    /// time to render a frame of each design while playing, with and without the bars.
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
            let key = ScoreStoreKey.beats(eventsData: eventsData)
            var tKey = 0.0
            _ = Self.time { _ = ScoreStoreKey.scorerFingerprint }
            tKey = Self.time { _ = ScoreStoreKey.bars(eventsData: eventsData, corrections: ScoreCorrections()) }

            let cold = SheetMusicEngine(computeUnits: .cpuOnly)
            var started = ContinuousClock.now
            let first = try await cold.bars(for: t, noteOffsets: offsets, title: file, corrections: ScoreCorrections(), storedBeats: nil, beatsKey: key)
            let tCold = (ContinuousClock.now - started).seconds
            let beats = StoredScorerBeats(key: key, beats: try XCTUnwrap(first.beatsToStore))
            var beatsData = Data()
            let tEncode = try Self.time { beatsData = try beats.encoded() }
            var decoded: StoredScorerBeats?
            let tDecode = Self.time { decoded = StoredScorerBeats.decode(beatsData, key: key) }
            var barsData = Data()
            let tBarsEncode = try Self.time { barsData = try StoredScoreBars(key: key, bars: first.bars).encoded() }
            let tBarsDecode = Self.time { _ = StoredScoreBars.bars(from: barsData, key: key) }
            let lz = (try? (beatsData as NSData).compressed(using: .lzfse) as Data)?.count ?? -1

            let warm = SheetMusicEngine(computeUnits: .cpuOnly)
            started = ContinuousClock.now
            let second = try await warm.bars(for: t, noteOffsets: offsets, title: file, corrections: ScoreCorrections(), storedBeats: decoded, beatsKey: key)
            let tRestored = (ContinuousClock.now - started).seconds
            XCTAssertEqual(second.bars, first.bars)
            var c = ScoreCorrections()
            c.sections = [.init(start: 0, pins: .init(beatScale: 0.5))]
            started = ContinuousClock.now
            _ = try await warm.sheet(for: t, noteOffsets: offsets, title: file, corrections: c, progress: { _ in })
            let tCorrection = (ContinuousClock.now - started).seconds
            log("\(file): notes \(t.notes.count), bars \(first.bars.bars.count); key \(f(tKey * 1000)) ms; beats blob \(kb(beatsData.count)) (lzfse \(kb(lz))), encode \(f(tEncode * 1000)) ms, decode+check \(f(tDecode * 1000)) ms; bars blob \(kb(barsData.count)), encode \(f(tBarsEncode * 1000)) ms, decode+check \(f(tBarsDecode * 1000)) ms; bars cold \(f(tCold)) s, from saved beats \(f(tRestored)) s, then a correction \(f(tCorrection)) s")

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
                            frame.bars = withBars ? first.bars : nil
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
