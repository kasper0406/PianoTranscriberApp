//
//  SheetMusicTests.swift
//  PianoTranscriberTests
//
//  Parity of the Swift port of the midi-to-score scorer against reference outputs produced by
//  the Python pipeline (`tools/sheet-music/make_reference.py`, midi-to-score v0.1.0,
//  `score_piece_m2(offset_semantics=1.0)` with the BeatMetre refiner and silence trimming, as
//  `score_midi.py --sustain-extended` runs it). Fixtures live in `Fixtures/SheetMusic/<name>/`:
//  `input.json` (notes and pedals), `expected.json` (beat grid, key/tempo segments, quantised
//  notes), `expected.musicxml`, `stages.{json,f64z}` (every glue stage's outputs) and
//  `recordings.{json,f32z}` (every network window's inputs and JAX outputs).
//  `Fixtures/SheetMusic/locks.json` holds reconciler grids with user locks
//  (`tools/sheet-music/make_lock_reference.py`).
//

import XCTest
import CoreML
import PDFKit
import UniformTypeIdentifiers
import WebKit
@testable import PianoTranscriber

/// A JSON value decoded with `JSONDecoder`, which reads doubles exactly (`JSONSerialization` does not).
private indirect enum JSONValue: Decodable {
    case number(Double), string(String), bool(Bool), array([JSONValue]), object([String: JSONValue]), null

    init(from decoder: Decoder) throws {
        let c = try decoder.singleValueContainer()
        if c.decodeNil() { self = .null; return }
        if let b = try? c.decode(Bool.self) { self = .bool(b); return }
        if let d = try? c.decode(Double.self) { self = .number(d); return }
        if let s = try? c.decode(String.self) { self = .string(s); return }
        if let a = try? c.decode([JSONValue].self) { self = .array(a); return }
        self = .object(try c.decode([String: JSONValue].self))
    }

    subscript(_ key: String) -> JSONValue {
        guard case .object(let o) = self, let v = o[key] else { fatalError("missing key \(key)") }
        return v
    }
    subscript(_ i: Int) -> JSONValue { array[i] }
    var double: Double {
        if case .number(let d) = self { return d }
        fatalError("not a number: \(self)")
    }
    var int: Int { Int(double) }
    var string: String {
        guard case .string(let s) = self else { fatalError("not a string: \(self)") }
        return s
    }
    var bool: Bool {
        if case .bool(let b) = self { return b }
        return double != 0
    }
    var array: [JSONValue] {
        guard case .array(let a) = self else { fatalError("not an array: \(self)") }
        return a
    }
    var isNull: Bool { if case .null = self { return true }; return false }
    var optionalInt: Int? { isNull ? nil : int }
    var optionalDouble: Double? { isNull ? nil : double }
}

/// One reference piece.
private struct SheetMusicFixture {
    let name: String
    let input: JSONValue
    let expected: JSONValue
    let stages: JSONValue
    let recordings: JSONValue
    let expectedMusicXML: String
    private let blob64: [Double]
    private let blob32: [Float]

    static let names = ["fixture", "waltz_3_4", "jig_6_8", "etude_4_4", "modulation_4_4"]

    static func url(_ path: String) throws -> URL {
        let file = path as NSString
        guard let u = Bundle(for: SheetMusicTests.self).url(
            forResource: (file.lastPathComponent as NSString).deletingPathExtension, withExtension: file.pathExtension,
            subdirectory: "Fixtures/SheetMusic/" + file.deletingLastPathComponent) else {
            throw XCTSkip("Fixtures/SheetMusic/\(path) is not in the test bundle")
        }
        return u
    }

    static func json(_ path: String) throws -> JSONValue {
        try JSONDecoder().decode(JSONValue.self, from: Data(contentsOf: url(path)))
    }

    static func load(_ name: String) throws -> SheetMusicFixture {
        func inflate<T>(_ file: String, _: T.Type) throws -> [T] {
            let raw = try (Data(contentsOf: url("\(name)/\(file)")) as NSData).decompressed(using: .zlib) as Data
            return raw.withUnsafeBytes { Array($0.bindMemory(to: T.self)) }
        }
        return SheetMusicFixture(
            name: name, input: try json("\(name)/input.json"), expected: try json("\(name)/expected.json"),
            stages: try json("\(name)/stages.json"), recordings: try json("\(name)/recordings.json"),
            expectedMusicXML: try String(contentsOf: url("\(name)/expected.musicxml"), encoding: .utf8),
            blob64: try inflate("stages.f64z", Double.self), blob32: try inflate("recordings.f32z", Float.self))
    }

    var title: String { input["title"].string }

    var notes: [ScorerNote] {
        input["notes"].array.map {
            ScorerNote(id: $0["id"].string, onset: $0["onset"].double, offset: $0["offset"].double,
                       pitch: $0["pitch"].int, velocity: $0["velocity"].int)
        }
    }

    var pedals: [ScorerPedal] {
        input["pedals"].array.map { ScorerPedal(onset: $0["onset"].double, offset: $0["offset"].double, value: $0["value"].double) }
    }

    /// A float64 glue-stage array (`stages.f64z`) by the name its stage entry holds.
    func f64(_ ref: JSONValue) -> [Double] {
        let a = stages["arrays"][ref.string]
        let o = a["offset"].int, n = a["shape"].array.reduce(1) { $0 * $1.int }
        return Array(blob64[o..<(o + n)])
    }

    /// A float32 network input or output (`recordings.f32z`) by the name its window entry holds.
    func f32(_ ref: JSONValue) -> [Float] {
        let a = recordings["arrays"][ref.string]
        let o = a["offset"].int, n = a["shape"].array.reduce(1) { $0 * $1.int }
        return Array(blob32[o..<(o + n)])
    }

    func windows(_ kind: String) -> [JSONValue] { recordings[kind].array }

    func m1Outputs(_ w: JSONValue) -> BeatTrackerWindowOutputs {
        let o = w["outputs"]
        return BeatTrackerWindowOutputs(
            eventLogits: f32(o["event_logits"]), groupingLogits: f32(o["grouping_logits"]), ibiLogits: f32(o["ibi_logits"]),
            phaseSC: f32(o["phase_sc"]), subbeatLogits: f32(o["subbeat_logits"]), subframe: f32(o["subframe"]),
            tsChangeLogits: f32(o["ts_change_logits"]), writtenTSLogits: f32(o["written_ts_logits"]))
    }

    func bmOutputs(_ w: JSONValue) -> BeatMetreWindowOutputs {
        let o = w["outputs"]
        return BeatMetreWindowOutputs(
            downbeatLogits: f32(o["downbeat_logits"]), groupingLogits: f32(o["grouping_logits"]),
            writtenTSLogits: f32(o["written_ts_logits"]), octaveLogits: f32(o["octave_logits"]))
    }

    func pass1Outputs(_ w: JSONValue) -> NoteRefinerPass1Outputs {
        let o = w["outputs"]
        return NoteRefinerPass1Outputs(onsetLogits: f32(o["onset_logits"]), scaleLogits: f32(o["scale_logits"]),
                                       staffLogits: f32(o["staff_logits"]))
    }

    func pass2Outputs(_ w: JSONValue) -> NoteRefinerPass2Outputs {
        let o = w["outputs"]
        return NoteRefinerPass2Outputs(durationLogQ: f32(o["duration_log_q"]), durationLogits: f32(o["duration_logits"]),
                                       spellingLogits: f32(o["spelling_logits"]), voiceLogits: f32(o["voice_logits"]))
    }

    static func segments(_ v: JSONValue) -> [MetreSegment] {
        v.array.map {
            MetreSegment(startBar: $0["start_bar"].int, endBar: $0["end_bar"].int, pulseGroupingID: $0["pulse_grouping_id"].int,
                         writtenTSID: $0["written_ts_id"].int, quartersPerBeat: $0["quarters_per_beat"].double,
                         runnerUpTSID: $0["runner_up_ts_id"].optionalInt, tsMargin: $0["ts_margin"].double)
        }
    }
}

/// Element-wise comparison summary of two float arrays.
private struct Diff: CustomStringConvertible {
    var count = 0
    var mismatches = 0
    var lengthsDiffer = false
    var maxAbs = 0.0

    init<T: BinaryFloatingPoint>(_ a: [T], _ b: [T]) {
        lengthsDiffer = a.count != b.count
        count = min(a.count, b.count)
        for i in 0..<count where a[i] != b[i] {
            mismatches += 1
            maxAbs = max(maxAbs, abs(Double(a[i]) - Double(b[i])))
        }
    }

    var exact: Bool { mismatches == 0 && !lengthsDiffer }
    var description: String { (lengthsDiffer ? "length differs; " : "") + "\(mismatches)/\(count) differ, max |Δ| \(maxAbs)" }
}

/// Replays the recorded JAX outputs window by window and records where the Swift-built inputs
/// differ from the inputs the Python pipeline fed the models.
private final class ReplayRunner: ScoreModelRunner, @unchecked Sendable {
    let fixture: SheetMusicFixture
    var calls: [String: Int] = [:]
    var inputDiffs: [String] = []

    init(_ fixture: SheetMusicFixture) { self.fixture = fixture }

    private func next(_ kind: String, _ inputs: [(String, [Float])]) -> JSONValue {
        let i = calls[kind, default: 0]
        calls[kind] = i + 1
        let w = fixture.windows(kind)[i]
        for (key, got) in inputs {
            let d = Diff(got, fixture.f32(w[key]))
            if !d.exact { inputDiffs.append("\(kind)[\(i)].\(key): \(d)") }
        }
        return w
    }

    func beatTracker(x: [Float], mask: [Float], globalX: [Float], globalMask: [Float]) throws -> BeatTrackerWindowOutputs {
        fixture.m1Outputs(next("m1", [("x", x), ("valid_mask", mask), ("x_global", globalX), ("global_mask", globalMask)]))
    }

    func beatMetre(x: [Float], mask: [Float]) throws -> BeatMetreWindowOutputs {
        fixture.bmOutputs(next("bm", [("x_beats", x), ("valid_mask", mask)]))
    }

    func noteRefinerPass1(x: [Float], mask: [Float]) throws -> NoteRefinerPass1Outputs {
        fixture.pass1Outputs(next("m2_pass1", [("x", x), ("valid_mask", mask)]))
    }

    func noteRefinerPass2(x: [Float], mask: [Float]) throws -> NoteRefinerPass2Outputs {
        fixture.pass2Outputs(next("m2_pass2", [("x", x), ("valid_mask", mask)]))
    }
}

final class SheetMusicTests: XCTestCase {

    private func calibration() throws -> ScorerCalibration {
        try SheetMusicEngine.loadCalibration(bundle: Bundle(for: SheetMusicEngine.self))
    }

    // MARK: - Replay parity (Swift glue with the recorded JAX outputs)

    func testReplayParityFixture() throws { try checkReplayParity("fixture") }
    func testReplayParityWaltz() throws { try checkReplayParity("waltz_3_4") }
    func testReplayParityJig() throws { try checkReplayParity("jig_6_8") }
    func testReplayParityEtude() throws { try checkReplayParity("etude_4_4") }
    func testReplayParityModulation() throws { try checkReplayParity("modulation_4_4") }

    /// Given the same model outputs, every stage, the score and the MusicXML bytes are identical
    /// to the Python reference.
    private func checkReplayParity(_ name: String) throws {
        let fx = try SheetMusicFixture.load(name)
        let runner = ReplayRunner(fx)
        let trace = SheetMusicTrace()
        let result = try SheetMusicPipeline.score(notes: fx.notes, pedals: fx.pedals, title: fx.title,
                                                  calibration: calibration(), runner: runner, trace: trace)
        let e = fx.expected

        // Model inputs: every window, bit for bit.
        for kind in ["m1", "bm", "m2_pass1", "m2_pass2"] {
            XCTAssertEqual(runner.calls[kind, default: 0], fx.windows(kind).count, "\(name): \(kind) windows")
        }
        XCTAssertEqual(runner.inputDiffs, [], "\(name): model inputs differ")

        // Silence trimming and stitched Model 1 emissions.
        XCTAssertEqual(trace.trimOffsetSec, fx.stages["trim"]["trim_offset_sec"].double, "\(name): trim offset")
        let em = try XCTUnwrap(trace.emissions)
        let refEm = fx.stages["emissions"]
        let emissions: [(String, [Float])] = [
            ("event_logits", em.eventLogits), ("event_probs", em.eventProbs), ("ibi_probs", em.ibiProbs),
            ("phase_sc", em.phaseSC), ("subframe", em.subframe), ("subbeat_probs", em.subbeatProbs),
            ("grouping_logits", em.groupingLogits), ("written_ts_logits", em.writtenTSLogits),
            ("ts_change_probs", em.tsChangeProbs),
        ]
        for (head, got) in emissions {
            let d = Diff(got, fx.f64(refEm[head]).map { Float($0) })
            XCTAssertTrue(d.exact, "\(name): emissions \(head) \(d)")
        }

        // Reconciled and BeatMetre-refined grids (trimmed time) and the final grid (original time).
        try assertGrid(XCTUnwrap(trace.reconciledGrid), fx.stages["grid_reconciled"], fx, "\(name) reconciled")
        try assertGrid(XCTUnwrap(trace.refinedGrid), fx.stages["grid_refined"], fx, "\(name) refined")
        let g = result.grid
        XCTAssertEqual(g.beatsSec, e["beats_sec"].array.map(\.double), "\(name): beat times")
        XCTAssertEqual(g.beatConfidences, e["beat_confidences"].array.map(\.double), "\(name): beat confidences")
        XCTAssertEqual(g.downbeatIndices, e["downbeat_indices"].array.map(\.int), "\(name): downbeats")
        XCTAssertEqual(g.pickupBeats, e["pickup_beats"].int, "\(name): pickup")
        XCTAssertEqual(g.tempoBPMMedian, e["tempo_bpm_median"].double, "\(name): tempo")
        XCTAssertEqual(g.metreSegments, SheetMusicFixture.segments(e["metre_segments"]), "\(name): metre segments")
        XCTAssertEqual(g.metreSegments.map(\.timeSignature.description), e["metre_segments"].array.map { $0["time_signature"].string })

        // Key, tempo and metre sections, scale probabilities.
        XCTAssertEqual(result.keyFifths, e["key_fifths"].int, "\(name): key")
        XCTAssertEqual(result.keyMode, e["key_mode"].string, "\(name): mode")
        XCTAssertEqual(result.keySegments, e["key_segments"].array.map {
            KeySegment(startBar: $0[0].int, endBar: $0[1].int, fifths: $0[2].int, mode: $0[3].string)
        }, "\(name): key segments")
        XCTAssertEqual(result.tempoSegments, e["tempo_segments"].array.map {
            TempoSegment(startBar: $0[0].int, endBar: $0[1].int, bpm: $0[2].double)
        }, "\(name): tempo segments")
        XCTAssertEqual(result.metreQPBSegments.map { [Double($0.startBar), Double($0.endBar), $0.quartersPerBeat] },
                       e["metre_qpb_segments"].array.map { $0.array.map(\.double) }, "\(name): metre quarters per beat")
        XCTAssertEqual(result.trimOffsetSec, e["trim_offset_sec"].double, "\(name): trim offset")
        XCTAssertEqual(result.scaleProbs.map(Double.init), e["scale_probs"].array.map(\.double), "\(name): scale probabilities")
        XCTAssertEqual(result.pickupQuarters, e["pickup_quarters"].double, "\(name): pickup quarters")

        // Every note field.
        let expectedNotes = e["notes"].array
        XCTAssertEqual(result.notes.count, expectedNotes.count, "\(name): notes")
        var mismatches: [String: Int] = [:]
        func check(_ field: String, _ ok: Bool) { if !ok { mismatches[field, default: 0] += 1 } }
        for (n, en) in zip(result.notes, expectedNotes) {
            check("id", n.id == en["id"].string)
            check("pitch", n.pitch == en["pitch"].int)
            check("onset_sec", n.onsetSec == en["onset_sec"].double)
            check("offset_sec", n.offsetSec == en["offset_sec"].double)
            check("velocity", n.velocity == en["velocity"].int)
            check("onset_beat", n.onsetBeat == en["onset_beat"].double)
            check("duration_beat", n.durationBeat == en["duration_beat"].double)
            check("onset_quarter", n.onsetQuarter == en["onset_quarter"].double)
            check("duration_quarter", n.durationQuarter == en["duration_quarter"].double)
            check("measure", n.measure == en["measure"].int)
            check("beat_in_measure", n.beatInMeasure == en["beat_in_measure"].double)
            check("subdivision", n.subdivision == en["subdivision"].int)
            check("staff", n.staff == en["staff"].int)
            check("voice", n.voice == en["voice"].int)
            check("spelling", n.step == en["step"].string && n.alter == en["alter"].int && n.octave == en["octave"].int)
            check("under_pedal", n.underPedal == en["under_pedal"].bool)
            check("is_grace", n.isGrace == en["is_grace"].bool)
        }
        print("[SheetMusic] \(name) notes=\(result.notes.count) beats=\(g.beatsSec.count) bars=\(g.downbeatIndices.count) ts=\(g.timeSignature) key=\(result.keySegments.map { "\($0.fifths) \($0.mode) @\($0.startBar)" }) note mismatches: \(mismatches.sorted { $0.key < $1.key })")
        XCTAssertTrue(mismatches.isEmpty, "\(name): note field mismatches \(mismatches)")

        XCTAssertEqual(result.pedalLines, e["pedal_lines"].array.map {
            PedalLine(onsetBeat: $0["onset_beat"].double, offsetBeat: $0["offset_beat"].double,
                      onsetQuarter: $0["onset_quarter"].double, offsetQuarter: $0["offset_quarter"].double)
        }, "\(name): pedal lines")

        // MusicXML: byte-identical to the Python writer, and structurally valid.
        let xml = MusicXMLWriter.document(for: result)
        try writeArtifact(xml, name: "\(name).musicxml")
        if xml != fx.expectedMusicXML {
            let a = xml.split(separator: "\n", omittingEmptySubsequences: false)
            let b = fx.expectedMusicXML.split(separator: "\n", omittingEmptySubsequences: false)
            let first = zip(a, b).enumerated().first { $0.element.0 != $0.element.1 }
            XCTFail("\(name): MusicXML differs (\(a.count) vs \(b.count) lines); first difference at line \((first?.offset ?? min(a.count, b.count)) + 1): \(first.map { "'\($0.element.0)' vs '\($0.element.1)'" } ?? "length")")
        }
        try assertValidMusicXML(xml, name: name)
    }

    /// A grid equals a recorded `BeatGridV2` (`stages.json` or `locks.json`) exactly.
    private func assertGrid(_ g: BeatGrid, _ ref: JSONValue, _ fx: SheetMusicFixture?, _ label: String) {
        let beats = fx.map { $0.f64(ref["beats_sec"]) } ?? ref["beats_sec"].array.map(\.double)
        let confidences = fx.map { $0.f64(ref["beat_confidences"]) } ?? ref["beat_confidences"].array.map(\.double)
        XCTAssertEqual(g.beatsSec, beats, "\(label): beat times")
        XCTAssertEqual(g.beatConfidences, confidences, "\(label): beat confidences")
        XCTAssertEqual(g.downbeatIndices, ref["downbeat_indices"].array.map(\.int), "\(label): downbeats")
        XCTAssertEqual(g.metreSegments, SheetMusicFixture.segments(ref["metre_segments"]), "\(label): metre segments")
        XCTAssertEqual(g.pickupBeats, ref["pickup_beats"].int, "\(label): pickup")
        XCTAssertEqual(g.tempoBPMMedian, ref["tempo_bpm_median"].double, "\(label): tempo")
    }

    /// Writes test output next to the other test artefacts so it can be checked with the Python validator.
    private func writeArtifact(_ text: String, name: String) throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("SheetMusicTests", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let url = dir.appendingPathComponent(name)
        try text.write(to: url, atomically: true, encoding: .utf8)
        print("[SheetMusic] wrote \(url.path)")
    }

    // MARK: - Reconciler locks

    func testReconcilerABIVersion() throws {
        XCTAssertEqual(Reconciler.requiredABIVersion, 3)
        XCTAssertNoThrow(try Reconciler.checkABIVersion())
    }

    /// User locks (`ReconcilerLock`, the hooks for a later correction UI) reach the Rust reconciler
    /// through the v3 C ABI: on the recorded emissions, every lock case gives the grid
    /// `reconcile_beats_semi_markov(emissions, locks)` gives in Python.
    func testReconcilerLocksMatchReference() throws {
        let cases = try SheetMusicFixture.json("locks.json").array
        XCTAssertEqual(cases.count, 24)
        var emissions: [String: BeatEmissions] = [:]
        for c in cases {
            let name = c["fixture"].string
            if emissions[name] == nil { emissions[name] = try replayedEmissions(name) }
            let locks = c["locks"].array.map { l -> ReconcilerLock in
                let kind: ReconcilerLock.Kind
                switch l["kind"].string {
                case "downbeat": kind = .downbeat
                case "beat": kind = .beat
                case "grouping": kind = .grouping(l["value"].int)
                case "tempo_scale": kind = .tempoScale(l["value"].double)
                default: kind = .writtenTS(l["value"].int)
                }
                return ReconcilerLock(kind: kind, timeSec: l["time_sec"].double, endTimeSec: l["end_time_sec"].optionalDouble)
            }
            let grid = try Reconciler.reconcile(XCTUnwrap(emissions[name]), calibration: calibration(), locks: locks)
            assertGrid(grid, c, nil, "\(name) \(c["name"].string)")
        }
    }

    /// The grid moves the way the locks say: on `fixture` (4/4, 40 beats in 10 bars of 4), a
    /// whole-piece 3-sim grouping lock gives bars of 3, and a downbeat lock on beat 1 makes it a
    /// one-beat pickup.
    func testGroupingAndDownbeatLocksChangeTheGrid() throws {
        let em = try replayedEmissions("fixture")
        let free = try Reconciler.reconcile(em, calibration: calibration())
        XCTAssertEqual(free.beatsSec.count, 40)
        XCTAssertEqual(free.downbeatIndices.first, 0)
        XCTAssertEqual(free.metreSegments.map(\.pulseGroupingID), [2])
        XCTAssertEqual(free.timeSignature.description, "4/4")

        let grouped = try Reconciler.reconcile(em, calibration: calibration(), locks: [
            ReconcilerLock(kind: .grouping(1), timeSec: 0, endTimeSec: nil),
        ])
        XCTAssertEqual(grouped.metreSegments.map(\.pulseGroupingID), [1])
        XCTAssertEqual(grouped.downbeatIndices, [0, 3, 6, 9])
        XCTAssertTrue(zip(grouped.downbeatIndices, grouped.downbeatIndices.dropFirst()).allSatisfy { $1 - $0 == 3 })

        let downbeat = try Reconciler.reconcile(em, calibration: calibration(), locks: [
            ReconcilerLock(kind: .downbeat, timeSec: free.beatsSec[1], endTimeSec: nil),
        ])
        XCTAssertEqual(downbeat.beatsSec.count, 40)
        XCTAssertEqual(Array(downbeat.downbeatIndices.prefix(4)), [1, 4, 8, 12])
        XCTAssertEqual(downbeat.pickupBeats, 1)
        XCTAssertTrue(downbeat.downbeatIndices.contains { abs(downbeat.beatsSec[$0] - free.beatsSec[1]) < 1e-9 })
    }

    /// Locks given to the pipeline reach the reconciler (in the trimmed time frame), and a metre
    /// lock keeps BeatMetre from re-barring the locked grid (as `score_piece_m2(locks=...)` does).
    func testPipelineAppliesLocks() throws {
        let fx = try SheetMusicFixture.load("modulation_4_4")
        let models = try CoreMLScoreModels(computeUnits: .cpuOnly, bundle: Bundle(for: SheetMusicEngine.self))
        let trace = SheetMusicTrace()
        let result = try SheetMusicPipeline.score(notes: fx.notes, pedals: fx.pedals, title: fx.title, calibration: calibration(),
                                                  runner: models, locks: [ReconcilerLock(kind: .grouping(1), timeSec: 0, endTimeSec: nil)],
                                                  trace: trace)
        let reconciled = try XCTUnwrap(trace.reconciledGrid)
        let refined = try XCTUnwrap(trace.refinedGrid)
        XCTAssertGreaterThan(try XCTUnwrap(trace.trimOffsetSec), 0, "the modulation fixture starts after a silence")
        XCTAssertEqual(reconciled.metreSegments.map(\.pulseGroupingID), [1])
        XCTAssertEqual(refined.beatsSec, reconciled.beatsSec)
        XCTAssertEqual(refined.downbeatIndices, reconciled.downbeatIndices)
        XCTAssertEqual(refined.metreSegments, reconciled.metreSegments)
        XCTAssertEqual(result.grid.metreSegments.map(\.pulseGroupingID), [1])
        XCTAssertTrue(result.grid.metreSegments.allSatisfy { $0.beatsPerBar == 3 })
    }

    /// The stitched Model 1 emissions of a fixture (the input of the reconciler).
    private func replayedEmissions(_ name: String) throws -> BeatEmissions {
        let fx = try SheetMusicFixture.load(name)
        let trace = SheetMusicTrace()
        _ = try SheetMusicPipeline.score(notes: fx.notes, pedals: fx.pedals, title: fx.title, calibration: calibration(),
                                         runner: ReplayRunner(fx), trace: trace)
        return try XCTUnwrap(trace.emissions)
    }

    // MARK: - Unit checks

    func testPitchSpellingBasics() {
        // C major scale and chromatic neighbours in C major.
        let spelled = PitchSpeller.spell([60, 62, 64, 65, 67, 69, 71, 72], keyFifths: 0)
        XCTAssertEqual(spelled.map(\.step), ["C", "D", "E", "F", "G", "A", "B", "C"])
        XCTAssertTrue(spelled.allSatisfy { $0.alter == 0 })
        XCTAssertEqual(spelled.map(\.octave), [4, 4, 4, 4, 4, 4, 4, 5])
        // F# in D major, Bb in F major.
        XCTAssertEqual(PitchSpeller.spell([62, 66, 69], keyFifths: 2)[1], PitchSpelling(step: "F", alter: 1, octave: 4))
        XCTAssertEqual(PitchSpeller.spell([65, 70, 72], keyFifths: -1)[1], PitchSpelling(step: "B", alter: -1, octave: 4))
    }

    func testMusicXMLDecompositionAndEscaping() {
        XCTAssertEqual(MusicXMLWriter.decompose(96 + 24 + 3), [96, 24, 3])
        XCTAssertEqual(MusicXMLWriter.decompose(5), [4, 1])
        let node = XMLNode("work")
        node.add("work-title", text: "Bach & <Sons>")
        node.add("empty")
        XCTAssertEqual(node.serialized(), "<work>\n  <work-title>Bach &amp; &lt;Sons&gt;</work-title>\n  <empty />\n</work>")
        // A combining mark after "&" or "<" forms one Character with it; escaping must still apply.
        XCTAssertEqual(XMLNode.escapeText("A &\u{301}B <\u{301}"), "A &amp;\u{301}B &lt;\u{301}")
        XCTAssertEqual(XMLNode.escapeAttribute("\"&\u{301}\"\r\n"), "&quot;&amp;\u{301}&quot;&#13;&#10;")
    }

    func testKeyOfLoneMiddleCMatchesReference() {
        // C major and C minor tie exactly; the reference (numpy on Accelerate) returns C minor.
        let key = KeyEstimation.estimate([ScorerNote(id: "n0", onset: 0, offset: 0.5, pitch: 60, velocity: 64)])
        XCTAssertEqual(key.fifths, -3)
        XCTAssertEqual(key.mode, "minor")
    }

    func testEmptyTranscriptionIsRejected() throws {
        XCTAssertThrowsError(try SheetMusicPipeline.score(notes: [], pedals: [], title: "", calibration: calibration(),
                                                          runner: ReplayRunner(try SheetMusicFixture.load("fixture")))) {
            XCTAssertEqual($0 as? SheetMusicError, .noNotes)
        }
    }

    func testMalformedInputIsRejected() {
        func note(_ onset: Double, _ offset: Double, pitch: Int = 60, velocity: Int = 64) -> ScorerNote {
            ScorerNote(id: "n0", onset: onset, offset: offset, pitch: pitch, velocity: velocity)
        }
        let bad: [([ScorerNote], [ScorerPedal])] = [
            ([note(0, 1, pitch: -3)], []),
            ([note(0, 1, pitch: 109)], []),
            ([note(0, 1, velocity: 200)], []),
            ([note(.nan, 1)], []),
            ([note(0, .infinity)], []),
            ([note(-1, 1)], []),
            ([note(0, 1e20)], []),
            ([note(0, 1)], [ScorerPedal(onset: 0, offset: .nan)]),
            ([note(0, 1)], [ScorerPedal(onset: 0, offset: 3 * 3600)]),
        ]
        for (notes, pedals) in bad {
            XCTAssertThrowsError(try SheetMusicPipeline.validate(notes: notes, pedals: pedals)) { error in
                guard case .invalidInput = error as? SheetMusicError else {
                    return XCTFail("expected invalidInput, got \(error)")
                }
            }
        }
        // A finite zero or negative duration stays on the encoders' minimum-duration path.
        XCTAssertNoThrow(try SheetMusicPipeline.validate(notes: [note(2, 1), note(1, 1)], pedals: []))
    }

    // MARK: - Core ML parity (bundled FP16 models vs the recorded JAX outputs)

    func testCoreMLParityCPU() throws { try checkCoreMLParity(.cpuOnly) }
    func testCoreMLParityAll() throws { try checkCoreMLParity(.all) }

    private func checkCoreMLParity(_ units: MLComputeUnits) throws {
        let models = try CoreMLScoreModels(computeUnits: units, bundle: Bundle(for: SheetMusicEngine.self))
        let label = TranscriptionEngine.describe(units)
        for name in SheetMusicFixture.names {
            let fx = try SheetMusicFixture.load(name)
            var worst: [String: Float] = [:]
            var argmaxAgree: [String: (Int, Int)] = [:]
            func compare(_ head: String, _ a: [Float], _ b: [Float], width: Int, validRows: [Bool]) {
                var maxErr: Float = 0
                var agree = 0, total = 0
                for r in 0..<validRows.count where validRows[r] {
                    var ia = 0, ib = 0
                    for k in 0..<width {
                        let i = r * width + k
                        maxErr = max(maxErr, abs(a[i] - b[i]))
                        if a[i] > a[r * width + ia] { ia = k }
                        if b[i] > b[r * width + ib] { ib = k }
                    }
                    total += 1
                    if ia == ib { agree += 1 }
                }
                worst[head] = max(worst[head] ?? 0, maxErr)
                let prev = argmaxAgree[head] ?? (0, 0)
                argmaxAgree[head] = (prev.0 + agree, prev.1 + total)
            }
            for w in fx.windows("m1") {
                let out = try models.beatTracker(x: fx.f32(w["x"]), mask: fx.f32(w["valid_mask"]),
                                                 globalX: fx.f32(w["x_global"]), globalMask: fx.f32(w["global_mask"]))
                let ref = fx.m1Outputs(w)
                let frameValid = fx.f32(w["valid_mask"]).map { $0 > 0.5 }
                // A token is valid if either of its frames is (`coreml_parity.py`).
                let tokenValid = stride(from: 0, to: frameValid.count, by: ScorerVocab.m1Stride).map {
                    frameValid[$0..<($0 + ScorerVocab.m1Stride)].contains(true)
                }
                compare("event", out.eventLogits, ref.eventLogits, width: ScorerVocab.numEventClasses, validRows: frameValid)
                compare("ibi", out.ibiLogits, ref.ibiLogits, width: ScorerVocab.numIBIBins, validRows: frameValid)
                compare("phase", out.phaseSC, ref.phaseSC, width: 2, validRows: frameValid)
                compare("subbeat", out.subbeatLogits, ref.subbeatLogits, width: 1, validRows: frameValid)
                compare("subframe", out.subframe, ref.subframe, width: 1, validRows: frameValid)
                compare("grouping", out.groupingLogits, ref.groupingLogits, width: ScorerVocab.numPulseGroupings, validRows: tokenValid)
                compare("written_ts", out.writtenTSLogits, ref.writtenTSLogits, width: ScorerVocab.numWrittenTS, validRows: tokenValid)
                compare("ts_change", out.tsChangeLogits, ref.tsChangeLogits, width: 1, validRows: tokenValid)
            }
            for w in fx.windows("bm") {
                let out = try models.beatMetre(x: fx.f32(w["x_beats"]), mask: fx.f32(w["valid_mask"]))
                let ref = fx.bmOutputs(w)
                let valid = fx.f32(w["valid_mask"]).map { $0 > 0.5 }
                compare("bm_downbeat", out.downbeatLogits, ref.downbeatLogits, width: 1, validRows: valid)
                compare("bm_grouping", out.groupingLogits, ref.groupingLogits, width: ScorerVocab.numPulseGroupings, validRows: valid)
                compare("bm_written_ts", out.writtenTSLogits, ref.writtenTSLogits, width: ScorerVocab.numWrittenTS, validRows: valid)
                compare("bm_octave", out.octaveLogits, ref.octaveLogits, width: 3, validRows: valid)
            }
            for w in fx.windows("m2_pass1") {
                let out = try models.noteRefinerPass1(x: fx.f32(w["x"]), mask: fx.f32(w["valid_mask"]))
                let ref = fx.pass1Outputs(w)
                let valid = fx.f32(w["valid_mask"]).map { $0 > 0.5 }
                compare("onset", out.onsetLogits, ref.onsetLogits, width: ScorerVocab.numOnsetClasses, validRows: valid)
                compare("staff", out.staffLogits, ref.staffLogits, width: 2, validRows: valid)
                compare("scale", out.scaleLogits, ref.scaleLogits, width: 3, validRows: [true])
            }
            for w in fx.windows("m2_pass2") {
                let out = try models.noteRefinerPass2(x: fx.f32(w["x"]), mask: fx.f32(w["valid_mask"]))
                let ref = fx.pass2Outputs(w)
                let valid = fx.f32(w["valid_mask"]).map { $0 > 0.5 }
                compare("duration", out.durationLogits, ref.durationLogits, width: ScorerVocab.numDurationClasses, validRows: valid)
                compare("duration_log_q", out.durationLogQ, ref.durationLogQ, width: 1, validRows: valid)
                compare("spelling", out.spellingLogits, ref.spellingLogits, width: ScorerVocab.numSpellingSteps, validRows: valid)
                compare("voice", out.voiceLogits, ref.voiceLogits, width: ScorerVocab.m2VoiceLogits, validRows: valid)
            }
            let summary = worst.keys.sorted().map { k in
                let (a, t) = argmaxAgree[k]!
                return "\(k) max|Δ| \(String(format: "%.4f", worst[k]!)) argmax \(a)/\(t)"
            }
            print("[SheetMusic] Core ML \(label) \(name): \(summary.joined(separator: "; "))")
            // FP16 weights: logits stay within a few tenths of the FP32 reference; the decisive heads agree.
            for (head, err) in worst { XCTAssertLessThan(err, 0.5, "\(label) \(name) \(head)") }
            for head in ["event", "onset", "duration", "staff", "spelling"] {
                let (a, t) = argmaxAgree[head]!
                XCTAssertGreaterThanOrEqual(Double(a), 0.99 * Double(t), "\(label) \(name) \(head) argmax agreement")
            }
        }
    }

    // MARK: - End to end with Core ML

    func testEndToEndCoreMLCPUMatchesReference() throws { try checkEndToEnd(.cpuOnly) }
    func testEndToEndCoreMLAllMatchesReference() throws { try checkEndToEnd(.all) }

    /// The FP16 models change a few logits; beats, bars, metre and key must still match the
    /// reference exactly. The voice decoder links each note to an earlier one by its affinities,
    /// so one changed affinity can move a run of notes to the other lane: it gets a looser bound.
    private func checkEndToEnd(_ units: MLComputeUnits) throws {
        let models = try CoreMLScoreModels(computeUnits: units, bundle: Bundle(for: SheetMusicEngine.self))
        let label = TranscriptionEngine.describe(units)
        for name in SheetMusicFixture.names {
            let fx = try SheetMusicFixture.load(name)
            let started = ContinuousClock.now
            let result = try SheetMusicPipeline.score(notes: fx.notes, pedals: fx.pedals, title: fx.title,
                                                      calibration: calibration(), runner: models)
            let elapsed = ContinuousClock.now - started
            let e = fx.expected
            let expectedNotes = e["notes"].array
            XCTAssertEqual(result.grid.beatsSec.count, e["beats_sec"].array.count, "\(name): beats")
            XCTAssertEqual(result.grid.downbeatIndices.count, e["downbeat_indices"].array.count, "\(name): bars")
            XCTAssertEqual(result.grid.metreSegments.map(\.timeSignature.description),
                           e["metre_segments"].array.map { $0["time_signature"].string }, "\(name): time signatures")
            XCTAssertEqual(result.keySegments.map { [$0.fifths, $0.startBar, $0.endBar] },
                           e["key_segments"].array.map { [$0[2].int, $0[0].int, $0[1].int] }, "\(name): keys")
            XCTAssertEqual(result.keyMode, e["key_mode"].string, "\(name): mode")
            XCTAssertEqual(result.notes.count, expectedNotes.count)
            var same: [String: Int] = [:]
            for (n, en) in zip(result.notes, expectedNotes) {
                if n.onsetQuarter == en["onset_quarter"].double { same["onset", default: 0] += 1 }
                if n.durationQuarter == en["duration_quarter"].double { same["duration", default: 0] += 1 }
                if n.staff == en["staff"].int { same["staff", default: 0] += 1 }
                if n.voice == en["voice"].int { same["voice", default: 0] += 1 }
                if n.step == en["step"].string && n.alter == en["alter"].int { same["spelling", default: 0] += 1 }
            }
            let total = Double(max(1, expectedNotes.count))
            print("[SheetMusic] Core ML end-to-end \(label) \(name): \(elapsed) beats \(result.grid.beatsSec.count)/\(e["beats_sec"].array.count) bars \(result.grid.downbeatIndices.count)/\(e["downbeat_indices"].array.count) agreement \(same.sorted { $0.key < $1.key }.map { "\($0.key) \(String(format: "%.3f", Double($0.value) / total))" })")
            for field in ["onset", "duration", "staff", "spelling"] {
                XCTAssertGreaterThanOrEqual(Double(same[field] ?? 0) / total, 0.97, "\(label) \(name): \(field) agreement")
            }
            XCTAssertGreaterThanOrEqual(Double(same["voice"] ?? 0) / total, 0.8, "\(label) \(name): voice agreement")
            let xml = MusicXMLWriter.document(for: result)
            try writeArtifact(xml, name: "\(name)-coreml-\(label).musicxml")
            try assertValidMusicXML(xml, name: name)
        }
    }

    // MARK: - Renderer

    /// The iOS 26.3.1 simulator runtime (23D8133, WebKit 8623.2.7.10.4) has a JavaScriptCore bug
    /// that kills web content processes at random and then often fails to launch new ones (WebKit
    /// bugs 303878, 304052, 304031; the 26.1 runtime and devices are unaffected). There, a web
    /// process failure skips the test; any other failure, and any failure elsewhere, still fails it.
    @MainActor
    private func onWorkingWebKit(_ body: @MainActor () async throws -> Void) async throws {
        do {
            try await body()
        } catch where Self.onBrokenSimulatorRuntime && Self.isWebProcessFailure(error) {
            throw XCTSkip("Web content process failed on the iOS 26.3.1 simulator runtime (JavaScriptCore bug): \(error)")
        }
    }

    private static var onBrokenSimulatorRuntime: Bool {
        #if targetEnvironment(simulator)
        let environment = ProcessInfo.processInfo.environment
        return environment["SIMULATOR_RUNTIME_BUILD_VERSION"] == "23D8133"
            || ProcessInfo.processInfo.operatingSystemVersionString.contains("23D8133")
        #else
        return false
        #endif
    }

    private static func isWebProcessFailure(_ error: Error) -> Bool {
        if let error = error as? WKError {
            return [.webContentProcessTerminated, .webViewInvalidated, .javaScriptResultTypeIsUnsupported].contains(error.code)
        }
        if let error = error as? ScorePDFError, case .loadFailed = error { return true }
        if (error as? URLError)?.code == .timedOut { return true }
        // What WebKit throws when it cannot launch a web content process.
        return String(describing: error).contains("InvalidTransition")
    }

    /// The bundled renderer draws a score from a MusicXML string with the network blocked, and
    /// the page cannot reach the network.
    @MainActor
    func testScorePageRendersOfflineAndCannotReachNetwork() async throws {
        try await onWorkingWebKit(checkScorePageRendersOffline)
    }

    @MainActor
    private func checkScorePageRendersOffline() async throws {
        let fx = try SheetMusicFixture.load("fixture")
        let page = try XCTUnwrap(ScoreWebView.pageURL)
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = .nonPersistent()
        try await ScoreWebView.blockNetwork(in: configuration.userContentController)
        let webView = WKWebView(frame: CGRect(x: 0, y: 0, width: 400, height: 800), configuration: configuration)
        let loaded = NavigationWaiter()
        webView.navigationDelegate = loaded
        webView.loadFileURL(page, allowingReadAccessTo: page.deletingLastPathComponent())
        try await loaded.wait()

        let svgs = try await webView.callAsyncJavaScript("return await renderScore(xml);", arguments: ["xml": fx.expectedMusicXML],
                                                        contentWorld: .page)
        XCTAssertGreaterThan((svgs as? Int) ?? 0, 0, "no SVG drawn")
        let notes = try await webView.callAsyncJavaScript("return document.querySelectorAll('#score .vf-stavenote').length;",
                                                         contentWorld: .page)
        XCTAssertGreaterThan((notes as? Int) ?? 0, 0, "no notes drawn")

        let fetchResult = try await webView.callAsyncJavaScript(
            "try { await fetch('https://example.com/'); return 'loaded'; } catch (e) { return 'blocked'; }", contentWorld: .page)
        XCTAssertEqual(fetchResult as? String, "blocked")
    }

    /// A tap on one note of a chord reports that note, not another member of the chord (they are
    /// drawn in one SVG group, so each is measured by its own notehead).
    @MainActor
    func testTapOnAChordNoteReportsThatNote() async throws {
        try await onWorkingWebKit(checkTapOnAChordNote)
    }

    @MainActor
    private func checkTapOnAChordNote() async throws {
        // Bar 1: a quarter rest, then C4 + C5 + G5 on beat 2, then a half rest.
        let xml = """
            <?xml version="1.0" encoding="UTF-8"?>
            <score-partwise version="3.1"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
            <part id="P1"><measure number="1"><attributes><divisions>1</divisions><key><fifths>0</fifths></key>
            <time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>
            <note><rest/><duration>1</duration><type>quarter</type></note>
            <note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration><type>quarter</type></note>
            <note><chord/><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><type>quarter</type></note>
            <note><chord/><pitch><step>G</step><octave>5</octave></pitch><duration>1</duration><type>quarter</type></note>
            <note><rest/><duration>2</duration><type>half</type></note>
            </measure></part></score-partwise>
            """
        let page = try XCTUnwrap(ScoreWebView.pageURL)
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = .nonPersistent()
        try await ScoreWebView.blockNetwork(in: configuration.userContentController)
        let webView = WKWebView(frame: CGRect(x: 0, y: 0, width: 600, height: 800), configuration: configuration)
        let loaded = NavigationWaiter()
        webView.navigationDelegate = loaded
        webView.loadFileURL(page, allowingReadAccessTo: page.deletingLastPathComponent())
        try await loaded.wait()
        _ = try await webView.callAsyncJavaScript("return await renderScore(xml);", arguments: ["xml": xml], contentWorld: .page)
        // Tap the centre of each notehead, bottom to top.
        let taps = try await webView.callAsyncJavaScript("""
            const chord = Array.from(document.querySelectorAll("#score .vf-stavenote"))
              .find((n) => n.querySelectorAll(".vf-notehead").length === 3);
            const heads = Array.from(chord.querySelectorAll(".vf-notehead"))
              .map((h) => h.getBoundingClientRect())
              .sort((a, b) => b.top - a.top);
            return heads.map((r) => {
              const m = tapMessageAt(r.left + r.width / 2 + window.scrollX, r.top + r.height / 2 + window.scrollY);
              return m ? [m.kind, m.measureIndex, m.quarter, m.pitch] : null;
            });
            """, contentWorld: .page)
        let messages = try XCTUnwrap(taps as? [Any])
        XCTAssertEqual(messages.count, 3, "\(messages)")
        let pitches = messages.compactMap { ($0 as? [Any])?[3] as? Int }
        XCTAssertEqual(pitches, [60, 72, 79], "\(messages)")
        for message in messages {
            let fields = try XCTUnwrap(message as? [Any])
            XCTAssertEqual(fields[0] as? String, "note")
            XCTAssertEqual(fields[1] as? Int, 0)
            XCTAssertEqual(fields[2] as? Double, 1)
        }
    }

    /// Taps name the drawing they were made on, and none is named while a new document is being
    /// drawn, so a tap on the outgoing score is never applied to its replacement.
    @MainActor
    func testTapsNameTheDrawingTheyWereMadeOn() async throws {
        try await onWorkingWebKit(checkTapRevision)
    }

    @MainActor
    private func checkTapRevision() async throws {
        let fx = try SheetMusicFixture.load("fixture")
        let page = try XCTUnwrap(ScoreWebView.pageURL)
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = .nonPersistent()
        try await ScoreWebView.blockNetwork(in: configuration.userContentController)
        let webView = WKWebView(frame: CGRect(x: 0, y: 0, width: 600, height: 800), configuration: configuration)
        let loaded = NavigationWaiter()
        webView.navigationDelegate = loaded
        webView.loadFileURL(page, allowingReadAccessTo: page.deletingLastPathComponent())
        try await loaded.wait()
        let before = try await webView.callAsyncJavaScript("return scoreRevision === null;", contentWorld: .page)
        XCTAssertEqual(before as? Bool, true)
        _ = try await webView.callAsyncJavaScript("return await renderScore(xml, 7);", arguments: ["xml": fx.expectedMusicXML],
                                                  contentWorld: .page)
        let drawn = try await webView.callAsyncJavaScript("return scoreRevision;", contentWorld: .page)
        XCTAssertEqual(drawn as? Int, 7)
        let next = try await webView.callAsyncJavaScript("""
            const drawing = renderScore(xml, 8);
            const during = scoreRevision;
            await drawing;
            return [during === null, scoreRevision];
            """, arguments: ["xml": fx.expectedMusicXML], contentWorld: .page)
        let values = try XCTUnwrap(next as? [Any])
        XCTAssertEqual(values.first as? Bool, true, "no drawing is named while one is being drawn")
        XCTAssertEqual(values.last as? Int, 8)
    }

    /// Review 3, finding 3: a drawing that never finishes (the page stopped responding) ends in the
    /// error state, which offers Try Again, instead of leaving editing disabled for good.
    @MainActor
    func testADrawingThatNeverFinishesFails() async throws {
        try await onWorkingWebKit(checkStalledRender)
    }

    @MainActor
    private func checkStalledRender() async throws {
        final class Reports { var errors: [String] = []; var rendered: [Int] = [] }
        let fx = try SheetMusicFixture.load("fixture")
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = .nonPersistent()
        configuration.userContentController.addUserScript(WKUserScript(
            source: "window.renderScore = () => new Promise(() => {});", injectionTime: .atDocumentEnd, forMainFrameOnly: true))
        let reports = Reports()
        let coordinator = ScoreWebView.Coordinator(onError: { reports.errors.append($0) })
        coordinator.onRendered = { reports.rendered.append($0) }
        coordinator.renderTimeout = .milliseconds(500)
        let webView = WKWebView(frame: CGRect(x: 0, y: 0, width: 600, height: 800), configuration: configuration)
        webView.navigationDelegate = coordinator
        coordinator.load(fx.expectedMusicXML, into: webView)
        let deadline = ContinuousClock.now + .seconds(20)
        while reports.errors.isEmpty && ContinuousClock.now < deadline { try await Task.sleep(for: .milliseconds(50)) }
        XCTAssertEqual(reports.errors, ["The score could not be drawn."])
        XCTAssertTrue(reports.rendered.isEmpty)
    }

    /// Review 3, finding 4: when the viewer's web content process ends, the screen is told nothing is
    /// drawn, so editing waits for the replacement viewer to draw the score.
    @MainActor
    func testEditingWaitsForTheRedrawAfterTheViewerStops() {
        var rendered: [Int] = []
        let coordinator = ScoreWebView.Coordinator(onError: { _ in })
        coordinator.onRendered = { rendered.append($0) }
        coordinator.webViewWebContentProcessDidTerminate(WKWebView(frame: .zero))
        XCTAssertEqual(rendered, [ScoreWebView.nothingDrawn])
        XCTAssertLessThan(ScoreWebView.nothingDrawn, 0, "never a sheet revision")
    }

    /// A long title wraps (or shrinks) to stay inside a phone-width view instead of running off both edges.
    @MainActor
    func testLongTitleFitsOnPhoneWidth() async throws {
        try await onWorkingWebKit(checkLongTitleFits)
    }

    @MainActor
    private func checkLongTitleFits() async throws {
        let fx = try SheetMusicFixture.load("fixture")
        let title = "Chopin - Nocturne in E Flat Major (Op. 9 No. 2)"
        let xml = fx.expectedMusicXML.replacingOccurrences(
            of: "<work-title>\(fx.title)</work-title>", with: "<work-title>\(title)</work-title>")
        XCTAssertNotEqual(xml, fx.expectedMusicXML)
        let page = try XCTUnwrap(ScoreWebView.pageURL)
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = .nonPersistent()
        let webView = WKWebView(frame: CGRect(x: 0, y: 0, width: 402, height: 800), configuration: configuration)
        let loaded = NavigationWaiter()
        webView.navigationDelegate = loaded
        webView.loadFileURL(page, allowingReadAccessTo: page.deletingLastPathComponent())
        try await loaded.wait()
        _ = try await webView.callAsyncJavaScript("return await renderScore(xml);", arguments: ["xml": xml], contentWorld: .page)
        // The title is the first page label: one <text> per line, above the first staff.
        let extent = try await webView.callAsyncJavaScript("""
            const svg = document.querySelector("#score svg");
            const box = svg.getBoundingClientRect();
            const lines = Array.from(svg.querySelectorAll("text")).filter((t) => ["Chopin", "Nocturne", "Major"].some((w) => t.textContent.includes(w)));
            return lines.map((t) => { const r = t.getBoundingClientRect(); return [r.left - box.left, r.right - box.left, r.top - box.top, box.width, t.textContent]; });
            """, contentWorld: .page) as? [[Any]]
        let lines = try XCTUnwrap(extent)
        XCTAssertGreaterThan(lines.count, 1, "title should wrap: \(lines)")
        XCTAssertEqual(lines.compactMap { $0[4] as? String }.joined(separator: " ")
            .split(separator: " ").joined(separator: " "), "Chopin Nocturne in E Flat Major (Op. 9 No. 2)")
        for line in lines {
            let left = try XCTUnwrap(line[0] as? Double), right = try XCTUnwrap(line[1] as? Double)
            let top = try XCTUnwrap(line[2] as? Double), width = try XCTUnwrap(line[3] as? Double)
            XCTAssertGreaterThanOrEqual(left, 0, "\(line)")
            XCTAssertLessThanOrEqual(right, width, "\(line)")
            XCTAssertGreaterThanOrEqual(top, 0, "\(line)")
        }
    }

    // MARK: - Export

    /// The fixture exports as vector PDF pages of the right paper size: titled, numbered, and
    /// paginated the same way every time.
    @MainActor
    func testFixturePDFIsPaginatedVectorPages() async throws {
        try await onWorkingWebKit(checkFixturePDF)
    }

    @MainActor
    private func checkFixturePDF() async throws {
        let fx = try SheetMusicFixture.load("fixture")
        for paper in PaperSize.allCases {
            let pdf = try await ScorePDFRenderer.pdf(document: fx.expectedMusicXML, title: fx.title, paper: paper)
            let document = try XCTUnwrap(PDFDocument(data: pdf.data))
            print("[SheetMusic] fixture PDF \(paper.rawValue): pages=\(pdf.pageCount) bytes=\(pdf.data.count)")
            XCTAssertGreaterThanOrEqual(pdf.pageCount, 1)
            XCTAssertEqual(document.pageCount, pdf.pageCount)
            XCTAssertEqual(pdf.pageCount, paper == .a4 ? 1 : 2, "\(paper): page count changed")
            XCTAssertGreaterThan(pdf.data.count, 20_000, "\(paper): suspiciously small")
            XCTAssertEqual(document.documentAttributes?[PDFDocumentAttribute.titleAttribute] as? String, fx.title)
            for index in 0..<document.pageCount {
                let page = try XCTUnwrap(document.page(at: index))
                let bounds = page.bounds(for: .mediaBox)
                XCTAssertEqual(bounds.width, paper.points.width, accuracy: 0.5)
                XCTAssertEqual(bounds.height, paper.points.height, accuracy: 0.5)
                // Vector output keeps text as text: the measure numbers and the page number.
                let text = page.string ?? ""
                let words = text.split(whereSeparator: \.isWhitespace)
                XCTAssertTrue(words.contains("\(index + 1)"), "page \(index + 1): \(text)")
                // Not just the page number the composer adds: the score's own text (measure numbers) too.
                XCTAssertGreaterThan(words.count, 1, "page \(index + 1) looks blank: \(text)")
                if index == 0 { XCTAssertTrue(text.contains(fx.title), "title missing: \(text)") }
            }
            let again = try await ScorePDFRenderer.pdf(document: fx.expectedMusicXML, title: fx.title, paper: paper)
            XCTAssertEqual(again.pageCount, pdf.pageCount)
        }
    }

    /// A score as dense as the largest one in the test library (La Campanella: 175 measures,
    /// 6,731 notes, 1.9 MB of MusicXML) draws on screen while its PDF is exported in a second
    /// web view at the same time, as when Share > PDF is tapped right away.
    /// Like the app, it tries once more if a web content process dies (see `onWorkingWebKit`).
    @MainActor
    func testLargeScoreRendersOnScreenWhileExportingPDF() async throws {
        let xml = Self.syntheticScore(measures: 260)
        XCTAssertGreaterThan(xml.utf8.count, 1_000_000)
        try await onWorkingWebKit {
            do {
                try await checkLargeScore(xml)
            } catch where Self.isWebProcessFailure(error) {
                print("[SheetMusic] large score attempt failed (\(error.localizedDescription)); retrying once")
                try await Task.sleep(for: .seconds(1))
                try await checkLargeScore(xml)
            }
        }
    }

    @MainActor
    private func checkLargeScore(_ xml: String) async throws {
        let page = try XCTUnwrap(ScoreWebView.pageURL)
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = .nonPersistent()
        try await ScoreWebView.blockNetwork(in: configuration.userContentController)
        let webView = WKWebView(frame: CGRect(x: 0, y: 0, width: 1032, height: 1300), configuration: configuration)
        let loaded = NavigationWaiter()
        webView.navigationDelegate = loaded
        webView.loadFileURL(page, allowingReadAccessTo: page.deletingLastPathComponent())
        try await loaded.wait()

        // A child task, so a failed attempt cancels and awaits its export before the retry.
        async let exported = ScorePDFRenderer.pdf(document: xml, title: "Large", paper: .a4)
        let svgs = try await webView.callAsyncJavaScript("return await renderScore(xml);", arguments: ["xml": xml],
                                                         contentWorld: .page)
        let pdf = try await exported
        XCTAssertEqual(svgs as? Int, 1)
        let notes = try await webView.callAsyncJavaScript("return document.querySelectorAll('#score .vf-stavenote').length;",
                                                         contentWorld: .page)
        XCTAssertGreaterThan((notes as? Int) ?? 0, 260 * 16, "notes missing on screen")
        print("[SheetMusic] large PDF: pages=\(pdf.pageCount) bytes=\(pdf.data.count)")
        XCTAssertGreaterThan(pdf.pageCount, 20)
        XCTAssertEqual(PDFDocument(data: pdf.data)?.pageCount, pdf.pageCount)
    }

    /// A two-staff 4/4 piano score: sixteenths with accidentals over three-note quarter chords,
    /// 28 notes a measure.
    static func syntheticScore(measures: Int) -> String {
        var out = """
            <?xml version="1.0" encoding="UTF-8"?>
            <!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">
            <score-partwise version="4.0"><work><work-title>Large</work-title></work>
            <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list><part id="P1">

            """
        let steps = ["C", "D", "E", "F", "G", "A", "B"]
        func note(_ index: Int, octave: Int, duration: Int, type: String, staff: Int, chord: Bool = false) -> String {
            let alter = index % 5 == 0 ? "<alter>1</alter>" : ""
            let accidental = index % 5 == 0 ? "<accidental>sharp</accidental>" : ""
            return "<note>\(chord ? "<chord/>" : "")<pitch><step>\(steps[index % 7])</step>\(alter)<octave>\(octave)</octave></pitch>"
                + "<duration>\(duration)</duration><voice>\(staff)</voice><type>\(type)</type>\(accidental)<staff>\(staff)</staff></note>"
        }
        for m in 1...measures {
            out += "<measure number=\"\(m)\">"
            if m == 1 {
                out += "<attributes><divisions>4</divisions><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time>"
                    + "<staves>2</staves><clef number=\"1\"><sign>G</sign><line>2</line></clef><clef number=\"2\"><sign>F</sign><line>4</line></clef></attributes>"
            }
            for i in 0..<16 { out += note(m * 3 + i, octave: 5 + (i / 8), duration: 1, type: "16th", staff: 1) }
            out += "<backup><duration>16</duration></backup>"
            for i in 0..<4 {
                for (k, step) in [0, 2, 4].enumerated() {
                    out += note(m + i + step, octave: 3, duration: 4, type: "quarter", staff: 2, chord: k > 0)
                }
            }
            out += "</measure>\n"
        }
        return out + "</part></score-partwise>\n"
    }

    func testExportFileNamesAndTypes() {
        XCTAssertEqual(SheetMusicPDFExport(title: "Chopin: Nocturne / Op. 9", document: "").fileName, "Chopin- Nocturne - Op. 9.pdf")
        XCTAssertEqual(MusicXMLExport(title: "...", document: "").fileName, "Transcription.musicxml")
        XCTAssertEqual(MusicXMLExport.contentType.identifier, "com.recordare.musicxml.uncompressed")
        XCTAssertEqual(UTType(filenameExtension: "musicxml")?.identifier, "com.recordare.musicxml.uncompressed")
        XCTAssertTrue(MusicXMLExport.contentType.conforms(to: .xml))
        XCTAssertEqual(MusicXMLExport.contentType.preferredFilenameExtension, "musicxml")
        XCTAssertEqual(PaperSize.preferred(for: Locale(identifier: "en_US")), .letter)
        XCTAssertEqual(PaperSize.preferred(for: Locale(identifier: "en_CA")), .letter)
        XCTAssertEqual(PaperSize.preferred(for: Locale(identifier: "da_DK")), .a4)
        XCTAssertEqual(PaperSize.preferred(for: Locale(identifier: "en_GB")), .a4)
    }

    // MARK: - MusicXML validity

    /// Well-formed XML whose every measure fills exactly its time signature in each voice, with
    /// balanced ties and pedals (the invariants `validate_musicxml` checks).
    private func assertValidMusicXML(_ xml: String, name: String) throws {
        let checker = MusicXMLChecker()
        let parser = XMLParser(data: Data(xml.utf8))
        parser.delegate = checker
        XCTAssertTrue(parser.parse(), "\(name): MusicXML is not well-formed: \(String(describing: parser.parserError))")
        XCTAssertEqual(checker.tieStarts, checker.tieStops, "\(name): ties")
        XCTAssertEqual(checker.pedalStarts, checker.pedalStops, "\(name): pedals")
        XCTAssertGreaterThan(checker.notes, 0, "\(name): notes")
        XCTAssertTrue(checker.badMeasures.isEmpty, "\(name): measures with wrong voice durations: \(checker.badMeasures)")
    }
}

/// Counts ties/pedals and checks each voice of each measure sums to the measure length.
private final class MusicXMLChecker: NSObject, XMLParserDelegate {
    var tieStarts = 0, tieStops = 0, pedalStarts = 0, pedalStops = 0, notes = 0
    var badMeasures: [String] = []

    private var divisions = 24
    private var beats = 4, beatType = 4
    private var measureNumber = ""
    private var implicit = false
    private var position = 0
    private var voiceTotals: [Int: Int] = [:]
    private var path: [String] = []
    private var text = ""
    private var inNote = false, isChord = false, isRest = false
    private var noteDuration = 0, noteVoice = 0
    private var inBackup = false

    func parser(_ parser: XMLParser, didStartElement name: String, namespaceURI: String?, qualifiedName: String?,
                attributes: [String: String] = [:]) {
        path.append(name)
        text = ""
        switch name {
        case "measure":
            measureNumber = attributes["number"] ?? "?"
            implicit = attributes["implicit"] == "yes"
            voiceTotals = [:]
        case "note":
            inNote = true; isChord = false; isRest = false; noteDuration = 0; noteVoice = 0
        case "chord": isChord = true
        case "rest": isRest = true
        case "backup": inBackup = true
        case "tie" where attributes["type"] == "start": tieStarts += 1
        case "tie" where attributes["type"] == "stop": tieStops += 1
        case "pedal" where attributes["type"] == "start": pedalStarts += 1
        case "pedal" where attributes["type"] == "stop": pedalStops += 1
        default: break
        }
    }

    func parser(_ parser: XMLParser, foundCharacters string: String) { text += string }

    func parser(_ parser: XMLParser, didEndElement name: String, namespaceURI: String?, qualifiedName: String?) {
        let value = text.trimmingCharacters(in: .whitespacesAndNewlines)
        switch name {
        case "divisions": divisions = Int(value) ?? divisions
        case "beats": beats = Int(value) ?? beats
        case "beat-type": beatType = Int(value) ?? beatType
        case "duration" where inNote: noteDuration = Int(value) ?? 0
        case "voice" where inNote: noteVoice = Int(value) ?? 0
        case "backup": inBackup = false
        case "note":
            inNote = false
            if !isRest { notes += 1 }
            if !isChord { voiceTotals[noteVoice, default: 0] += noteDuration }
        case "measure":
            let expected = beats * divisions * 4 / beatType
            for (voice, total) in voiceTotals where implicit ? total > expected : total != expected {
                badMeasures.append("m\(measureNumber) v\(voice): \(total)/\(expected)")
            }
        default: break
        }
        path.removeLast()
        text = ""
    }
}

/// Resumes once a web view finishes (or fails) its navigation.
@MainActor
private final class NavigationWaiter: NSObject, WKNavigationDelegate {
    private var continuation: CheckedContinuation<Void, Error>?
    private var result: Result<Void, Error>?

    /// Times out because WebKit calls no delegate method when a web content process fails to launch.
    func wait() async throws {
        if let result { return try result.get() }
        let timeout = Task { [weak self] in
            try? await Task.sleep(for: ScoreWebView.Coordinator.loadTimeout)
            if !Task.isCancelled { self?.finish(.failure(URLError(.timedOut))) }
        }
        defer { timeout.cancel() }
        try await withCheckedThrowingContinuation { continuation = $0 }
    }

    /// Simulator runtimes with the JavaScriptCore pointer bug kill web content processes at
    /// random (iOS 26.3.1 simulator, WebKit 8623.2.7.10.4).
    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        finish(.failure(WKError(.webContentProcessTerminated)))
    }

    private func finish(_ r: Result<Void, Error>) {
        guard result == nil else { return }
        result = r
        continuation?.resume(with: r)
        continuation = nil
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) { finish(.success(())) }
    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) { finish(.failure(error)) }
    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        finish(.failure(error))
    }
}
