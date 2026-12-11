//
//  SheetMusicTests.swift
//  PianoTranscriberTests
//
//  Parity of the Swift port of the midi-to-score v0.3.0 scorer against reference outputs produced by
//  the Python pipeline (`tools/sheet-music/make_reference.py`: `score_piece_m2` with the BeatMetre
//  refiner, `topk_rerank=1` and silence trimming, then `build_musicxml_tree(auto_clefs=True)`).
//  Fixtures live in `Fixtures/SheetMusic/<name>/`: `input.json` (notes, pedals and the input mode:
//  sustain-extended or key-release offsets), `expected.json` (beat grid, key/tempo segments,
//  quantised notes), `expected.musicxml`, `stages.{json,f64z}` (every glue stage's inputs and
//  outputs) and `recordings.{json,f32z}` (every network window's inputs and JAX outputs).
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
    func has(_ key: String) -> Bool { if case .object(let o) = self { return o[key] != nil }; return false }
    var keys: [String] { if case .object(let o) = self { return o.keys.sorted() }; return [] }
    var double: Double {
        if case .number(let d) = self { return d }
        if case .bool(let b) = self { return b ? 1 : 0 }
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

    /// Sustain-extended input (audio-to-midi v0.4.0 transcriptions, MIDI sounding lengths).
    static let sustainExtendedNames = ["fixture", "waltz_3_4", "jig_6_8", "etude_4_4", "modulation_4_4",
                                       "pickup_4_4", "lead_in_4_4", "sections_4_4"]
    /// Key-release input with CC64 pedals (audio-to-midi v0.5.0 `--finger-release`, MIDI key-up times).
    static let keyReleaseNames = ["waltz_3_4_fr", "etude_4_4_fr", "modulation_4_4_fr", "fixture_fr"]
    static let names = sustainExtendedNames + keyReleaseNames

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

    private static let cacheLock = NSLock()
    nonisolated(unsafe) private static var cache: [String: SheetMusicFixture] = [:]

    /// Loaded once per test run (the larger fixtures take a while to decode).
    static func load(_ name: String) throws -> SheetMusicFixture {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        if let fx = cache[name] { return fx }
        func inflate<T>(_ file: String, _: T.Type) throws -> [T] {
            let raw = try (Data(contentsOf: url("\(name)/\(file)")) as NSData).decompressed(using: .zlib) as Data
            return raw.withUnsafeBytes { Array($0.bindMemory(to: T.self)) }
        }
        let fx = SheetMusicFixture(
            name: name, input: try json("\(name)/input.json"), expected: try json("\(name)/expected.json"),
            stages: try json("\(name)/stages.json"), recordings: try json("\(name)/recordings.json"),
            expectedMusicXML: try String(contentsOf: url("\(name)/expected.musicxml"), encoding: .utf8),
            blob64: try inflate("stages.f64z", Double.self), blob32: try inflate("recordings.f32z", Float.self))
        cache[name] = fx
        return fx
    }

    var title: String { input["title"].string }

    /// The input mode the reference was scored in.
    var offsets: NoteOffsets {
        switch input["input_mode"].string {
        case "finger_release": .keyRelease
        case "sustain_extended": .sustainExtended
        case let mode: fatalError("unknown input mode \(mode)")
        }
    }

    var scorerInput: ScorerInput { ScorerInput(notes: Self.notes(input["notes"]), pedals: Self.pedals(input["pedals"]), offsets: offsets) }

    /// The trimmed, sorted work notes and pedals every stage after `trim` receives.
    var workNotes: [ScorerNote] { Self.notes(stages["trim"]["notes"]) }
    var workPedals: [ScorerPedal] { Self.pedals(stages["trim"]["pedals"]) }

    static func notes(_ v: JSONValue) -> [ScorerNote] {
        v.array.map {
            ScorerNote(id: $0["id"].string, onset: $0["onset"].double, offset: $0["offset"].double,
                       pitch: $0["pitch"].int, velocity: $0["velocity"].int)
        }
    }

    static func pedals(_ v: JSONValue) -> [ScorerPedal] {
        v.array.map { ScorerPedal(onset: $0["onset"].double, offset: $0["offset"].double, value: $0["value"].double) }
    }

    /// A float64 glue-stage array (`stages.f64z`) by the name its stage entry holds.
    func f64(_ ref: JSONValue) -> [Double] {
        let a = stages["arrays"][ref.string]
        let o = a["offset"].int, n = a["shape"].array.reduce(1) { $0 * $1.int }
        return Array(blob64[o..<(o + n)])
    }

    func f64Shape(_ ref: JSONValue) -> [Int] { stages["arrays"][ref.string]["shape"].array.map(\.int) }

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

    /// The stitched Model 1 emissions as recorded (float32 values widened exactly).
    var emissions: BeatEmissions {
        let e = stages["emissions"]
        func f(_ k: String) -> [Float] { f64(e[k]).map { Float($0) } }
        return BeatEmissions(frames: f64Shape(e["event_probs"])[0], tokens: f64Shape(e["grouping_logits"])[0],
                             eventLogits: f("event_logits"), eventProbs: f("event_probs"), ibiProbs: f("ibi_probs"),
                             phaseSC: f("phase_sc"), subframe: f("subframe"), subbeatProbs: f("subbeat_probs"),
                             groupingLogits: f("grouping_logits"), writtenTSLogits: f("written_ts_logits"),
                             tsChangeProbs: f("ts_change_probs"))
    }

    var m1Inputs: BeatMetreM1Inputs {
        let em = emissions
        return BeatMetreM1Inputs(frameCount: em.frames, eventProbs: em.eventProbs, tokenCount: em.tokens,
                                 groupingLogits: em.groupingLogits, writtenTSLogits: em.writtenTSLogits,
                                 tsChangeProbs: em.tsChangeProbs, subbeatProbs: em.subbeatProbs, ibiProbs: em.ibiProbs)
    }

    /// The recorded BeatMetre predictions (`bm_predict`).
    var beatMetrePredictions: BeatMetrePredictions {
        let p = stages["bm_predict"]
        func f(_ k: String) -> [Float] { f64(p[k]).map { Float($0) } }
        let db = f("downbeat_logits")
        return BeatMetrePredictions(beatCount: db.count, downbeatLogits: db, downbeatProbs: f("downbeat_probs"),
                                    groupingLogits: f("grouping_logits"), groupingProbs: f("grouping_probs"),
                                    writtenTSLogits: f("written_ts_logits"), writtenTSProbs: f("written_ts_probs"),
                                    octaveLogits: f("octave_logits"), octaveProbs: f("octave_probs"))
    }

    /// A recorded grid stage (`grid_reconciled`, `grid_prepended`, `grid_refined`, `m2_effective_grid`,
    /// `grid_final`) with the numeric entries of its `debug` dict.
    func grid(_ stage: String) -> BeatGrid {
        let g = stages[stage]
        let debug = Self.debug(g["debug"])
        var grid = BeatGrid(beatsSec: f64(g["beats_sec"]), downbeatIndices: g["downbeat_indices"].array.map(\.int),
                            metreSegments: Self.segments(g["metre_segments"]), pickupBeats: g["pickup_beats"].int,
                            tempoBPMMedian: g["tempo_bpm_median"].double, beatConfidences: f64(g["beat_confidences"]),
                            dpScore: debug["dp_score"] ?? 0, numCandidates: Int(debug["num_candidates"] ?? 0))
        grid.debug = debug
        return grid
    }

    /// Numeric entries of a recorded `debug` dict ("nan", "inf", "-inf" are non-finite numbers).
    static func debug(_ v: JSONValue) -> [String: Double] {
        var out: [String: Double] = [:]
        for k in v.keys {
            switch v[k] {
            case .number(let d): out[k] = d
            case .string("nan"): out[k] = .nan
            case .string("inf"): out[k] = .infinity
            case .string("-inf"): out[k] = -.infinity
            default: break
            }
        }
        return out
    }

    static func segments(_ v: JSONValue) -> [MetreSegment] {
        v.array.map {
            MetreSegment(startBar: $0["start_bar"].int, endBar: $0["end_bar"].int, pulseGroupingID: $0["pulse_grouping_id"].int,
                         writtenTSID: $0["written_ts_id"].int, quartersPerBeat: $0["quarters_per_beat"].double,
                         runnerUpTSID: $0["runner_up_ts_id"].optionalInt, tsMargin: $0["ts_margin"].double)
        }
    }

    static func qnotes(_ v: JSONValue) -> [QuantizedNote] {
        v.array.map { q in
            QuantizedNote(id: q["id"].string, pitch: q["pitch"].int, onsetSec: q["onset_sec"].double, offsetSec: q["offset_sec"].double,
                          velocity: q["velocity"].int, onsetBeat: q["onset_beat"].double, durationBeat: q["duration_beat"].double,
                          onsetQuarter: q["onset_quarter"].double, durationQuarter: q["duration_quarter"].double,
                          measure: q["measure"].int, beatInMeasure: q["beat_in_measure"].double, subdivision: q["subdivision"].int,
                          staff: q["staff"].int, voice: q["voice"].int, step: q["step"].string, alter: q["alter"].int,
                          octave: q["octave"].int, underPedal: q["under_pedal"].bool, isGrace: q["is_grace"].bool)
        }
    }

    /// `beat_modes`: beat index -> ternary.
    static func beatModes(_ v: JSONValue) -> [Int: Bool] {
        var out: [Int: Bool] = [:]
        for k in v.keys { out[Int(k)!] = v[k].string == "ternary" }
        return out
    }

    static func keySegments(_ v: JSONValue) -> [KeySegment] {
        v.array.map { KeySegment(startBar: $0[0].int, endBar: $0[1].int, fifths: $0[2].int, mode: $0[3].string) }
    }

    static func pedalLines(_ v: JSONValue) -> [PedalLine] {
        v.array.map {
            PedalLine(onsetBeat: $0["onset_beat"].double, offsetBeat: $0["offset_beat"].double,
                      onsetQuarter: $0["onset_quarter"].double, offsetQuarter: $0["offset_quarter"].double)
        }
    }

    static func tempoSegments(_ v: JSONValue) -> [TempoSegment] {
        v.array.map { TempoSegment(startBar: $0[0].int, endBar: $0[1].int, bpm: $0[2].double) }
    }

    static func clefSegments(_ v: JSONValue) -> [Int: [MusicXMLWriter.ClefSegment]] {
        var out: [Int: [MusicXMLWriter.ClefSegment]] = [:]
        for k in v.keys {
            out[Int(k)!] = v[k].array.map {
                MusicXMLWriter.ClefSegment(startBar: $0[0].int, endBar: $0[1].int, clef: MusicXMLWriter.Clef(rawValue: $0[2].string)!)
            }
        }
        return out
    }

    /// The `ScoreResult` `score_piece_m2` returned (`expected.json`).
    var expectedResult: ScoreResult { Self.result(expected, title: title) }

    /// A `ScoreResult` from `expected.json`'s schema (also the writer-only cases in `notation_cases/`).
    static func result(_ e: JSONValue, title: String) -> ScoreResult {
        let grid = BeatGrid(beatsSec: e["beats_sec"].array.map(\.double), downbeatIndices: e["downbeat_indices"].array.map(\.int),
                            metreSegments: segments(e["metre_segments"]), pickupBeats: e["pickup_beats"].int,
                            tempoBPMMedian: e["tempo_bpm_median"].double, beatConfidences: e["beat_confidences"].array.map(\.double))
        var r = ScoreResult(grid: grid, keyFifths: e["key_fifths"].int, keyMode: e["key_mode"].string, notes: qnotes(e["notes"]),
                            pedalLines: pedalLines(e["pedal_lines"]), title: title, composer: "",
                            pickupQuarters: e["pickup_quarters"].double)
        r.keySegments = keySegments(e["key_segments"])
        r.tempoSegments = tempoSegments(e["tempo_segments"])
        r.metreQPBSegments = e["metre_qpb_segments"].array.map { ($0[0].int, $0[1].int, $0[2].double) }
        r.trimOffsetSec = e["trim_offset_sec"].double
        r.scaleProbs = e["scale_probs"].array.map { Float($0.double) }
        return r
    }
}

/// Element-wise comparison summary of two float arrays (NaN equals NaN; -0.0 does not equal 0.0, as numpy
/// keeps the sign of a zero through `clip` and the models see it).
private struct Diff: CustomStringConvertible {
    var count = 0
    var mismatches = 0
    var lengthsDiffer = false
    var maxAbs = 0.0

    init<T: BinaryFloatingPoint>(_ a: [T], _ b: [T]) {
        lengthsDiffer = a.count != b.count
        count = min(a.count, b.count)
        for i in 0..<count where !((a[i] == b[i] && a[i].sign == b[i].sign) || (a[i].isNaN && b[i].isNaN)) {
            mismatches += 1
            maxAbs = max(maxAbs, abs(Double(a[i]) - Double(b[i])))
        }
    }

    var exact: Bool { mismatches == 0 && !lengthsDiffer }
    var description: String { (lengthsDiffer ? "length differs; " : "") + "\(mismatches)/\(count) differ, max |Δ| \(maxAbs)" }
}

private func sameDebug(_ a: [String: Double], _ b: [String: Double]) -> Bool {
    a.count == b.count && a.allSatisfy { k, v in b[k].map { $0 == v || ($0.isNaN && v.isNaN) } ?? false }
}

/// Replays the recorded JAX outputs window by window and records where the Swift-built inputs
/// differ from the inputs the Python pipeline fed the models.
private final class ReplayRunner: ScoreModelRunner, @unchecked Sendable {
    let fixture: SheetMusicFixture
    var calls: [String: Int] = [:]
    var inputDiffs: [String] = []
    /// The inputs each network received, by kind.
    var received: [String: [(x: [Float], mask: [Float])]] = [:]

    init(_ fixture: SheetMusicFixture) { self.fixture = fixture }

    private func next(_ kind: String, _ inputs: [(String, [Float])]) -> JSONValue {
        let i = calls[kind, default: 0]
        calls[kind] = i + 1
        received[kind, default: []].append((inputs[0].1, inputs[1].1))
        let windows = fixture.windows(kind)
        guard i < windows.count else {
            inputDiffs.append("\(kind)[\(i)]: no such window")
            return windows[windows.count - 1]
        }
        let w = windows[i]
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
    func testReplayParityPickup() throws { try checkReplayParity("pickup_4_4") }
    func testReplayParityLeadIn() throws { try checkReplayParity("lead_in_4_4") }
    func testReplayParitySections() throws { try checkReplayParity("sections_4_4") }
    func testReplayParityWaltzKeyRelease() throws { try checkReplayParity("waltz_3_4_fr") }
    func testReplayParityEtudeKeyRelease() throws { try checkReplayParity("etude_4_4_fr") }
    func testReplayParityModulationKeyRelease() throws { try checkReplayParity("modulation_4_4_fr") }
    func testReplayParityFixtureKeyRelease() throws { try checkReplayParity("fixture_fr") }

    /// Given the same model outputs, every stage, the score and the MusicXML bytes are identical
    /// to the Python reference, with the fixture's input mode.
    private func checkReplayParity(_ name: String) throws {
        let fx = try SheetMusicFixture.load(name)
        let st = fx.stages
        let runner = ReplayRunner(fx)
        let trace = SheetMusicTrace()
        let started = ContinuousClock.now
        let result = try SheetMusicPipeline.score(fx.scorerInput, title: fx.title, calibration: calibration(), runner: runner,
                                                  trace: trace)
        let elapsed = ContinuousClock.now - started
        let e = fx.expected

        // Model inputs: every window, bit for bit.
        for kind in ["m1", "bm", "m2_pass1", "m2_pass2"] {
            XCTAssertEqual(runner.calls[kind, default: 0], fx.windows(kind).count, "\(name): \(kind) windows")
        }
        XCTAssertEqual(runner.inputDiffs, [], "\(name): model inputs differ")

        // Silence trimming, frame features and stitched Model 1 emissions.
        XCTAssertEqual(trace.trimOffsetSec, st["trim"]["trim_offset_sec"].double, "\(name): trim offset")
        XCTAssertEqual(trace.workNotes, fx.workNotes, "\(name): work notes")
        XCTAssertEqual(st["m1_frames"]["kwargs"]["offset_semantics"].double, fx.offsets.semantics, "\(name): input mode")
        let frames = try XCTUnwrap(trace.beatTrackerFeatures)
        let framesDiff = Diff(frames.values, fx.f64(st["m1_frames"]["x"]).map { Float($0) })
        XCTAssertTrue(framesDiff.exact, "\(name): m1 frames \(framesDiff)")
        let em = try XCTUnwrap(trace.emissions)
        let refEm = st["emissions"]
        let emissions: [(String, [Float])] = [
            ("event_logits", em.eventLogits), ("event_probs", em.eventProbs), ("ibi_probs", em.ibiProbs),
            ("phase_sc", em.phaseSC), ("subframe", em.subframe), ("subbeat_probs", em.subbeatProbs),
            ("grouping_logits", em.groupingLogits), ("written_ts_logits", em.writtenTSLogits),
            ("ts_change_probs", em.tsChangeProbs),
        ]
        for (head, got) in emissions {
            let d = Diff(got.map(Double.init), fx.f64(refEm[head]))
            XCTAssertTrue(d.exact, "\(name): emissions \(head) \(d)")
        }

        // Grids: reconciled, opening beats prepended, BeatMetre-refined (trimmed time).
        try assertGrid(XCTUnwrap(trace.reconciledGrid), fx.grid("grid_reconciled"), "\(name) reconciled")
        try assertGrid(XCTUnwrap(trace.prependedGrid), fx.grid("grid_prepended"), "\(name) prepended")
        let bmFeatures = try XCTUnwrap(trace.beatMetreFeatures)
        let bmDiff = Diff(bmFeatures.values, fx.f64(st["bm_features"]["x"]).map { Float($0) })
        XCTAssertTrue(bmDiff.exact, "\(name): BeatMetre features \(bmDiff)")
        try assertPredictions(XCTUnwrap(trace.beatMetre), fx.beatMetrePredictions, name)
        try assertGrid(XCTUnwrap(trace.refinedGrid), fx.grid("grid_refined"), "\(name) refined")

        // Model 2: onsets, lead shift, effective grid, staves, stitched Pass-2 heads, durations.
        let m2 = try XCTUnwrap(trace.noteRefiner)
        let od = st["m2_onset_decode"]
        XCTAssertEqual(m2.onsets.onsetBeats, fx.f64(od["onset_beats"]), "\(name): raw onsets")
        XCTAssertEqual(m2.onsets.isGrace, fx.f64(od["is_grace"]).map { $0 != 0 }, "\(name): grace notes")
        XCTAssertEqual(m2.onsets.onsetClasses, fx.f64(od["onset_classes"]).map { Int($0) }, "\(name): onset classes")
        XCTAssertEqual(m2.onsets.beatIsTernary, SheetMusicFixture.beatModes(od["beat_modes"]), "\(name): beat modes")
        let ls = st["m2_lead_shift"]
        XCTAssertEqual(m2.leadShift.leadShift, ls["lead_shift"].int, "\(name): lead shift")
        XCTAssertEqual(m2.leadShift.onsetBeats, fx.f64(ls["onset_beats"]), "\(name): shifted onsets")
        XCTAssertEqual(m2.leadShift.beatIsTernary, SheetMusicFixture.beatModes(ls["beat_modes"]), "\(name): shifted beat modes")
        assertGrid(m2.grid, fx.grid("m2_effective_grid"), "\(name) effective")
        XCTAssertEqual(m2.staffIDs, fx.f64(st["m2_staves"]["staff_ids"]).map { Int($0) }, "\(name): staves")
        XCTAssertEqual(m2.keyFifths, st["m2_key"]["fifths"].int, "\(name): Pass-2 key")
        XCTAssertEqual(m2.keyMode, st["m2_key"]["mode"].string, "\(name): Pass-2 mode")
        let cp = st["m2_coupled"]
        XCTAssertTrue(Diff(m2.pass2.voiceSpec, fx.f64(cp["acc_v_spec"])).exact, "\(name): voice spec")
        XCTAssertTrue(Diff(m2.pass2.voiceLookbackLogp.map(Double.init), fx.f64(cp["voice_lookback_logp"])).exact,
                      "\(name): voice look-back")
        XCTAssertEqual(cp["kwargs"]["offset_semantics"].double, fx.offsets.semantics, "\(name): duration decoder input mode")
        let dc = st["m2_dur_candidates"]
        XCTAssertEqual(m2.coupled.candidates.topKClasses, fx.f64(dc["top_k_classes"]).map { Int($0) }, "\(name): duration candidates")
        XCTAssertEqual(m2.coupled.candidates.topKScores, fx.f64(dc["top_k_scores"]), "\(name): duration candidate scores")
        XCTAssertEqual(m2.coupled.voicePasses, st["m2_voice_passes"].array.map { $0["voices"].array.map(\.int) }, "\(name): voice passes")
        XCTAssertEqual(m2.coupled.laneRefines.map(\.durationQuarters),
                       st["m2_lane_refines"].array.map { $0["duration_quarters"].array.map(\.double) }, "\(name): lane refinements")
        XCTAssertEqual(m2.durations.durationQuarters, fx.f64(cp["duration_quarters"]), "\(name): durations")
        XCTAssertEqual(m2.durations.isGrace, fx.f64(cp["is_grace"]).map { $0 != 0 }, "\(name): duration grace notes")
        XCTAssertEqual(m2.durations.classes, fx.f64(cp["classes"]).map { Int($0) }, "\(name): duration classes")
        XCTAssertEqual(m2.qnotes, SheetMusicFixture.qnotes(cp["qnotes_out"]), "\(name): notes with durations and voices")

        // The returned grid: the effective grid in recording time.
        assertGrid(result.grid, fx.grid("grid_final"), "\(name) final")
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
        XCTAssertEqual(result.keySegments, SheetMusicFixture.keySegments(e["key_segments"]), "\(name): key segments")
        XCTAssertEqual(result.keySegments, SheetMusicFixture.keySegments(st["key_segments"]["segments"]), "\(name): key segments stage")
        XCTAssertEqual(result.tempoSegments, SheetMusicFixture.tempoSegments(e["tempo_segments"]), "\(name): tempo segments")
        XCTAssertEqual(result.tempoSegments, SheetMusicFixture.tempoSegments(st["tempo_segments"]), "\(name): tempo segments stage")
        XCTAssertEqual(result.metreQPBSegments.map { [Double($0.startBar), Double($0.endBar), $0.quartersPerBeat] },
                       e["metre_qpb_segments"].array.map { $0.array.map(\.double) }, "\(name): metre quarters per beat")
        XCTAssertEqual(result.trimOffsetSec, e["trim_offset_sec"].double, "\(name): trim offset")
        XCTAssertEqual(result.scaleProbs.map(Double.init), e["scale_probs"].array.map(\.double), "\(name): scale probabilities")
        XCTAssertEqual(result.pickupQuarters, e["pickup_quarters"].double, "\(name): pickup quarters")
        XCTAssertTrue(result.pinnedKeys.isEmpty)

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
        XCTAssertEqual(result.notes.map(\.voice), st["m2_voices"].array.map(\.int), "\(name): voices stage")
        XCTAssertEqual(result.notes.map { [$0.step, "\($0.alter)", "\($0.octave)"] },
                       st["m2_aug_unisons"]["spellings"].array.map { [$0[0].string, "\($0[1].int)", "\($0[2].int)"] },
                       "\(name): spelling stage (ps13, then the augmented-unison respelling)")
        print("[SheetMusic] \(name) replay \(elapsed) notes=\(result.notes.count) beats=\(g.beatsSec.count) bars=\(g.downbeatIndices.count) pickup=\(g.pickupBeats) ts=\(g.timeSignature) key=\(result.keySegments.map { "\($0.fifths) \($0.mode) @\($0.startBar)" }) lead=\(m2.leadShift.leadShift) note mismatches: \(mismatches.sorted { $0.key < $1.key })")
        XCTAssertTrue(mismatches.isEmpty, "\(name): note field mismatches \(mismatches)")

        XCTAssertEqual(result.pedalLines, SheetMusicFixture.pedalLines(e["pedal_lines"]), "\(name): pedal lines")
        XCTAssertEqual(result.pedalLines, SheetMusicFixture.pedalLines(st["pedal_lines"]["lines"]), "\(name): pedal lines stage")
        XCTAssertEqual(MusicXMLWriter.estimateClefSegments(for: result), SheetMusicFixture.clefSegments(st["clef_segments"]),
                       "\(name): clef segments")

        // MusicXML: byte-identical to the Python writer, and structurally valid.
        let xml = MusicXMLWriter.document(for: result)
        try writeArtifact(xml, name: "\(name).musicxml")
        assertSameDocument(xml, fx.expectedMusicXML, name)
        try assertValidMusicXML(xml, name: name)
    }

    private func assertSameDocument(_ xml: String, _ expected: String, _ name: String) {
        // Byte for byte: `String` equality is canonical equivalence (a precomposed é equals e + U+0301).
        guard !xml.utf8.elementsEqual(expected.utf8) else { return }
        let a = xml.split(separator: "\n", omittingEmptySubsequences: false)
        let b = expected.split(separator: "\n", omittingEmptySubsequences: false)
        let first = zip(a, b).enumerated().first { $0.element.0 != $0.element.1 }
        XCTFail("\(name): MusicXML differs (\(a.count) vs \(b.count) lines); first difference at line \((first?.offset ?? min(a.count, b.count)) + 1): \(first.map { "'\($0.element.0)' vs '\($0.element.1)'" } ?? "length")")
    }

    /// A grid equals a recorded `BeatGridV2` exactly, including the numeric entries of its debug dict.
    private func assertGrid(_ g: BeatGrid, _ ref: BeatGrid, _ label: String, debug: Bool = true) {
        XCTAssertTrue(Diff(g.beatsSec, ref.beatsSec).exact, "\(label): beat times \(Diff(g.beatsSec, ref.beatsSec))")
        XCTAssertEqual(g.beatConfidences, ref.beatConfidences, "\(label): beat confidences")
        XCTAssertEqual(g.downbeatIndices, ref.downbeatIndices, "\(label): downbeats")
        XCTAssertEqual(g.metreSegments, ref.metreSegments, "\(label): metre segments")
        XCTAssertEqual(g.pickupBeats, ref.pickupBeats, "\(label): pickup")
        XCTAssertEqual(g.tempoBPMMedian, ref.tempoBPMMedian, "\(label): tempo")
        if debug {
            XCTAssertTrue(sameDebug(g.debug, ref.debug),
                          "\(label): debug \(g.debug.sorted { $0.key < $1.key }) vs \(ref.debug.sorted { $0.key < $1.key })")
        }
    }

    private func assertPredictions(_ a: BeatMetrePredictions, _ b: BeatMetrePredictions, _ name: String) {
        for (head, x, y) in [("downbeat_logits", a.downbeatLogits, b.downbeatLogits), ("downbeat_probs", a.downbeatProbs, b.downbeatProbs),
                             ("grouping_logits", a.groupingLogits, b.groupingLogits), ("grouping_probs", a.groupingProbs, b.groupingProbs),
                             ("written_ts_logits", a.writtenTSLogits, b.writtenTSLogits),
                             ("written_ts_probs", a.writtenTSProbs, b.writtenTSProbs),
                             ("octave_logits", a.octaveLogits, b.octaveLogits), ("octave_probs", a.octaveProbs, b.octaveProbs)] {
            XCTAssertTrue(Diff(x, y).exact, "\(name): BeatMetre \(head) \(Diff(x, y))")
        }
    }

    /// Writes test output next to the other test artefacts so it can be checked with the Python validator.
    private func writeArtifact(_ text: String, name: String) throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("SheetMusicTests", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let url = dir.appendingPathComponent(name)
        try text.write(to: url, atomically: true, encoding: .utf8)
        print("[SheetMusic] wrote \(url.path)")
    }

    // MARK: - Stage parity (each stage on its recorded inputs)

    /// Model 1 stitching, the Rust DP (C ABI v5) and its grid, and the opening-beat prepend.
    func testStageReconciler() throws {
        let cal = try calibration()
        for name in SheetMusicFixture.names {
            let fx = try SheetMusicFixture.load(name)
            let st = fx.stages
            let totalFrames = fx.f64Shape(st["m1_frames"]["x"])[0]
            let stitched = BeatTrackerStitching.stitch(fx.windows("m1").map { ($0["start_frame"].int, fx.m1Outputs($0)) },
                                                       totalFrames: totalFrames, calibration: cal)
            let recorded = fx.emissions
            for (head, a, b) in [("event_probs", stitched.eventProbs, recorded.eventProbs), ("ibi_probs", stitched.ibiProbs, recorded.ibiProbs),
                                 ("subbeat_probs", stitched.subbeatProbs, recorded.subbeatProbs),
                                 ("ts_change_probs", stitched.tsChangeProbs, recorded.tsChangeProbs),
                                 ("written_ts_logits", stitched.writtenTSLogits, recorded.writtenTSLogits)] {
                XCTAssertTrue(Diff(a, b).exact, "\(name): stitched \(head) \(Diff(a, b))")
            }

            // The DP gets the emissions and exactly the calibrated config.
            let dpRef = st["reconciler_dp"]
            let c = dpRef["config"]
            let cfg = try Reconciler.dpConfig(cal.reconciler)
            XCTAssertEqual(c.keys.count, 24)
            let v4 = cfg.v4
            XCTAssertEqual([Int(v4.max_candidates_per_5min), Int(v4.candidate_block_size), Int(v4.beam_width),
                            Int(v4.tempo_band_min_bin), Int(v4.tempo_band_max_bin), Int(v4.max_ibi_delta_bins),
                            Int(v4.global_phase_align), Int(cfg.duration_normalize), Int(cfg.anchor_tempo),
                            Int(cfg.anchor_max_drift_bins), Int(cfg.anchor_barline_drift_bins)],
                           [c["max_candidates_per_5min"].int, c["candidate_block_size"].int, c["beam_width"].int,
                            c["tempo_band_min_bin"].int, c["tempo_band_max_bin"].int, c["max_ibi_delta_bins"].int,
                            c["global_phase_align"].bool ? 1 : 0, c["duration_normalize"].bool ? 1 : 0,
                            c["anchor_tempo"].bool ? 1 : 0, c["anchor_max_drift_bins"].int,
                            c["anchor_barline_drift_bins"].int], "\(name): DP config")
            XCTAssertEqual([v4.ibi_weight, v4.grouping_weight, v4.huber_weight, v4.huber_delta_bins, v4.fermata_cost,
                            v4.metre_change_cost, v4.event_logodds_scale, v4.downbeat_bonus, v4.phase_weight,
                            v4.phase_resync_cost, v4.rubato_extra_cost, v4.subbeat_weight, cfg.missed_beat_weight],
                           ["ibi_weight", "grouping_weight", "huber_weight", "huber_delta_bins", "fermata_cost", "metre_change_cost",
                            "event_logodds_scale", "downbeat_bonus", "phase_weight", "phase_resync_cost", "rubato_extra_cost",
                            "subbeat_weight", "missed_beat_weight"].map { c[$0].double }, "\(name): DP config")
            let dp = try Reconciler.runDP(recorded, calibration: cal, locks: [])
            XCTAssertEqual(dp.beatsSec, fx.f64(dpRef["beats_sec"]), "\(name): DP beats")
            XCTAssertEqual(dp.beatConfidences, fx.f64(dpRef["beat_confs"]), "\(name): DP confidences")
            XCTAssertEqual(dp.downbeatIndices, dpRef["downbeat_indices"].array.map(\.int), "\(name): DP downbeats")
            XCTAssertEqual(dp.barGroupings, dpRef["bar_groupings"].array.map(\.int), "\(name): DP groupings")
            XCTAssertEqual(dp.dpScore, dpRef["dp_score"].double, "\(name): DP score")
            XCTAssertEqual(dp.numCandidates, dpRef["num_candidates"].int, "\(name): DP candidates")

            let reconciled = try Reconciler.reconcile(recorded, calibration: cal)
            assertGrid(reconciled, fx.grid("grid_reconciled"), "\(name) reconciled")
            let kw = st["grid_prepended"]["kwargs"]
            let prepended = Reconciler.prependOpeningBeats(
                fx.grid("grid_reconciled"), notes: fx.workNotes, locks: [], triggerTolBeats: kw["trigger_tol_beats"].double,
                minTriggerSec: kw["min_trigger_sec"].double, stopTolBeats: kw["stop_tol_beats"].double, maxPrepend: kw["max_prepend"].int)
            assertGrid(prepended, fx.grid("grid_prepended"), "\(name) prepended")
            XCTAssertEqual(prepended.beatsSec.count - reconciled.beatsSec.count, st["grid_prepended"]["prepended_beats"].int)
            XCTAssertEqual(Reconciler.prependOpeningBeats(reconciled, notes: fx.workNotes).beatsSec, prepended.beatsSec,
                           "\(name): the defaults are the recorded keywords")
        }
        // `pickup_4_4` covers the prepend.
        XCTAssertEqual(try SheetMusicFixture.load("pickup_4_4").stages["grid_prepended"]["prepended_beats"].int, 1)
    }

    /// A user beat lock at the first beat keeps the opening beats as the user has them.
    func testOpeningBeatsAreNotPrependedBeforeALockedBeat() throws {
        let fx = try SheetMusicFixture.load("pickup_4_4")
        let reconciled = fx.grid("grid_reconciled")
        XCTAssertGreaterThan(Reconciler.prependOpeningBeats(reconciled, notes: fx.workNotes).beatsSec.count, reconciled.beatsSec.count)
        let locked = Reconciler.prependOpeningBeats(reconciled, notes: fx.workNotes, locks: [
            ReconcilerLock(kind: .beat, timeSec: reconciled.beatsSec[0] + 0.05, endTimeSec: nil),
        ])
        XCTAssertEqual(locked.beatsSec, reconciled.beatsSec)
        XCTAssertNil(locked.debug["prepended_opening_beats"])
    }

    /// BeatMetre features, windows and stitched predictions on the prepended grid, the per-beat
    /// metre-change peaks and the refinement with the runtime configuration's keywords.
    func testStageBeatMetre() throws {
        let config = try calibration().beatMetreRefiner
        for name in SheetMusicFixture.names {
            let fx = try SheetMusicFixture.load(name)
            let st = fx.stages
            let grid = fx.grid("grid_prepended")
            let m1 = fx.m1Inputs
            XCTAssertEqual(fx.f64(st["bm_predict"]["beats_sec"]), grid.beatsSec, "\(name): BeatMetre runs on the prepended grid")
            let features = BeatMetre.extractBeatSyncFeatures(notes: fx.workNotes, pedals: fx.workPedals, beatsSec: grid.beatsSec, m1: m1)
            let fd = Diff(features.values, fx.f64(st["bm_features"]["x"]).map { Float($0) })
            XCTAssertTrue(fd.exact, "\(name): BeatMetre features \(fd)")
            XCTAssertEqual(BeatMetre.windowStarts(beatCount: grid.beatsSec.count), st["bm_predict"]["window_starts"].array.map(\.int))
            let windows = fx.windows("bm")
            var call = 0
            let predictions = BeatMetre.predict(features: features) { x, mask in
                let w = windows[min(call, windows.count - 1)]
                call += 1
                XCTAssertTrue(Diff(x, fx.f32(w["x_beats"])).exact && Diff(mask, fx.f32(w["valid_mask"])).exact, "\(name): BeatMetre window \(call - 1)")
                return fx.bmOutputs(w)
            }
            XCTAssertEqual(call, windows.count, "\(name): BeatMetre windows")
            assertPredictions(predictions, fx.beatMetrePredictions, name)

            let rin = st["bm_refine_in"]
            let k = rin["kwargs"]
            XCTAssertEqual(config, BeatMetreRefinerConfig(
                metreChangeCost: k["metre_change_cost"].double, writtenTSChangeCost: k["written_ts_change_cost"].double,
                minDwellBars: k["min_dwell_bars"].int, boundaryBonus: k["boundary_bonus"].double,
                strongBoundaryThresh: k["strong_boundary_thresh"].double, writtenTSMinDwellBars: k["written_ts_min_dwell_bars"].int,
                groupingWeight: k["grouping_weight"].double, downbeatWeight: k["downbeat_weight"].double,
                bmWTSWeight: k["bm_wts_weight"].double), "\(name): refiner keywords")
            XCTAssertEqual(rin["called_with"].array.map(\.string), ["m1_preds"])
            XCTAssertTrue(Diff(BeatMetre.beatTSChangePeaks(beatsSec: grid.beatsSec, m1: m1), fx.f64(rin["ts_change_peaks"])).exact,
                          "\(name): metre-change peaks")
            let refined = BeatMetre.refineGrid(grid, predictions: fx.beatMetrePredictions, m1: m1, config: config)
            assertGrid(refined, fx.grid("grid_refined"), "\(name) refined")
        }
    }

    /// Model 2 on the refined grid: grid inputs, Pass-1 windows and stitching, onset decoding, the
    /// lead shift and effective grid, staves, Pass-2 features, windows and stitching, durations and
    /// the quantised notes, each from its recorded inputs.
    func testStageModel2() throws {
        for name in SheetMusicFixture.names {
            let fx = try SheetMusicFixture.load(name)
            let st = fx.stages
            let notes = fx.workNotes, pedals = fx.workPedals
            let grid = fx.grid("grid_refined")
            let semantics = st["m2_grid_inputs"]["kwargs"]["offset_semantics"].double
            XCTAssertEqual(semantics, fx.offsets.semantics, "\(name): input mode")
            let n = notes.count

            let starts = NoteRefinerFeatures.windowStarts(noteCount: n)
            XCTAssertEqual(starts, st["m2_window_starts"].array.map(\.int), "\(name): window starts")
            let g = NoteRefinerFeatures.gridInputs(notes, grid: grid)
            let gi = st["m2_grid_inputs"]
            XCTAssertEqual(g.beatPos, fx.f64(gi["beat_pos"]), "\(name): beat positions")
            XCTAssertEqual(g.beatInBar, fx.f64(gi["beat_in_bar"]), "\(name): beat in bar")
            XCTAssertEqual(g.localIBI, fx.f64(gi["ibi"]), "\(name): local IBI")
            XCTAssertEqual(g.groupingIDs, fx.f64(gi["grouping"]).map { Int($0) }, "\(name): groupings")
            XCTAssertEqual(g.quartersPerBeat, fx.f64(gi["qpb"]), "\(name): quarters per beat")
            XCTAssertEqual(g.confidence, fx.f64(gi["conf"]), "\(name): confidences")

            let p1Windows = fx.windows("m2_pass1"), p2Windows = fx.windows("m2_pass2")
            XCTAssertEqual(p1Windows.count, starts.count)
            let x1 = starts.map { s in
                NoteRefinerFeatures.pass1Window(notes: notes, range: s..<min(n, s + ScorerVocab.m2WindowNotes), pedals: pedals,
                                                grid: g, offsetSemantics: semantics)
            }
            for (k, w) in x1.enumerated() {
                XCTAssertTrue(Diff(w.x, fx.f32(p1Windows[k]["x"])).exact, "\(name): Pass-1 window \(k)")
                XCTAssertEqual(w.mask, fx.f32(p1Windows[k]["valid_mask"]), "\(name): Pass-1 mask \(k)")
            }
            let p1 = NoteRefinerDecoding.stitchPass1(starts: starts, outputs: p1Windows.map(fx.pass1Outputs), noteCount: n)
            let od = st["m2_onset_decode"]
            XCTAssertEqual(p1.onsetLogits, fx.f64(od["onset_logits"]), "\(name): stitched onset logits")
            XCTAssertEqual(p1.staffLogits, fx.f64(st["m2_staves"]["staff_logits"]), "\(name): stitched staff logits")

            let allowNegative = od["kwargs"]["allow_negative_lead"].bool
            XCTAssertTrue(allowNegative)
            let onsets = NoteRefinerDecoding.decodeOnsets(notes: notes, beatPos: fx.f64(od["b_pos"]), onsetLogits: fx.f64(od["onset_logits"]),
                                                          grid: grid, allowNegativeLead: allowNegative)
            let recordedOnsets = NoteRefinerOnsets(onsetBeats: fx.f64(od["onset_beats"]), isGrace: fx.f64(od["is_grace"]).map { $0 != 0 },
                                                   onsetClasses: fx.f64(od["onset_classes"]).map { Int($0) },
                                                   beatIsTernary: SheetMusicFixture.beatModes(od["beat_modes"]))
            XCTAssertEqual(onsets.onsetBeats, recordedOnsets.onsetBeats, "\(name): onsets")
            XCTAssertEqual(onsets.isGrace, recordedOnsets.isGrace, "\(name): grace notes")
            XCTAssertEqual(onsets.onsetClasses, recordedOnsets.onsetClasses, "\(name): onset classes")
            XCTAssertEqual(onsets.beatIsTernary, recordedOnsets.beatIsTernary, "\(name): beat modes")

            let ls = st["m2_lead_shift"]
            let lead = NoteRefinerDecoding.applyLeadShift(recordedOnsets, grid: grid, hasBeatOrDownbeatLock: !allowNegative)
            XCTAssertEqual(lead.leadShift, ls["lead_shift"].int, "\(name): lead shift")
            XCTAssertEqual(lead.onsetBeats, fx.f64(ls["onset_beats"]), "\(name): shifted onsets")
            XCTAssertEqual(lead.beatIsTernary, SheetMusicFixture.beatModes(ls["beat_modes"]), "\(name): shifted beat modes")
            let effective = fx.grid("m2_effective_grid")
            assertGrid(lead.grid, effective, "\(name) effective")
            // With a beat or downbeat lock the grid stays as it is.
            let locked = NoteRefinerDecoding.applyLeadShift(recordedOnsets, grid: grid, hasBeatOrDownbeatLock: true)
            XCTAssertEqual(locked.leadShift, 0)
            XCTAssertEqual(locked.grid.beatsSec, grid.beatsSec)

            let shifted = fx.f64(ls["onset_beats"])
            let sv = st["m2_staves"]
            XCTAssertEqual(fx.f64(sv["onset_beats"]), shifted)
            let staffIDs = NoteRefinerDecoding.decodeStaves(notes: notes, onsetBeats: shifted, staffLogits: fx.f64(sv["staff_logits"]))
            XCTAssertEqual(staffIDs, fx.f64(sv["staff_ids"]).map { Int($0) }, "\(name): staves")

            let px = st["m2_pass2_extra"]
            XCTAssertEqual(px["grid"].string, "m2_effective_grid")
            let extra = NoteRefinerFeatures.pass2ExtraFeatures(notes, grid: effective, onsetBeats: shifted, staffIDs: staffIDs,
                                                               keyFifths: px["kwargs"]["key_fifths"].int, keyMode: px["kwargs"]["key_mode"].string)
            XCTAssertTrue(Diff(extra.values, fx.f64(px["x"]).map { Float($0) }).exact, "\(name): Pass-2 extra features")
            for (k, s) in starts.enumerated() {
                let x2 = NoteRefinerFeatures.pass2Window(pass1X: x1[k].x, extra: extra, start: s)
                XCTAssertTrue(Diff(x2, fx.f32(p2Windows[k]["x"])).exact, "\(name): Pass-2 window \(k)")
                XCTAssertEqual(x1[k].mask, fx.f32(p2Windows[k]["valid_mask"]), "\(name): Pass-2 mask \(k)")
            }
            let p2 = NoteRefinerDecoding.stitchPass2(starts: starts, outputs: p2Windows.map(fx.pass2Outputs), noteCount: n)
            let cp = st["m2_coupled"]
            XCTAssertEqual(p2.durationLogits, fx.f64(cp["duration_logits"]), "\(name): stitched duration logits")
            XCTAssertEqual(p2.durationLogQ, fx.f64(cp["duration_log_q"]), "\(name): stitched duration log q")
            XCTAssertEqual(p2.voiceSpec, fx.f64(cp["acc_v_spec"]), "\(name): stitched voice spec")
            XCTAssertEqual(p2.voiceLookbackLogp.map(Double.init), fx.f64(cp["voice_lookback_logp"]), "\(name): stitched look-back")

            // The coupled duration/voice decode, stage by stage, on the recorded inputs.
            XCTAssertEqual(cp["grid"].string, "m2_effective_grid")
            XCTAssertEqual(fx.f64(cp["onset_beats"]), shifted)
            XCTAssertEqual(fx.f64(cp["staff_ids"]).map { Int($0) }, staffIDs)
            XCTAssertEqual(SheetMusicFixture.pedals(cp["pedals"]), pedals, "\(name): the duration decoder gets the work pedals")
            let kw = cp["kwargs"]
            XCTAssertEqual([kw["top_k"].int, kw["max_voices_per_staff"].int, kw["beam_width"].int], [3, 3, 8])
            XCTAssertEqual([kw["reg_weight"].double, kw["reg_sigma"].double, kw["lane_next_onset_bonus"].double,
                            kw["pedal_lane_next_onset_bonus"].double, kw["bar_fill_bonus"].double, kw["lane_overlap_pen"].double,
                            kw["chord_dur_pool_w"].double, kw["max_lane_match_q"].double, kw["open_voice3_penalty"].double,
                            kw["l3_homophony_pen"].double], [0.6, 0.35, 2.2, 2.9, 0.5, 1.4, 0.0, 8.05, 1.35, 0.4])
            XCTAssertEqual([kw["restrict_to_top_k"].bool, kw["pedal_only_lane"].bool, kw["second_voice_pass"].bool], [true, false, true])
            let isGraceIn = fx.f64(cp["is_grace_in"]).map { $0 != 0 }
            let recP2 = NoteRefinerPass2Stitched(durationLogits: fx.f64(cp["duration_logits"]), durationLogQ: fx.f64(cp["duration_log_q"]),
                                                 voiceSpec: fx.f64(cp["acc_v_spec"]),
                                                 voiceLookbackLogp: fx.f64(cp["voice_lookback_logp"]).map { Float($0) })
            let qIn = NoteRefinerDecoding.quantizedNotes(notes: notes, pedals: pedals, lead: lead, staffIDs: staffIDs, isGrace: isGraceIn)
            XCTAssertEqual(qIn, SheetMusicFixture.qnotes(cp["qnotes_in"]), "\(name): notes before durations and voices")

            let cand = NoteRefinerDecoding.durationCandidates(notes: notes, grid: effective, onsetBeats: shifted,
                                                              durationLogits: recP2.durationLogits, durationLogQ: recP2.durationLogQ,
                                                              isGrace: isGraceIn, pedals: pedals,
                                                              offsetSemantics: kw["offset_semantics"].double)
            let dc = st["m2_dur_candidates"]
            XCTAssertEqual(cand.baseScores, fx.f64(dc["base_scores"]), "\(name): duration base scores")
            XCTAssertEqual(cand.topKClasses, fx.f64(dc["top_k_classes"]).map { Int($0) }, "\(name): top-k classes")
            XCTAssertEqual(cand.topKDurs, fx.f64(dc["top_k_durs"]), "\(name): top-k durations")
            XCTAssertEqual(cand.topKScores, fx.f64(dc["top_k_scores"]), "\(name): top-k scores")
            XCTAssertEqual(cand.isGraceOut, fx.f64(dc["is_grace_out"]).map { $0 != 0 }, "\(name): candidate grace notes")
            XCTAssertEqual(cand.effSoundDurSec, fx.f64(dc["eff_sound_dur_sec"]), "\(name): sounding durations")
            XCTAssertEqual(cand.onsetQ, fx.f64(dc["onset_q"]), "\(name): onset quarters")
            XCTAssertEqual(cand.obKey, fx.f64(dc["ob_key"]).map { Int($0) }, "\(name): onset keys")
            XCTAssertEqual(cand.barRemQ, fx.f64(dc["bar_rem_q"]), "\(name): bar remainders")
            XCTAssertEqual(cand.underPedal, fx.f64(dc["under_pedal"]).map { $0 != 0 }, "\(name): under pedal")
            XCTAssertEqual(cand.onSec, fx.f64(dc["on_sec"]), "\(name): onset seconds")

            for (k, e) in st["m2_voice_passes"].array.enumerated() {
                var q = SheetMusicFixture.qnotes(e["qnotes"])
                VoiceDecoding.assignVoicesStructured(&q, vSpec: recP2.voiceSpec, voiceLookbackLogp: recP2.voiceLookbackLogp)
                XCTAssertEqual(q.map(\.voice), e["voices"].array.map(\.int), "\(name): voice pass \(k)")
            }
            for (k, e) in st["m2_lane_refines"].array.enumerated() {
                let d = NoteRefinerDecoding.refineDurationsByVoiceLane(cand, staffIDs: staffIDs, voiceIDs: e["voice_ids"].array.map(\.int))
                XCTAssertEqual(d.durationQuarters, e["duration_quarters"].array.map(\.double), "\(name): lane refinement \(k)")
                XCTAssertEqual(d.isGrace, e["is_grace"].array.map(\.bool), "\(name): lane refinement \(k) grace notes")
                XCTAssertEqual(d.classes, e["classes"].array.map(\.int), "\(name): lane refinement \(k) classes")
            }
            var q = qIn
            let coupled = NoteRefinerDecoding.decodeDurationsAndVoicesCoupled(
                &q, notes: notes, grid: effective, onsetBeats: shifted, staffIDs: staffIDs, pass2: recP2, isGrace: isGraceIn,
                pedals: pedals, offsetSemantics: kw["offset_semantics"].double)
            XCTAssertEqual(coupled.voicePasses.count, st["m2_voice_passes"].array.count, "\(name): voice passes")
            XCTAssertEqual(coupled.laneRefines.count, st["m2_lane_refines"].array.count, "\(name): lane refinements")
            XCTAssertEqual(coupled.durations.durationQuarters, fx.f64(cp["duration_quarters"]), "\(name): durations")
            XCTAssertEqual(coupled.durations.isGrace, fx.f64(cp["is_grace"]).map { $0 != 0 }, "\(name): duration grace notes")
            XCTAssertEqual(coupled.durations.classes, fx.f64(cp["classes"]).map { Int($0) }, "\(name): duration classes")
            XCTAssertEqual(q, SheetMusicFixture.qnotes(cp["qnotes_out"]), "\(name): notes with durations and voices")
            XCTAssertEqual(q.map(\.voice), st["m2_voices"].array.map(\.int), "\(name): voices")
        }
    }

    /// Python 3.12's built-in float `sum` (compensated), which the octave-bracket span length uses
    /// (`ottava.py`): a sequential sum differs in the last bit on these lists (reference values from
    /// Python 3.12.7, as hex floats).
    func testPythonSumIsCompensated() {
        let cases: [([Double], Double)] = [
            ([0x1.5555555555555p-4, 0x1.0000000000000p-2, 0x1.0000000000000p-1], 0x1.aaaaaaaaaaaabp-1),
            ([Double](repeating: 0x1.999999999999ap-4, count: 10), 0x1.0000000000000p+0),
            ([0x1.1c37937e08000p+53, 0x1.0000000000000p+0, -0x1.1c37937e08000p+53], 0x1.0000000000000p+0),
            ([0x1.0000000000000p-1, 0x1.5555555555555p-2, 0x1.5555555555555p-3, 0x1.0000000000000p-4], 0x1.1000000000000p+0),
            ([0x1.5555555555555p-3, 0x1.c000000000000p-1, 0x1.8000000000000p-2, 0x1.5555555555555p-3, 0x1.2aaaaaaaaaaaap+2,
              0x1.0000000000000p-4], 0x1.93fffffffffffp+2),
            ([0x1.3333333333333p-2, 0x1.5555555555555p-1, 0x1.0000000000000p-1, 0x1.5555555555555p-4, 0x1.3333333333334p-2],
             0x1.d99999999999ap+0),
            ([0x1.5555555555555p-4, 0x1.0cccccccccccdp+1, 0x1.999999999999ap-4, 0x1.8000000000000p-1, 0x1.999999999999ap-4,
              0x1.5555555555555p-4], 0x1.9bbbbbbbbbbbcp+1),
            ([0x1.0000000000000p-1, 0x1.c000000000000p-2, 0x1.5555555555555p-4, 0x1.c000000000000p+0, 0x1.8000000000000p-3,
              0x1.0000000000000p+0], 0x1.faaaaaaaaaaabp+1),
            ([0x1.999999999999ap-4, 0x1.0000000000000p-3, 0x1.0000000000000p-4, 0x1.8000000000000p+1, 0x1.c000000000000p-1,
              0x1.0cccccccccccdp+1], 0x1.90ccccccccccdp+2),
            ([0x1.c000000000000p-1, 0x1.0000000000000p-2, 0x1.cccccccccccccp-1, 0x1.5555555555555p-3, 0x1.2aaaaaaaaaaaap+0,
              0x1.c000000000000p+1], 0x1.b6eeeeeeeeeefp+2),
        ]
        for (values, expected) in cases {
            XCTAssertEqual(pythonSum(values).bitPattern, expected.bitPattern, "\(values)")
        }
        XCTAssertEqual(pythonSum([]), 0)
    }

    /// Python's scalar `x ** 2` is libm's `pow`, which is not always `x * x` (the abrupt-dynamics cost in
    /// `dynamics.py` squares numpy float64 scalars). Reference bits from Python 3.12 / numpy 2.5.5 on macOS.
    func testScalarSquareIsLibmPow() {
        let x = -0x1.bdf02d3e1bd68p+3
        XCTAssertEqual(pySquare(x).bitPattern, (0x1.84666f4f649d6p+7).bitPattern)
        XCTAssertEqual((x * x).bitPattern, (0x1.84666f4f649d7p+7).bitPattern, "x * x rounds the other way")
    }

    /// `_seq_mean_f64` (v0.4.2) adds left to right, unlike Python 3.12's compensated `sum` the decoder used
    /// before: a lane of [1/12, 1/4, 1/2] quarters against one of [1/2] now reaches the 1.8 separation ratio.
    func testVoiceLaneMeansAreSequential() {
        XCTAssertEqual(sequentialMean([1.0 / 12, 0.25, 0.5]) * 3, 0.8333333333333333)
        XCTAssertEqual(0.5 / sequentialMean([1.0 / 12, 0.25, 0.5]), 1.8000000000000003)
        XCTAssertEqual(sequentialMean([0x1.1c37937e08000p+53, 1, -0x1.1c37937e08000p+53]), 0)
    }

    /// Pass-1 pitch rank (column 21) follows `np.argsort(..., kind="stable")` (v0.4.2): in a cluster of more
    /// than 16 notes, C4 to D♯5 together and a second C♯4 30 ms later rank the earlier C♯4 1/16 and the later
    /// 2/16 (v0.4.1's quicksort ranked them the other way round).
    func testPass1PitchRankIsStable() {
        var notes = (0..<16).map { ScorerNote(id: "n\($0)", onset: 1.0, offset: 1.5, pitch: 60 + $0, velocity: 64) }
        notes.append(ScorerNote(id: "n16", onset: 1.03, offset: 1.5, pitch: 61, velocity: 64))
        let grid = BeatGrid(beatsSec: (0..<8).map { 0.5 * Double($0) }, downbeatIndices: [0, 4],
                            metreSegments: [MetreSegment(startBar: 0, endBar: 2, pulseGroupingID: 2, writtenTSID: 0, quartersPerBeat: 1)])
        let w = NoteRefinerFeatures.pass1Window(notes: notes, range: 0..<notes.count, pedals: [],
                                                grid: NoteRefinerFeatures.gridInputs(notes, grid: grid), offsetSemantics: 0)
        let d = ScorerVocab.m2Pass1Dim
        XCTAssertEqual(w.x[1 * d + 21], 0.0625, "the earlier C♯4")
        XCTAssertEqual(w.x[16 * d + 21], 0.125, "the later C♯4")
        XCTAssertEqual(w.x[0 * d + 21], 0)
        XCTAssertEqual(w.x[15 * d + 21], 1)
    }

    /// Duration top-k with every class scoring the same (flat logits, no regularisation): the smaller
    /// class id wins each tie (`np.argsort(-sc, kind="stable")`, v0.4.2), as upstream's own test expects.
    func testDurationTopKTiesGoToTheSmallerClass() {
        let notes = [ScorerNote(id: "a", onset: 0.0, offset: 0.4, pitch: 60, velocity: 64),
                     ScorerNote(id: "b", onset: 0.5, offset: 0.9, pitch: 60, velocity: 64)]
        let grid = BeatGrid(beatsSec: (0..<8).map { 0.5 * Double($0) }, downbeatIndices: [0, 4],
                            metreSegments: [MetreSegment(startBar: 0, endBar: 2, pulseGroupingID: 2, writtenTSID: 0, quartersPerBeat: 1)])
        let c = NoteRefinerDecoding.durationCandidates(
            notes: notes, grid: grid, onsetBeats: [0, 1], durationLogits: [Double](repeating: 0, count: 2 * ScorerVocab.numDurationClasses),
            durationLogQ: [0, 0], isGrace: [false, false], pedals: [], offsetSemantics: 0, regWeight: 0, topK: 3)
        XCTAssertEqual(c.topKClasses, [0, 1, 2, 0, 1, 2])
    }

    /// A four-note chord whose lanes' mean durations sit at the 1.8 separation threshold: v0.4.3's
    /// `assign_voices_structured` (sequential `_seq_mean_f64`) gives voices [2, 1, 1, 1]; v0.4.1 with Python's
    /// compensated `sum` gave [3, 2, 2, 1] (both run in the reference Python). Voice-head log-probabilities as
    /// float32 hex.
    func testVoiceLaneMeansAtTheSeparationThreshold() {
        let pitches = [60, 64, 67, 72], durations = [0.5, 0.5, 0.25, 1.0 / 12]
        var q = zip(pitches, durations).enumerated().map { i, pd in
            QuantizedNote(id: "n\(i)", pitch: pd.0, onsetSec: 1, offsetSec: 1 + pd.1, velocity: 64, onsetBeat: 0,
                          durationBeat: pd.1, onsetQuarter: 0, durationQuarter: pd.1, measure: 1, beatInMeasure: 0,
                          staff: 1, underPedal: false, isGrace: false)
        }
        let vSpec: [Double] = [-0x1.193ea8p+1, -0x1.e27076p-4, -0x1.4618bcp-2, -0x1.32ee3cp+1,
                               -0x1.4d24f0p+1, -0x1.a5ddfcp+1, -0x1.71f7b4p+1, -0x1.9f323ep-1]
        let lags = 511
        var lookback = [Float](repeating: -1e9, count: 4 * lags)
        let rows: [[Float]] = [[], [-0x1.b46a5ep+0], [-0x1.0be72ep-1, -0x1.3765b0p+0],
                               [-0x1.810b38p+0, -0x1.71f7b4p+1, -0x1.810b38p+0]]
        for (i, row) in rows.enumerated() { for (k, v) in row.enumerated() { lookback[i * lags + k] = v } }
        VoiceDecoding.assignVoicesStructured(&q, vSpec: vSpec, voiceLookbackLogp: lookback)
        XCTAssertEqual(q.map(\.voice), [2, 1, 1, 1])
    }

    /// The lead shift of `predict_piece_model2` on a synthetic grid. The lead_in_4_4 fixture records one lead
    /// shift; beats prepended for leading notes, the extra bar when they fill one, the shifted metre segments and
    /// onsets are checked here against the Python code's arithmetic for more cases.
    func testLeadShiftPrependsBeats() {
        let segments = [MetreSegment(startBar: 0, endBar: 2, pulseGroupingID: 2, writtenTSID: 0, quartersPerBeat: 1),
                        MetreSegment(startBar: 2, endBar: 3, pulseGroupingID: 1, writtenTSID: 1, quartersPerBeat: 1)]
        let grid = BeatGrid(beatsSec: [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0], downbeatIndices: [0, 4, 8],
                            metreSegments: segments, tempoBPMMedian: 120, beatConfidences: Array(repeating: 0.9, count: 11))
        XCTAssertEqual(grid.segment(atBeat: 0).beatsPerBar, 4)
        func onsets(_ beats: [Double], grace: [Bool]? = nil) -> NoteRefinerOnsets {
            NoteRefinerOnsets(onsetBeats: beats, isGrace: grace ?? beats.map { _ in false }, onsetClasses: beats.map { _ in 0 },
                              beatIsTernary: [0: false, 3: true])
        }

        // Two beats before the grid: ceil(1.5 - 1e-4) = 2 beats at the opening IBI (0.5 s); the first downbeat
        // moves to beat 2, which is less than a bar, so it becomes a two-beat pickup.
        let two = NoteRefinerDecoding.applyLeadShift(onsets([-1.5, -0.2, 0.0, 1.0]), grid: grid, hasBeatOrDownbeatLock: false)
        XCTAssertEqual(two.leadShift, 2)
        XCTAssertEqual(two.extraBars, 0)
        XCTAssertEqual(two.grid.beatsSec, [0.0, 0.5] + grid.beatsSec)
        XCTAssertEqual(two.grid.downbeatIndices, [2, 6, 10])
        XCTAssertEqual(two.grid.pickupBeats, 2)
        XCTAssertEqual(two.grid.metreSegments, segments)
        XCTAssertEqual(two.grid.beatConfidences, [0.5, 0.5] + grid.beatConfidences)
        XCTAssertEqual(two.onsetBeats, [0.5, 1.8, 2.0, 3.0])
        XCTAssertEqual(two.beatIsTernary, [2: false, 5: true])

        // Capped at four beats, which fill a bar: a downbeat is added at beat 0 and the metre segments shift by a bar.
        let four = NoteRefinerDecoding.applyLeadShift(onsets([-4.5, 0.25]), grid: grid, hasBeatOrDownbeatLock: false)
        XCTAssertEqual(four.leadShift, 4)
        XCTAssertEqual(four.extraBars, 1)
        XCTAssertEqual(four.grid.beatsSec, [-1.0, -0.5, 0.0, 0.5] + grid.beatsSec)
        XCTAssertEqual(four.grid.downbeatIndices, [0, 4, 8, 12])
        XCTAssertEqual(four.grid.pickupBeats, 0)
        XCTAssertEqual(four.grid.metreSegments.map { [$0.startBar, $0.endBar] }, [[0, 3], [3, 4]])
        XCTAssertEqual(four.onsetBeats, [0.0, 4.25])

        // Only non-grace notes count; a lock or a note within 1e-4 of the first beat leaves the grid alone (onsets clamp at 0).
        for (shift, label) in [
            (NoteRefinerDecoding.applyLeadShift(onsets([-2.0, 0.5], grace: [true, false]), grid: grid, hasBeatOrDownbeatLock: false), "grace"),
            (NoteRefinerDecoding.applyLeadShift(onsets([-2.0, 0.5]), grid: grid, hasBeatOrDownbeatLock: true), "lock"),
            (NoteRefinerDecoding.applyLeadShift(onsets([-0.00005, 0.5]), grid: grid, hasBeatOrDownbeatLock: false), "tolerance"),
        ] {
            XCTAssertEqual(shift.leadShift, 0, label)
            XCTAssertEqual(shift.grid.beatsSec, grid.beatsSec, label)
            XCTAssertEqual(shift.onsetBeats.first, 0.0, label)
        }
    }

    /// Voices, key segments (with the silence-gap sections), per-note keys, ps13 spelling and pedal lines.
    func testStageVoicesKeysAndSpelling() throws {
        for name in SheetMusicFixture.names {
            let fx = try SheetMusicFixture.load(name)
            let st = fx.stages
            // The notes as the coupled duration/voice decode leaves them (checked in testStageModel2).
            var notes = SheetMusicFixture.qnotes(st["m2_coupled"]["qnotes_out"])
            XCTAssertEqual(notes.map(\.voice), st["m2_voices"].array.map(\.int))
            let ks = st["key_segments"]
            let kw = ks["kwargs"]
            let segments = KeyEstimation.keySegments(
                notes, initialKey: (ks["initial_key"][0].int, ks["initial_key"][1].string), minSegmentBars: kw["min_segment_bars"].int,
                switchPenalty: kw["switch_penalty"].double, relModePenalty: kw["rel_mode_penalty"].double,
                globalPriorWeight: kw["global_prior_weight"].double, silenceBreakSec: kw["silence_break_sec"].double)
            let recordedSegments = SheetMusicFixture.keySegments(ks["segments"])
            XCTAssertEqual(segments, recordedSegments, "\(name): key segments")
            XCTAssertEqual(ks["initial_key"][0].int, st["m2_key"]["fifths"].int)

            // The calls: the whole piece, then one per section when the silence-gap split fires.
            let calls = ks["calls"].array
            XCTAssertEqual(calls[0]["depth"].int, 0)
            XCTAssertEqual(calls[0]["measures"].array.map(\.int), notes.map(\.measure))
            let numBars = max(notes.map { max(0, $0.measure - 1) }.max()! + 1, 1)
            let sections = KeyEstimation.silenceSections(notes, numBars: numBars, silenceBreakSec: kw["silence_break_sec"].double)
            let sectionCalls = calls.filter { $0["depth"].int == 1 }
            XCTAssertEqual(sectionCalls.count, sections.count > 1 ? sections.count : 0, "\(name): silence-gap sections")
            if sections.count > 1 {
                for (call, section) in zip(sectionCalls, sections) {
                    let ck = call["kwargs"]
                    XCTAssertEqual(call["measures"].array.map(\.int), section.notes.map(\.measure))
                    XCTAssertEqual(ck["num_bars"].int, section.endBar - section.startBar)
                    let initial: (fifths: Int, mode: String)? = call["initial_key"].isNull
                        ? nil : (call["initial_key"][0].int, call["initial_key"][1].string)
                    XCTAssertEqual(KeyEstimation.keySegments(
                        section.notes, initialKey: initial, numBars: ck["num_bars"].int, minSegmentBars: ck["min_segment_bars"].int,
                        switchPenalty: ck["switch_penalty"].double, relModePenalty: ck["rel_mode_penalty"].double,
                        globalPriorWeight: ck["global_prior_weight"].double, silenceBreakSec: ck["silence_break_sec"].double),
                                   SheetMusicFixture.keySegments(call["segments"]), "\(name): section key segments")
                }
            }

            let ps = st["m2_spelling_ps13"]
            let noteKFs: [Int]? = ps["note_key_fifths"].isNull ? nil : ps["note_key_fifths"].array.map(\.int)
            if st.has("note_key_fifths") {
                let kfs = KeyEstimation.keyFifthsForNotes(notes, segments: recordedSegments, defaultFifths: recordedSegments[0].fifths)
                XCTAssertEqual(kfs, st["note_key_fifths"].array.map(\.int), "\(name): note keys")
                XCTAssertEqual(kfs, noteKFs)
            } else {
                XCTAssertEqual(recordedSegments.count, 1)
                XCTAssertNil(noteKFs)
            }
            let pk = ps["kwargs"]
            let spelled = PitchSpeller.spell(ps["pitches"].array.map(\.int), keyFifths: pk["key_fifths"].int, noteKeyFifths: noteKFs,
                                             kPre: pk["k_pre"].int, kPost: pk["k_post"].int, keyPriorWeight: pk["key_prior_weight"].double)
            let recordedSpellings = ps["spellings"].array.map { PitchSpelling(step: $0[0].string, alter: $0[1].int, octave: $0[2].int) }
            XCTAssertEqual(spelled, recordedSpellings, "\(name): ps13 spelling")
            // `fix_simultaneous_augmented_unisons` on the ps13 spellings.
            let au = st["m2_aug_unisons"]
            func spellings(_ v: JSONValue) -> [PitchSpelling] { v.array.map { PitchSpelling(step: $0[0].string, alter: $0[1].int, octave: $0[2].int) } }
            XCTAssertEqual(spellings(au["spellings_in"]), recordedSpellings)
            XCTAssertEqual(SheetMusicFixture.keySegments(au["key_segments"]), recordedSegments)
            var respelled = notes
            for i in respelled.indices { (respelled[i].step, respelled[i].alter, respelled[i].octave) = (recordedSpellings[i].step, recordedSpellings[i].alter, recordedSpellings[i].octave) }
            let changed = PitchSpeller.fixSimultaneousAugmentedUnisons(&respelled, defaultFifths: au["kwargs"]["default_fifths"].int,
                                                                       defaultMode: au["kwargs"]["default_mode"].string,
                                                                       keySegments: recordedSegments)
            XCTAssertEqual(changed, au["changed"].int, "\(name): augmented unisons respelled")
            let finalSpellings = spellings(au["spellings"])
            XCTAssertEqual(respelled.map { PitchSpelling(step: $0.step, alter: $0.alter, octave: $0.octave) }, finalSpellings,
                           "\(name): augmented-unison respelling")

            // The pipeline step: segments, ps13 in their keys, then the augmented-unison fix.
            let key = PitchSpeller.spellWithKeySegments(&notes, keyFifths: st["m2_key"]["fifths"].int, keyMode: st["m2_key"]["mode"].string)
            XCTAssertEqual(key.segments, recordedSegments)
            XCTAssertEqual(key.noteKeyFifths, noteKFs)
            XCTAssertEqual(notes.map { PitchSpelling(step: $0.step, alter: $0.alter, octave: $0.octave) }, finalSpellings)

            let pl = st["pedal_lines"]
            XCTAssertEqual(SheetMusicFixture.pedals(pl["pedals"]), fx.workPedals)
            XCTAssertEqual(PedalLines.simplify(fx.workPedals, grid: fx.grid("m2_effective_grid"),
                                               minDurationSec: pl["kwargs"]["min_duration_sec"].double,
                                               mergeGapSec: pl["kwargs"]["merge_gap_sec"].double),
                           SheetMusicFixture.pedalLines(pl["lines"]), "\(name): pedal lines")
        }
        let sections = try SheetMusicFixture.load("sections_4_4")
        XCTAssertEqual(sections.stages["key_segments"]["calls"].array.filter { $0["depth"].int == 1 }.count, 2,
                       "sections_4_4 covers the silence-gap split")
        XCTAssertTrue(sections.stages["m2_voices"].array.contains { $0.int == 2 }, "and a second voice")
    }

    /// Tempo segments of the effective grid, automatic clefs and the MusicXML bytes from the
    /// recorded `ScoreResult`.
    func testStageTempoClefsAndMusicXML() throws {
        for name in SheetMusicFixture.names {
            let fx = try SheetMusicFixture.load(name)
            XCTAssertEqual(MusicXMLWriter.estimateTempoSegments(fx.grid("m2_effective_grid")),
                           SheetMusicFixture.tempoSegments(fx.stages["tempo_segments"]), "\(name): tempo segments")
            let result = fx.expectedResult
            let clefs = MusicXMLWriter.estimateClefSegments(for: result)
            XCTAssertEqual(clefs, SheetMusicFixture.clefSegments(fx.stages["clef_segments"]), "\(name): clefs")
            let xml = MusicXMLWriter.document(for: result)
            assertSameDocument(xml, fx.expectedMusicXML, name)
            XCTAssertEqual(try MusicXMLWriter.document(for: result, clefSegments: clefs), xml, "\(name): explicit clefs equal to the estimate")
            // Printed measures are the grid's bars: every note's measure is the one it is printed in.
            let layout = MusicXMLWriter.buildLayout(result)
            let printed = MusicXMLWriter.PrintedMeasures(grid: result.grid, pickupQuarters: result.pickupQuarters,
                                                         lastQuarter: result.notes.map(\.onsetQuarter).max() ?? 0)
            for note in result.notes {
                let measure = layout.measureAndOffset(MusicXMLWriter.divs(note.onsetQuarter)).measure
                XCTAssertEqual(printed.bar(atQuarter: note.onsetQuarter), max(0, measure - 1), "\(name): note \(note.id)")
                XCTAssertEqual(note.measure, measure, "\(name): note \(note.id) is printed in its grid bar")
            }
        }
        // Pickups print as measure 0.
        let pickupXML = try SheetMusicFixture.load("pickup_4_4").expectedMusicXML
        XCTAssertTrue(pickupXML.contains("<measure number=\"0\" implicit=\"yes\">"), "pickup_4_4: pickup measure")
    }

    /// Writer-only cases (`tools/sheet-music/make_notation_cases.py`): seeded variants of
    /// `pickup_4_4` with the marks the fixtures lack (a crescendo, a diminuendo, 8va and 8vb brackets,
    /// rolls across voices drawn as "arp." cues, roll marks), written by upstream v0.4.3 with and without
    /// simplification. Byte for byte; a plan written twice gives the same document.
    func testNotationCasesMatchUpstream() throws {
        var all = ""
        for name in ["pickup_4_4__fuzz23", "pickup_4_4__fuzz37"] {
            let e = try SheetMusicFixture.json("notation_cases/\(name).json")
            let result = SheetMusicFixture.result(e, title: e["title"].string)
            func reference(_ suffix: String) throws -> String {
                try String(contentsOf: SheetMusicFixture.url("notation_cases/\(name)\(suffix).musicxml"), encoding: .utf8)
            }
            let expected = try reference("")
            XCTAssertEqual(MusicXMLWriter.document(for: result), expected, name)
            XCTAssertEqual(MusicXMLWriter.document(for: result, simplify: .clean), try reference(".clean"), "\(name) clean")
            XCTAssertEqual(MusicXMLWriter.document(for: result, simplify: .easy), try reference(".easy"), "\(name) easy")
            let plan = MusicXMLWriter.plan(result)
            let first = MusicXMLWriter.buildTree(plan).serialized(), second = MusicXMLWriter.buildTree(plan).serialized()
            XCTAssertEqual(first, second, "\(name): a plan written twice")
            all += expected
        }
        for mark in ["<wedge type=\"crescendo\"", "<wedge type=\"diminuendo\"", "<octave-shift type=\"down\"",
                     "<octave-shift type=\"up\"", ">arp.</words>", "<arpeggiate"] {
            XCTAssertTrue(all.contains(mark), "the cases cover \(mark)")
        }
    }

    /// v0.4.3 notation stages from the recorded `ScoreResult`: the measure map, rolled-chord
    /// detection (groups and snapped notes, bit for bit), dynamics, hairpins and octave brackets,
    /// and the "clean" / "easy" simplified documents byte for byte.
    func testStageNotationAndSimplify() throws {
        func same(_ a: Double, _ b: Double) -> Bool { a.bitPattern == b.bitPattern || (a == 0 && b == 0) }
        var rolls = 0, brackets = 0
        for name in SheetMusicFixture.names {
            let fx = try SheetMusicFixture.load(name)
            let result = fx.expectedResult

            let rows = MusicXMLWriter.measureMap(result)
            let refRows = fx.expected["measure_map"].array
            XCTAssertEqual(rows.count, refRows.count, "\(name): measure map rows")
            for (a, b) in zip(rows, refRows) {
                XCTAssertTrue(a.measure == b["measure"].int && a.isPickup == b["is_pickup"].bool
                              && a.displayTimeSignature == b["display_time_signature"].string
                              && a.nominalTimeSignature == b["nominal_time_signature"].string
                              && same(a.startBeat, b["start_beat"].double) && same(a.endBeat, b["end_beat"].double)
                              && same(a.startQuarter, b["start_quarter"].double) && same(a.endQuarter, b["end_quarter"].double)
                              && same(a.startSec, b["start_sec"].double) && same(a.endSec, b["end_sec"].double),
                              "\(name): measure map row \(a.measure)")
            }

            let call = fx.stages["arpeggios"].array[0]
            let arp = RolledChords.detect(result.notes, grid: result.grid, pedals: result.pedalLines, measureMap: rows)
            let groups = call["groups"].array
            XCTAssertEqual(call["num_notes"].int, result.notes.count, "\(name): rolled-chord input")
            XCTAssertEqual(arp.groups.count, groups.count, "\(name): rolled chords")
            for (g, r) in zip(arp.groups, groups) {
                XCTAssertTrue(g.groupID == r["group_id"].int && g.staff == r["staff"].int && g.direction == r["direction"].string
                              && g.noteIndices == r["note_indices"].array.map(\.int)
                              && same(g.anchorOnsetQuarter, r["anchor_onset_quarter"].double)
                              && g.anchorMeasure == r["anchor_measure"].int && same(g.spanSec, r["span_sec"].double)
                              && g.pitchSpan == r["pitch_span"].int, "\(name): rolled chord \(g.groupID)")
            }
            let adjusted = call["adjusted_notes"]
            XCTAssertEqual(adjusted.keys.count, arp.groupByIndex.count, "\(name): snapped notes")
            for k in adjusted.keys {
                let n = arp.adjustedNotes[Int(k)!], v = adjusted[k].array
                XCTAssertTrue(same(n.onsetQuarter, v[0].double) && same(n.durationQuarter, v[1].double)
                              && same(n.onsetBeat, v[2].double) && same(n.durationBeat, v[3].double) && n.measure == v[4].int
                              && same(n.beatInMeasure, v[5].double) && n.subdivision == v[6].int, "\(name): snapped note \(k)")
            }
            rolls += arp.groups.count

            let plan = MusicXMLWriter.plan(result)
            let dyn = fx.stages["dynamics"]
            XCTAssertEqual(plan.dynamics.map { "\($0.measure),\($0.onsetDiv),\($0.staff),\($0.marking)" },
                           dyn["events"].array.map { "\($0[0].int),\($0[1].int),\($0[2].int),\($0[3].string)" }, "\(name): dynamics")
            XCTAssertEqual(plan.wedges.map { "\($0.startMeasure),\($0.startDiv),\($0.endMeasure),\($0.endDiv),\($0.kind)" },
                           dyn["wedges"].array.map { "\($0[0].int),\($0[1].int),\($0[2].int),\($0[3].int),\($0[4].string)" },
                           "\(name): hairpins")
            XCTAssertEqual(plan.ottava.map { "\($0.staff),\($0.startMeasure),\($0.startDiv),\($0.endMeasure),\($0.endDiv),\($0.shiftType),\($0.size)" },
                           fx.stages["ottava"]["spans"].array.map {
                               "\($0[0].int),\($0[1].int),\($0[2].int),\($0[3].int),\($0[4].int),\($0[5].string),\($0[6].int)"
                           }, "\(name): octave brackets")
            brackets += plan.ottava.count

            for mode in ScoreSimplify.Mode.allCases {
                let expected = try String(contentsOf: SheetMusicFixture.url("\(name)/expected_\(mode.rawValue).musicxml"), encoding: .utf8)
                let xml = MusicXMLWriter.document(for: result, simplify: mode)
                assertSameDocument(xml, expected, "\(name) (\(mode.rawValue))")
                try assertValidMusicXML(xml, name: "\(name) (\(mode.rawValue))")
            }
        }
        // The fixtures do exercise the new marks.
        XCTAssertGreaterThan(rolls, 0)
        XCTAssertGreaterThan(brackets, 0)
        let waltz = try SheetMusicFixture.load("waltz_3_4").expectedMusicXML
        XCTAssertTrue(waltz.contains("<arpeggiate"), "waltz_3_4: rolled chords print")
        XCTAssertTrue(waltz.contains("<dynamics>"), "waltz_3_4: dynamics print")
        XCTAssertTrue(try SheetMusicFixture.load("fixture").expectedMusicXML.contains("<octave-shift"), "fixture: an 8va bracket prints")
    }

    // MARK: - Runtime configuration

    /// The bundled `MidiToScoreRuntimeConfig.json` is upstream's v0.4.0 `runtime_config.json` (v0.4.1 ships the
    /// v0.4.0 networks and config).
    func testRuntimeConfigurationLoads() throws {
        let cal = try calibration()
        XCTAssertEqual(cal.event_temp, 1.0)
        XCTAssertEqual(cal.event_bias, [0.0, 0.4, 0.2])
        XCTAssertEqual(cal.reconciler, ScorerCalibration.Reconciler(
            max_candidates_per_5min: 2500, candidate_block_size: 4, beam_width: 32, ibi_weight: 0.65, grouping_weight: 0.8,
            huber_weight: 0.5, huber_delta_bins: 1.5, fermata_cost: 4.5, metre_change_cost: 60.0, written_ts_change_cost: 18.0,
            event_logodds_scale: 1.0, downbeat_bonus: 0.0, phase_weight: 0.8, phase_resync_cost: 9.0, tempo_band_min_bin: 0,
            tempo_band_max_bin: 48, global_phase_align: true, max_ibi_delta_bins: 5, rubato_extra_cost: 1.0, subbeat_weight: 0.35,
            duration_normalize: false, missed_beat_weight: 0.5, anchor_tempo: true, anchor_max_drift_bins: 1,
            anchor_barline_drift_bins: 2))
        XCTAssertEqual(cal.beatMetreRefiner, BeatMetreRefinerConfig(
            metreChangeCost: 120.0, writtenTSChangeCost: 65.0, minDwellBars: 6, boundaryBonus: 10.0, strongBoundaryThresh: 0.25,
            writtenTSMinDwellBars: 6, groupingWeight: 1.0, downbeatWeight: 1.2, bmWTSWeight: 0.75))
        // A bundle without it.
        XCTAssertThrowsError(try SheetMusicEngine.loadCalibration(bundle: Bundle(for: SheetMusicTests.self))) {
            XCTAssertEqual($0 as? SheetMusicError, .configurationMissing)
        }
    }

    /// A configuration for another schema, model version or network shape, or with a key missing,
    /// is refused rather than defaulted.
    func testRuntimeConfigurationRejectsMismatches() throws {
        let url = try XCTUnwrap(Bundle(for: SheetMusicEngine.self).url(forResource: "MidiToScoreRuntimeConfig", withExtension: "json"))
        let base = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        func edit(_ j: inout [String: Any], _ path: [String], _ f: (inout [String: Any]) -> Void) {
            guard let key = path.first else { return f(&j) }
            var inner = j[key] as! [String: Any]
            edit(&inner, Array(path.dropFirst()), f)
            j[key] = inner
        }
        func decode(_ path: [String], _ f: (inout [String: Any]) -> Void) -> Error? {
            var j = base
            edit(&j, path, f)
            do {
                _ = try JSONDecoder().decode(ScorerCalibration.self, from: JSONSerialization.data(withJSONObject: j))
                return nil
            } catch {
                return error
            }
        }
        func missingKey(_ error: Error?) -> String? {
            if case DecodingError.keyNotFound(let key, _)? = error { return key.stringValue }
            return nil
        }
        XCTAssertNil(decode([]) { _ in }, "the bundled file itself")
        XCTAssertEqual(decode([]) { $0["schema_version"] = "2.0" } as? ScorerConfigurationError, .unsupportedSchema("2.0"))
        XCTAssertEqual(decode([]) { $0["model_version"] = "v0.2.0" } as? ScorerConfigurationError, .unsupportedModelVersion("v0.2.0"))
        XCTAssertEqual(decode(["model1"]) { $0["prior_logit_offsets"] = ["grouping": [0.1, 0.2]] } as? ScorerConfigurationError,
                       .priorLogitOffsetsUnsupported(["grouping"]))
        XCTAssertEqual(decode(["model1", "event_calib"]) { $0["event_bias"] = [0.0, 1.0] } as? ScorerConfigurationError,
                       .invalidEventBias(count: 2))
        XCTAssertEqual(decode(["models", "model1_beat_tracker"]) { $0["x_shape"] = [1, 1536, 270] } as? ScorerConfigurationError,
                       .modelMismatch(field: "model1_beat_tracker.x_shape", found: "[1, 1536, 270]", expected: "[1, 1536, 284]"))
        if case .modelMismatch(let field, _, _)? = decode(["models", "model2_pass2"], { $0["shared_encoder"] = true }) as? ScorerConfigurationError {
            XCTAssertEqual(field, "model2_pass2.shared_encoder")
        } else {
            XCTFail("a shared Pass-2 encoder is refused")
        }
        if case .modelMismatch(let field, _, _)? = decode(["models", "beat_metre_transformer"], { $0["mask_shape"] = [1, 512] })
            as? ScorerConfigurationError {
            XCTAssertEqual(field, "beat_metre_transformer.mask_shape")
        } else {
            XCTFail("a BeatMetre window of another length is refused")
        }
        XCTAssertEqual(missingKey(decode(["model1", "reconciler_config"]) { $0["subbeat_weight"] = nil }), "subbeat_weight")
        XCTAssertEqual(missingKey(decode(["beat_metre_refiner"]) { $0["bm_wts_weight"] = nil }), "bm_wts_weight")
        XCTAssertNotNil(missingKey(decode(["model1"]) { $0["prior_logit_offsets"] = nil }))
        XCTAssertNotNil(missingKey(decode([]) { $0["beat_metre_refiner"] = nil }))
    }

    // MARK: - Input contract

    /// The scorer reads a transcription's offsets as its `noteEnd` says: key releases (model v0.5.0 on,
    /// stored format 2) as `.keyRelease`, sounding lengths (earlier models, format 1) as `.sustainExtended`.
    /// The scorer input numbers the notes in order and gives the on/off pedal a depth of 1, either way.
    func testScorerOffsetsFollowTheTranscriptionsNoteEnd() throws {
        XCTAssertEqual(SheetMusicPipeline.noteOffsets(for: .keyRelease), .keyRelease)
        XCTAssertEqual(SheetMusicPipeline.noteOffsets(for: .soundEnd), .sustainExtended)
        let notes = [TranscribedNote(onset: 1, offset: 2, key: 64, velocity: 80), TranscribedNote(onset: 0.5, offset: 0.5, key: 60, velocity: 70)]
        let pedals = [SustainPedalEvent(onset: 0.2, offset: 1.5)]
        for (noteEnd, offsets) in [(NoteEnd.keyRelease, NoteOffsets.keyRelease), (.soundEnd, .sustainExtended)] {
            // As the library reopens it: the stored format version says what the offsets mean.
            let stored = try TranscriptionEvents.decode(try TranscriptionEvents(notes: notes, pedals: pedals, noteEnd: noteEnd).encoded())
            let transcription = Transcription(audioFileUrl: URL(filePath: "/dev/null"), notes: stored.notes, pedals: stored.pedals,
                                              noteEnd: stored.noteEnd)
            let input = SheetMusicPipeline.input(from: transcription)
            XCTAssertEqual(input.offsets, offsets, "\(noteEnd)")
            XCTAssertEqual(input.notes, [ScorerNote(id: "n0", onset: 0.5, offset: 0.5, pitch: 60, velocity: 70),
                                         ScorerNote(id: "n1", onset: 1, offset: 2, pitch: 64, velocity: 80)])
            XCTAssertEqual(input.pedals, [ScorerPedal(onset: 0.2, offset: 1.5, value: 1)])
        }
        // A fresh transcription is key-release (what `TranscriptionEngine` returns since v0.5.0).
        XCTAssertEqual(SheetMusicPipeline.input(from: Transcription(audioFileUrl: URL(filePath: "/dev/null"), notes: notes)).offsets,
                       .keyRelease)
        XCTAssertEqual(SheetMusicPipeline.input(from: Transcription(audioFileUrl: URL(filePath: "/dev/null"), notes: notes), offsets: .sustainExtended).offsets,
                       .sustainExtended)
        XCTAssertEqual(NoteOffsets.keyRelease.semantics, 0.0)
        XCTAssertEqual(NoteOffsets.sustainExtended.semantics, 1.0)
    }

    /// A key-release fixture (with its pedal presses) and a sustain-extended one, as app transcriptions with
    /// the matching `noteEnd`, give the reference's scorer input: the same notes, pedals and offset
    /// semantics, so the replay parity tests cover what the app scores. Notes are compared as sets, since
    /// the app renumbers them in its own order.
    func testTranscriptionsGiveTheReferenceScorerInput() throws {
        for (name, noteEnd) in [("fixture_fr", NoteEnd.keyRelease), ("waltz_3_4_fr", .keyRelease),
                                ("fixture", .soundEnd), ("waltz_3_4", .soundEnd)] {
            let fx = try SheetMusicFixture.load(name)
            let reference = fx.scorerInput
            let transcription = Transcription(audioFileUrl: URL(filePath: "/dev/null"), notes: reference.notes.map {
                TranscribedNote(onset: $0.onset, offset: $0.offset, key: $0.pitch, velocity: $0.velocity)
            }, pedals: reference.pedals.map { SustainPedalEvent(onset: $0.onset, offset: $0.offset) }, noteEnd: noteEnd)
            let input = SheetMusicPipeline.input(from: transcription)
            XCTAssertEqual(input.offsets, reference.offsets, name)
            func key(_ n: ScorerNote) -> [Double] { [n.onset, Double(n.pitch), n.offset, Double(n.velocity)] }
            XCTAssertEqual(input.notes.map(key).sorted { $0.lexicographicallyPrecedes($1) },
                           reference.notes.map(key).sorted { $0.lexicographicallyPrecedes($1) }, name)
            // The app's pedal is on/off (depth 1); the reference's depths are not compared.
            XCTAssertTrue(input.pedals.allSatisfy { $0.value == 1 }, name)
            XCTAssertEqual(input.pedals.map { [$0.onset, $0.offset] },
                           reference.pedals.map { [$0.onset, $0.offset] }.sorted { $0[0] < $1[0] }, name)
            if noteEnd == .keyRelease {
                XCTAssertFalse(input.pedals.isEmpty, "\(name): a key-release piece carries its pedal")
            }
        }
    }

    /// A key release at or before its onset sounds for 20 ms, as upstream reads key-release MIDI;
    /// sustain-extended offsets are left to the encoders' minimum duration.
    func testKeyReleaseAtOrBeforeTheOnsetSoundsFor20ms() {
        let notes = [ScorerNote(id: "a", onset: 1, offset: 1, pitch: 60, velocity: 64),
                     ScorerNote(id: "b", onset: 2, offset: 1.5, pitch: 62, velocity: 64),
                     ScorerNote(id: "c", onset: 3, offset: 3.5, pitch: 64, velocity: 64)]
        XCTAssertEqual(SheetMusicPipeline.scoredNotes(ScorerInput(notes: notes, pedals: [], offsets: .keyRelease)).map(\.offset),
                       [1 + 0.02, 2 + 0.02, 3.5])
        XCTAssertEqual(SheetMusicPipeline.scoredNotes(ScorerInput(notes: notes, pedals: [], offsets: .sustainExtended)), notes)
    }

    /// The input's offset semantics reach the Model 1 frame features (channel 179) and the Model 2
    /// note features (column 24): a key-release fixture scored as sustain-extended differs exactly there.
    func testNoteOffsetsReachTheFeatures() throws {
        let fx = try SheetMusicFixture.load("waltz_3_4_fr")
        XCTAssertEqual(fx.offsets, .keyRelease)
        for offsets in [NoteOffsets.keyRelease, .sustainExtended] {
            var input = fx.scorerInput
            input.offsets = offsets
            let runner = ReplayRunner(fx)
            let trace = SheetMusicTrace()
            _ = try SheetMusicPipeline.score(input, title: fx.title, calibration: calibration(), runner: runner, trace: trace)
            let frames = try XCTUnwrap(trace.beatTrackerFeatures)
            XCTAssertTrue((0..<frames.rows).allSatisfy { frames.values[$0 * frames.cols + 179] == Float(offsets.semantics) })
            let pass1 = try XCTUnwrap(runner.received["m2_pass1"])
            XCTAssertFalse(pass1.isEmpty)
            for window in pass1 {
                for row in 0..<ScorerVocab.m2WindowNotes where window.mask[row] > 0.5 {
                    XCTAssertEqual(window.x[row * ScorerVocab.m2Pass1Dim + 24], Float(offsets.semantics))
                }
            }
            let m1Diffs = runner.inputDiffs.filter { $0.hasPrefix("m1[") }
            if offsets == .keyRelease {
                XCTAssertEqual(runner.inputDiffs, [], "the reference's input mode")
            } else {
                XCTAssertFalse(m1Diffs.isEmpty, "sustain-extended features are not the key-release ones")
            }
        }
    }

    // MARK: - Reconciler locks

    func testReconcilerABIVersion() throws {
        XCTAssertEqual(Reconciler.requiredABIVersion, 5)
        XCTAssertNoThrow(try Reconciler.checkABIVersion())
    }

    /// User locks (`ReconcilerLock`, from the correction UI) reach the Rust reconciler through the v5
    /// C ABI: on the recorded emissions, every lock case gives the grid
    /// `reconcile_beats_semi_markov(emissions, locks)` gives in Python.
    func testReconcilerLocksMatchReference() throws {
        let cases = try SheetMusicFixture.json("locks.json").array
        XCTAssertEqual(cases.count, 24)
        for c in cases {
            let name = c["fixture"].string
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
            let grid = try Reconciler.reconcile(SheetMusicFixture.load(name).emissions, calibration: calibration(), locks: locks)
            var expected = BeatGrid(beatsSec: c["beats_sec"].array.map(\.double), downbeatIndices: c["downbeat_indices"].array.map(\.int),
                                    metreSegments: SheetMusicFixture.segments(c["metre_segments"]), pickupBeats: c["pickup_beats"].int,
                                    tempoBPMMedian: c["tempo_bpm_median"].double, beatConfidences: c["beat_confidences"].array.map(\.double))
            expected.debug = SheetMusicFixture.debug(c["debug"])
            assertGrid(grid, expected, "\(name) \(c["name"].string)")
        }
    }

    /// The grid moves the way the locks say: on `fixture` (4/4, 40 beats in 10 bars of 4), a
    /// whole-piece 3-sim grouping lock gives bars of 3, and a downbeat lock on beat 1 makes it a
    /// one-beat pickup.
    func testGroupingAndDownbeatLocksChangeTheGrid() throws {
        let em = try SheetMusicFixture.load("fixture").emissions
        let free = try Reconciler.reconcile(em, calibration: calibration())
        XCTAssertEqual(free.beatsSec.count, 41)
        XCTAssertEqual(free.downbeatIndices.first, 0)
        XCTAssertEqual(free.metreSegments.map(\.pulseGroupingID), [2])
        XCTAssertEqual(free.timeSignature.description, "4/4")

        let grouped = try Reconciler.reconcile(em, calibration: calibration(), locks: [
            ReconcilerLock(kind: .grouping(1), timeSec: 0, endTimeSec: nil),
        ])
        XCTAssertEqual(grouped.metreSegments.map(\.pulseGroupingID), [1])
        XCTAssertEqual(grouped.beatsSec.count, 40)
        XCTAssertEqual(Array(grouped.downbeatIndices.prefix(4)), [1, 4, 7, 10])
        XCTAssertTrue(zip(grouped.downbeatIndices, grouped.downbeatIndices.dropFirst()).allSatisfy { $1 - $0 == 3 })

        let downbeat = try Reconciler.reconcile(em, calibration: calibration(), locks: [
            ReconcilerLock(kind: .downbeat, timeSec: free.beatsSec[1], endTimeSec: nil),
        ])
        XCTAssertEqual(downbeat.beatsSec.count, 41)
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
        let result = try SheetMusicPipeline.score(fx.scorerInput, title: fx.title, calibration: calibration(), runner: models,
                                                  locks: [ReconcilerLock(kind: .grouping(1), timeSec: 0, endTimeSec: nil)], trace: trace)
        let prepended = try XCTUnwrap(trace.prependedGrid)
        let refined = try XCTUnwrap(trace.refinedGrid)
        XCTAssertGreaterThan(try XCTUnwrap(trace.trimOffsetSec), 0, "the modulation fixture starts after a silence")
        XCTAssertEqual(prepended.metreSegments.map(\.pulseGroupingID), [1])
        XCTAssertNil(trace.beatMetre, "BeatMetre does not run on a locked metre")
        XCTAssertEqual(refined.beatsSec, prepended.beatsSec)
        XCTAssertEqual(refined.downbeatIndices, prepended.downbeatIndices)
        XCTAssertEqual(refined.metreSegments, prepended.metreSegments)
        XCTAssertEqual(result.grid.metreSegments.map(\.pulseGroupingID), [1])
        XCTAssertTrue(result.grid.metreSegments.allSatisfy { $0.beatsPerBar == 3 })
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
        XCTAssertThrowsError(try SheetMusicPipeline.score(ScorerInput(notes: [], pedals: [], offsets: .sustainExtended), title: "",
                                                          calibration: calibration(),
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
        // A finite zero or negative duration is accepted (see `scoredNotes`).
        XCTAssertNoThrow(try SheetMusicPipeline.validate(notes: [note(2, 1), note(1, 1)], pedals: []))
    }

    // MARK: - Core ML parity (bundled FP16 models vs the recorded JAX outputs)

    func testCoreMLParityCPU() throws { try checkCoreMLParity(.cpuOnly) }
    func testCoreMLParityAll() throws { try checkCoreMLParity(.all) }

    /// A row whose two best reference logits are closer than this is a near-tie: the reference
    /// itself barely prefers one class, so FP16 rounding may pick the other. Such rows are left out
    /// of the argmax agreement (they still count towards the largest logit error). The rows FP16
    /// has been seen to flip had margins of 0.0032 and 0.0055 (staff head, sections_4_4, all
    /// compute units); 0.05 is ten times that and about the largest single-logit error the
    /// decisive heads show (0.02 to 0.09). Margins do not stop there, though: some heads decide
    /// rows by a tenth of a logit (sections_4_4's staff head has 34 of 192 rows below 0.1), so the
    /// test prints the smallest margin it kept.
    static let nearTieMargin: Float = 0.05
    /// At most this share of a fixture's rows on the decisive heads may be near-ties, so the
    /// agreement still covers nearly every decision. Which rows are near-ties depends only on the
    /// stored reference, so this checks the fixtures and the threshold, not Core ML.
    static let maxNearTieShare = 0.02

    private func checkCoreMLParity(_ units: MLComputeUnits) throws {
        let models = try CoreMLScoreModels(computeUnits: units, bundle: Bundle(for: SheetMusicEngine.self))
        let label = TranscriptionEngine.describe(units)
        for name in SheetMusicFixture.names {
            let fx = try SheetMusicFixture.load(name)
            var worst: [String: Float] = [:]
            /// Rows whose argmax agrees, rows compared (near-ties left out), near-ties left out.
            var argmaxAgree: [String: (agree: Int, total: Int, nearTies: Int)] = [:]
            /// The smallest reference margin among the rows compared, per head.
            var smallestMargin: [String: Float] = [:]
            func compare(_ head: String, _ a: [Float], _ b: [Float], width: Int, validRows: [Bool]) {
                var maxErr: Float = 0
                var agree = 0, total = 0, nearTies = 0
                for r in 0..<validRows.count where validRows[r] {
                    var ia = 0, ib = 0
                    for k in 0..<width {
                        let i = r * width + k
                        maxErr = max(maxErr, abs(a[i] - b[i]))
                        if a[i] > a[r * width + ia] { ia = k }
                        if b[i] > b[r * width + ib] { ib = k }
                    }
                    guard width > 1 else { continue }   // one logit: no argmax to compare
                    // The reference's margin: its best logit over its runner-up.
                    let runnerUp = (0..<width).filter { $0 != ib }.map { b[r * width + $0] }.max()!
                    let margin = b[r * width + ib] - runnerUp
                    if margin < Self.nearTieMargin {
                        nearTies += 1
                        continue
                    }
                    smallestMargin[head] = min(smallestMargin[head] ?? .infinity, margin)
                    total += 1
                    if ia == ib { agree += 1 }
                }
                worst[head] = max(worst[head] ?? 0, maxErr)
                let prev = argmaxAgree[head] ?? (0, 0, 0)
                argmaxAgree[head] = (prev.agree + agree, prev.total + total, prev.nearTies + nearTies)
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
                let s = argmaxAgree[k]!
                var text = "\(k) max|Δ| \(String(format: "%.4f", worst[k]!))"
                if s.total + s.nearTies > 0 {
                    text += " argmax \(s.agree)/\(s.total) near-ties left out \(s.nearTies)"
                    if let m = smallestMargin[k] { text += " smallest margin kept \(String(format: "%.4f", m))" }
                }
                return text
            }
            print("[SheetMusic] Core ML \(label) \(name): \(summary.joined(separator: "; "))")
            // FP16 weights: logits stay within a few tenths of the FP32 reference; the decisive heads agree.
            for (head, err) in worst { XCTAssertLessThan(err, 0.5, "\(label) \(name) \(head)") }
            let decisive = ["event", "onset", "duration", "staff", "spelling"]
            for head in decisive {
                let s = argmaxAgree[head]!
                XCTAssertGreaterThanOrEqual(Double(s.agree), 0.99 * Double(s.total), "\(label) \(name) \(head) argmax agreement")
            }
            let nearTies = decisive.reduce(0) { $0 + argmaxAgree[$1]!.nearTies }
            let rows = decisive.reduce(0) { $0 + argmaxAgree[$1]!.total + argmaxAgree[$1]!.nearTies }
            print("[SheetMusic] Core ML \(label) \(name): near-ties left out \(nearTies) of \(rows) rows (" +
                  decisive.map { "\($0) \(argmaxAgree[$0]!.nearTies)" }.joined(separator: ", ") + ")")
            XCTAssertLessThanOrEqual(Double(nearTies), Self.maxNearTieShare * Double(rows), "\(label) \(name) near-ties left out")
        }
    }

    // MARK: - End to end with Core ML

    func testEndToEndCoreMLCPUMatchesReference() throws { try checkEndToEnd(.cpuOnly) }
    func testEndToEndCoreMLAllMatchesReference() throws { try checkEndToEnd(.all) }

    /// The FP16 models change a few logits; the beat count, the downbeats (which beats start bars), the
    /// pickup, the time signatures and the key segments must still match the reference exactly (beat times
    /// may move slightly). The voice decoder links each note to an earlier one by its affinities,
    /// so one changed affinity can move a run of notes to the other lane: it gets a looser bound.
    private func checkEndToEnd(_ units: MLComputeUnits) throws {
        let models = try CoreMLScoreModels(computeUnits: units, bundle: Bundle(for: SheetMusicEngine.self))
        let label = TranscriptionEngine.describe(units)
        for name in SheetMusicFixture.names {
            let fx = try SheetMusicFixture.load(name)
            let started = ContinuousClock.now
            let result = try SheetMusicPipeline.score(fx.scorerInput, title: fx.title, calibration: calibration(), runner: models)
            let elapsed = ContinuousClock.now - started
            let e = fx.expected
            let expectedNotes = e["notes"].array
            XCTAssertEqual(result.grid.beatsSec.count, e["beats_sec"].array.count, "\(label) \(name): beats")
            XCTAssertEqual(result.grid.downbeatIndices, e["downbeat_indices"].array.map(\.int), "\(label) \(name): bars")
            XCTAssertEqual(result.grid.pickupBeats, e["pickup_beats"].int, "\(label) \(name): pickup")
            XCTAssertEqual(result.grid.metreSegments.map(\.timeSignature.description),
                           e["metre_segments"].array.map { $0["time_signature"].string }, "\(label) \(name): time signatures")
            XCTAssertEqual(result.keySegments.map { [$0.fifths, $0.startBar, $0.endBar] },
                           e["key_segments"].array.map { [$0[2].int, $0[0].int, $0[1].int] }, "\(label) \(name): keys")
            XCTAssertEqual(result.keyMode, e["key_mode"].string, "\(label) \(name): mode")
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

    /// The engine scores the input with its offset semantics and keeps Model 1's output per
    /// transcription and semantics.
    func testEngineCachesBeatsPerOffsetSemantics() async throws {
        let fx = try SheetMusicFixture.load("fixture_fr")
        let transcription = Transcription(audioFileUrl: URL(filePath: "/dev/null"), notes: fx.scorerInput.notes.map {
            TranscribedNote(onset: $0.onset, offset: $0.offset, key: $0.pitch, velocity: $0.velocity)
        }, pedals: fx.scorerInput.pedals.map { SustainPedalEvent(onset: $0.onset, offset: $0.offset) })
        XCTAssertTrue(fx.scorerInput.pedals.allSatisfy { $0.value == 1 }, "the app's on/off pedal")
        let engine = SheetMusicEngine(computeUnits: .cpuOnly)
        let keyRelease = try await engine.sheet(for: transcription, noteOffsets: .keyRelease, title: fx.title, progress: { _ in })
        let first = await engine.lastTimings
        XCTAssertEqual(first?.reusedBeats, false)
        _ = try await engine.sheet(for: transcription, noteOffsets: .sustainExtended, title: fx.title, progress: { _ in })
        let other = await engine.lastTimings
        XCTAssertEqual(other?.reusedBeats, false, "Model 1 reads the offset semantics")
        let again = try await engine.sheet(for: transcription, noteOffsets: .keyRelease, title: fx.title, progress: { _ in })
        let third = await engine.lastTimings
        XCTAssertEqual(third?.reusedBeats, false, "only the last transcription and semantics are kept")
        XCTAssertEqual(again.document, keyRelease.document)
        _ = try await engine.sheet(for: transcription, noteOffsets: .keyRelease, title: fx.title, progress: { _ in })
        let fourth = await engine.lastTimings
        XCTAssertEqual(fourth?.reusedBeats, true)
        // The key-release score is the reference's (up to the FP16 models): same bars and metre.
        XCTAssertEqual(keyRelease.result.grid.downbeatIndices.count, fx.expected["downbeat_indices"].array.count)
        XCTAssertEqual(keyRelease.result.grid.metreSegments.map(\.timeSignature.description),
                       fx.expected["metre_segments"].array.map { $0["time_signature"].string })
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
        // Every export is A4 (595 x 842 pt), whatever the device region.
        let pdf = try await ScorePDFRenderer.pdf(document: fx.expectedMusicXML, title: fx.title)
        let document = try XCTUnwrap(PDFDocument(data: pdf.data))
        print("[SheetMusic] fixture PDF A4: pages=\(pdf.pageCount) bytes=\(pdf.data.count)")
        XCTAssertGreaterThanOrEqual(pdf.pageCount, 1)
        XCTAssertEqual(document.pageCount, pdf.pageCount)
        XCTAssertEqual(pdf.pageCount, 1, "page count changed")
        XCTAssertGreaterThan(pdf.data.count, 20_000, "suspiciously small")
        XCTAssertEqual(document.documentAttributes?[PDFDocumentAttribute.titleAttribute] as? String, fx.title)
        for index in 0..<document.pageCount {
            let page = try XCTUnwrap(document.page(at: index))
            let bounds = page.bounds(for: .mediaBox)
            XCTAssertEqual(bounds.width, 595.28, accuracy: 0.5)
            XCTAssertEqual(bounds.height, 841.89, accuracy: 0.5)
            // Vector output keeps text as text: the measure numbers and the page number.
            let text = page.string ?? ""
            let words = text.split(whereSeparator: \.isWhitespace)
            XCTAssertTrue(words.contains("\(index + 1)"), "page \(index + 1): \(text)")
            // Not just the page number the composer adds: the score's own text (measure numbers) too.
            XCTAssertGreaterThan(words.count, 1, "page \(index + 1) looks blank: \(text)")
            if index == 0 { XCTAssertTrue(text.contains(fx.title), "title missing: \(text)") }
        }
        let again = try await ScorePDFRenderer.pdf(document: fx.expectedMusicXML, title: fx.title)
        XCTAssertEqual(again.pageCount, pdf.pageCount)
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
        async let exported = ScorePDFRenderer.pdf(document: xml, title: "Large")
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

    /// Two measures the v0.3.0 writer produced for La Campanella: a voice that skips short spans
    /// with <forward> between triplet sixteenths. OSMD 3.0.0 throws on them as written ("Invalid
    /// note initialization object"); the page draws them with each <forward> as a hidden rest,
    /// on screen and in the PDF.
    @MainActor
    func testForwardBetweenTupletsDraws() async throws {
        let xml = try String(contentsOf: SheetMusicFixture.url("renderer/forward_between_tuplets.musicxml"), encoding: .utf8)
        XCTAssertTrue(xml.contains("<forward>"))
        try await onWorkingWebKit {
            let page = try XCTUnwrap(ScoreWebView.pageURL)
            let configuration = WKWebViewConfiguration()
            configuration.websiteDataStore = .nonPersistent()
            try await ScoreWebView.blockNetwork(in: configuration.userContentController)
            let webView = WKWebView(frame: CGRect(x: 0, y: 0, width: 402, height: 800), configuration: configuration)
            let loaded = NavigationWaiter()
            webView.navigationDelegate = loaded
            webView.loadFileURL(page, allowingReadAccessTo: page.deletingLastPathComponent())
            try await loaded.wait()
            let svgs = try await webView.callAsyncJavaScript("return await renderScore(xml);", arguments: ["xml": xml],
                                                             contentWorld: .page)
            XCTAssertEqual(svgs as? Int, 1)
            let shown = try await webView.callAsyncJavaScript("""
                const heads = Array.from(document.querySelectorAll('#score .vf-notehead'));
                return [osmd.GraphicSheet.MeasureList.length,
                        heads.filter((g) => g.getAttribute('fill') !== '#00000000').length];
                """, contentWorld: .page) as? [Int]
            // Both measures, and a visible head for every note and written rest: the hidden rests
            // are drawn transparent.
            let visible = (xml.components(separatedBy: "<pitch>").count - 1) + (xml.components(separatedBy: "<rest").count - 1)
            XCTAssertEqual(shown, [2, visible])

            let pdf = try await ScorePDFRenderer.pdf(document: xml, title: "Forward between tuplets")
            XCTAssertEqual(PDFDocument(data: pdf.data)?.pageCount, pdf.pageCount)
            XCTAssertEqual(pdf.pageCount, 1)
        }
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
    }

    // MARK: - PDF cache

    /// Requests for the same PDF share one rendering, and a made PDF is reused.
    @MainActor
    func testPDFCacheSharesOneRendering() async throws {
        let stub = StubPDFRenderer()
        let cache = ScorePDFCache(render: stub.render)
        async let first = cache.pdf(document: "a", title: "A")
        async let second = cache.pdf(document: "a", title: "A")
        try await Self.until { stub.calls == 1 }
        stub.released = true
        let pages = try await [first.pageCount, second.pageCount]
        XCTAssertEqual(pages, [1, 1])
        _ = try await cache.pdf(document: "a", title: "A")
        XCTAssertEqual(stub.calls, 1, "the made PDF is reused")
        _ = try await cache.pdf(document: "b", title: "A")
        XCTAssertEqual(stub.calls, 2, "a changed document is drawn again")
    }

    /// Cancelling the only request (Cancel, or leaving the screen) stops the rendering, and the
    /// next request draws the PDF afresh.
    @MainActor
    func testPDFCacheCancelsRenderingNobodyWaitsFor() async throws {
        let stub = StubPDFRenderer()
        let cache = ScorePDFCache(render: stub.render)
        let request = Task { try await cache.pdf(document: "a", title: "A") }
        try await Self.until { stub.calls == 1 }
        request.cancel()
        try await Self.until { stub.cancellations == 1 }
        await XCTAssertThrowsCancellation(request)
        stub.released = true
        _ = try await cache.pdf(document: "a", title: "A")
        XCTAssertEqual(stub.calls, 2)
    }

    /// A cancelled request gets no PDF, but the rendering goes on for another request waiting for it.
    @MainActor
    func testPDFCacheKeepsRenderingForRemainingRequest() async throws {
        let stub = StubPDFRenderer()
        let cache = ScorePDFCache(render: stub.render)
        let cancelled = Task { try await cache.pdf(document: "a", title: "A") }
        let kept = Task { try await cache.pdf(document: "a", title: "A") }
        try await Self.until { stub.calls == 1 }
        try await Task.sleep(for: .milliseconds(50))   // both are waiting
        cancelled.cancel()
        try await Task.sleep(for: .milliseconds(50))
        stub.released = true
        let pdf = try await kept.value
        XCTAssertEqual(pdf.pageCount, 1)
        await XCTAssertThrowsCancellation(cancelled)
        XCTAssertEqual(stub.cancellations, 0)
        _ = try await cache.pdf(document: "a", title: "A")
        XCTAssertEqual(stub.calls, 1, "the PDF made for the remaining request is kept")
    }

    private struct TimedOut: Error {}

    @MainActor
    private static func until(_ condition: @MainActor () -> Bool, file: StaticString = #filePath, line: UInt = #line) async throws {
        let deadline = ContinuousClock.now + .seconds(5)
        while !condition() {
            guard ContinuousClock.now < deadline else {
                XCTFail("condition not met in time", file: file, line: line)
                throw TimedOut()
            }
            try await Task.sleep(for: .milliseconds(5))
        }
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

/// Counts ties/pedals and checks each voice of each measure sums to the measure length (a
/// voice's `<forward>` skips count towards it: the v0.3.0 writer moves secondary voices on with them).
/// Stands in for the PDF renderer: counts renderings, which wait until `released` (or are cancelled).
@MainActor
private final class StubPDFRenderer {
    var calls = 0
    var cancellations = 0
    var released = false

    nonisolated var render: ScorePDFCache.Render {
        { [self] _, _ in try await self.draw() }
    }

    private func draw() async throws -> ScorePDF {
        calls += 1
        do {
            while !released { try await Task.sleep(for: .milliseconds(5)) }
        } catch {
            cancellations += 1
            throw error
        }
        return ScorePDF(data: Data("%PDF".utf8), pageCount: 1)
    }
}

private func XCTAssertThrowsCancellation<T: Sendable>(_ task: Task<T, Error>, file: StaticString = #filePath, line: UInt = #line) async {
    do {
        _ = try await task.value
        XCTFail("expected cancellation", file: file, line: line)
    } catch {
        XCTAssertTrue(error is CancellationError, "\(error)", file: file, line: line)
    }
}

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
    private var inForward = false, forwardDuration = 0, forwardVoice = 0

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
        case "forward": inForward = true; forwardDuration = 0; forwardVoice = noteVoice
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
        case "duration" where inForward: forwardDuration = Int(value) ?? 0
        case "voice" where inForward: forwardVoice = Int(value) ?? forwardVoice
        case "backup": inBackup = false
        case "forward":
            inForward = false
            voiceTotals[forwardVoice, default: 0] += forwardDuration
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

// MARK: - Score options (which notes the score prints) and renditions

/// A sheet scored from a fixture's `expected.json` as the engine assembles it, without corrections.
private func scoredFixture(_ name: String) throws -> ScoredSheet {
    let fx = try SheetMusicFixture.load(name)
    let result = fx.expectedResult
    let printed = MusicXMLWriter.printedRecords(result)
    let autoClefs = MusicXMLWriter.estimateClefSegments(layout: printed.layout, records: printed.records)
    let drawn = printed.result
    let sections = ScoreSection.derive(result: result, corrections: ScoreCorrections(), autoClefs: autoClefs, drawn: drawn)
    let document = try MusicXMLWriter.document(printed: printed, clefSegments: nil)
    return ScoredSheet(result: result, document: document, corrections: ScoreCorrections(), sections: sections, autoClefs: autoClefs,
                       evidence: ScoreEvidence(writtenTSProbs: [], tokens: 0, trimOffsetSec: 0, notes: []), seconds: 0, drawn: drawn)
}

private func measureNumbers(_ document: String) -> [Int] {
    Array(Set(document.components(separatedBy: "<measure number=\"").dropFirst().compactMap { Int($0.prefix { $0.isNumber }) })).sorted()
}

@MainActor
final class ScoreOptionsTests: XCTestCase {
    private final class Saved {
        var options: [ScoreOptions] = []
        var fails = false
    }

    func testOptionsAreSavedVersionedAndReadBackTolerantly() throws {
        for notes in ScoreOptions.Notes.allCases {
            let options = ScoreOptions(notes: notes)
            XCTAssertEqual(ScoreOptions.decode(try options.encoded()), options)
        }
        XCTAssertEqual(String(decoding: try ScoreOptions(notes: .easy).encoded(), as: UTF8.self), #"{"formatVersion":1,"notes":"easy"}"#)
        XCTAssertTrue(ScoreOptions().isDefault)
        XCTAssertFalse(ScoreOptions(notes: .clean).isDefault)
        // Nothing saved, a value from another version, missing fields and damaged bytes read as every note.
        XCTAssertEqual(ScoreOptions.decode(nil), ScoreOptions())
        XCTAssertEqual(ScoreOptions.decode(Data(#"{"formatVersion":7,"notes":"expert"}"#.utf8)), ScoreOptions())
        XCTAssertEqual(ScoreOptions.decode(Data(#"{"formatVersion":2,"notes":"clean","other":true}"#.utf8)), ScoreOptions(notes: .clean))
        XCTAssertEqual(ScoreOptions.decode(Data("{}".utf8)), ScoreOptions())
        XCTAssertEqual(ScoreOptions.decode(Data([0xFF, 0x00])), ScoreOptions())
        for notes in ScoreOptions.Notes.allCases {
            XCTAssertFalse(notes.title.isEmpty)
            XCTAssertFalse(notes.explanation.isEmpty)
        }
    }

    /// Every fixture written with each choice of notes is upstream's document byte for byte
    /// (`build_musicxml_tree(simplify=)`), and its bars are the measures that document prints.
    func testRenditionsAreUpstreamsDocumentsForEveryChoiceOfNotes() throws {
        for name in SheetMusicFixture.names {
            let fx = try SheetMusicFixture.load(name)
            let sheet = try scoredFixture(name)
            XCTAssertEqual(sheet.document, fx.expectedMusicXML, name)
            for notes in ScoreOptions.Notes.allCases {
                let rendition = try sheet.rendition(.init(notes: notes, title: fx.title, composer: ""))
                let expected = notes == .all ? fx.expectedMusicXML
                    : try String(contentsOf: SheetMusicFixture.url("\(name)/expected_\(notes.rawValue).musicxml"), encoding: .utf8)
                XCTAssertTrue(rendition.document == expected, "\(name) (\(notes.rawValue)): byte-identical")
                XCTAssertTrue(rendition.matches(sheet: sheet, key: .init(notes: notes, title: fx.title, composer: "")))
                let bars = ScoreBars(rendition: rendition)
                XCTAssertTrue(bars.isWellFormed, "\(name) (\(notes.rawValue))")
                XCTAssertEqual(bars.bars.map(\.number), measureNumbers(rendition.document), "\(name) (\(notes.rawValue)): bars are the printed measures")
                XCTAssertEqual(rendition.drawn.grid.beatsSec, sheet.result.grid.beatsSec, "\(name): the same grid, so the same times")
            }
        }
    }

    /// The title and composer are written into the header (and drawn and printed from it); the
    /// music is the same.
    func testTitleAndComposerChangeOnlyTheHeader() throws {
        let fx = try SheetMusicFixture.load("etude_4_4")
        let sheet = try scoredFixture("etude_4_4")
        let named = try sheet.rendition(.init(notes: .all, title: "Étude in C", composer: "Carl Czerny"))
        XCTAssertTrue(named.document.contains("<work-title>Étude in C</work-title>"))
        XCTAssertTrue(named.document.contains("<creator type=\"composer\">Carl Czerny</creator>"))
        let plain = fx.expectedMusicXML.split(separator: "\n"), withNames = named.document.split(separator: "\n")
        XCTAssertEqual(withNames.count, plain.count + 1, "one line more: the composer")
        let differing = withNames.filter { !plain.contains($0) }
        XCTAssertEqual(differing.map { $0.trimmingCharacters(in: .whitespaces) },
                       ["<work-title>Étude in C</work-title>", "<creator type=\"composer\">Carl Czerny</creator>"])
        // Simplified with a composer: the simplified music under the same header.
        let easy = try sheet.rendition(.init(notes: .easy, title: "Étude in C", composer: "Carl Czerny"))
        let expectedEasy = try String(contentsOf: SheetMusicFixture.url("etude_4_4/expected_easy.musicxml"), encoding: .utf8)
        XCTAssertEqual(easy.document.split(separator: "\n").filter { !$0.contains("creator") && !$0.contains("work-title") },
                       expectedEasy.split(separator: "\n").filter { !$0.contains("creator") && !$0.contains("work-title") })
    }

    func testClefSegmentsAreFittedToTheMeasuresWritten() {
        let segs: [Int: [MusicXMLWriter.ClefSegment]] = [1: [.init(startBar: 0, endBar: 4, clef: .treble), .init(startBar: 4, endBar: 10, clef: .bass)]]
        XCTAssertEqual(ScoredSheet.fitted(segs, numBars: 6)[1], [.init(startBar: 0, endBar: 4, clef: .treble), .init(startBar: 4, endBar: 6, clef: .bass)])
        XCTAssertEqual(ScoredSheet.fitted(segs, numBars: 3)[1], [.init(startBar: 0, endBar: 3, clef: .treble)])
        XCTAssertEqual(ScoredSheet.fitted(segs, numBars: 12)[1], [.init(startBar: 0, endBar: 4, clef: .treble), .init(startBar: 4, endBar: 12, clef: .bass)])
    }

    /// The screen, the shared file and the roll never show a rendition of other options: a change
    /// of options is saved, then written; meanwhile the older rendition stays on screen but is not
    /// up to date (sharing waits). Adjusting shows the sheet as scored, every note.
    func testOptionChangesNeverShowAStaleScore() async throws {
        let fx = try SheetMusicFixture.load("etude_4_4")
        let sheet = try scoredFixture("etude_4_4")
        let easyXML = try String(contentsOf: SheetMusicFixture.url("etude_4_4/expected_easy.musicxml"), encoding: .utf8)
        let cleanXML = try String(contentsOf: SheetMusicFixture.url("etude_4_4/expected_clean.musicxml"), encoding: .utf8)
        let saved = Saved()
        let model = SheetMusicModel(stored: nil, options: ScoreOptions(notes: .easy), title: fx.title,
                                    score: { _, _ in sheet }, save: { _ in },
                                    saveOptions: { options in
                                        if saved.fails { throw CocoaError(.fileWriteNoPermission) }
                                        saved.options.append(options)
                                    })
        await model.load()
        XCTAssertTrue(model.isUpToDate, "the first score shown is written with the piece's options")
        XCTAssertEqual(model.document, easyXML)
        XCTAssertEqual(model.readingDocument, easyXML)
        let revision = model.sheetRevision

        model.isAdjusting = true
        XCTAssertEqual(model.document, sheet.document, "adjusting shows every note")
        XCTAssertEqual(model.readingDocument, easyXML, "sharing is still the score as read")
        XCTAssertGreaterThan(model.sheetRevision, revision, "the view redraws")
        XCTAssertTrue(model.canEdit)
        model.isAdjusting = false
        XCTAssertEqual(model.document, easyXML)

        model.setOptions(ScoreOptions(notes: .clean))
        XCTAssertEqual(saved.options, [ScoreOptions(notes: .clean)], "saved before it is written")
        XCTAssertFalse(model.isUpToDate, "nothing is shared until the new choice is written")
        XCTAssertTrue(model.isWriting)
        await model.waitForRendition()
        XCTAssertTrue(model.isUpToDate)
        XCTAssertFalse(model.isWriting)
        XCTAssertEqual(model.document, cleanXML)

        // A rename while the sheet is open.
        model.setNames(title: "Renamed", composer: "Someone")
        XCTAssertFalse(model.isUpToDate)
        await model.waitForRendition()
        XCTAssertTrue(try XCTUnwrap(model.readingDocument).contains("<work-title>Renamed</work-title>"))
        XCTAssertTrue(try XCTUnwrap(model.readingDocument).contains("<creator type=\"composer\">Someone</creator>"))

        // The shared MusicXML file is the score as read.
        let url = try MusicXMLExport(title: "Renamed", document: try XCTUnwrap(model.readingDocument)).writeTemporaryFile()
        defer { try? FileManager.default.removeItem(at: url) }
        XCTAssertEqual(try String(contentsOf: url, encoding: .utf8), model.readingDocument)

        // Options that can't be saved are not taken.
        saved.fails = true
        let before = model.document
        model.setOptions(ScoreOptions(notes: .all))
        XCTAssertEqual(model.options, ScoreOptions(notes: .clean))
        XCTAssertNotNil(model.notice)
        XCTAssertTrue(model.isUpToDate)
        XCTAssertEqual(model.document, before)
    }

    /// A change of options while another is being written: only the newest is shown.
    func testOnlyTheNewestRenditionIsShown() async throws {
        let fx = try SheetMusicFixture.load("waltz_3_4")
        let sheet = try scoredFixture("waltz_3_4")
        let model = SheetMusicModel(stored: nil, title: fx.title, score: { _, _ in sheet }, save: { _ in })
        await model.load()
        XCTAssertEqual(model.document, fx.expectedMusicXML)
        model.setOptions(ScoreOptions(notes: .easy))
        model.setOptions(ScoreOptions(notes: .clean))
        model.setOptions(ScoreOptions(notes: .all))
        await model.waitForRendition()
        XCTAssertTrue(model.isUpToDate)
        XCTAssertEqual(model.document, fx.expectedMusicXML)
    }

    /// The session keeps renditions by sheet and key: asked again it writes nothing; another
    /// scoring of the same piece (other corrections) is another sheet.
    func testSessionKeepsRenditionsBySheetAndKey() async throws {
        let session = SheetScoreSession()
        let sheet = try scoredFixture("jig_6_8")
        let key = SheetRendition.Key(notes: .easy, title: "Jig", composer: "")
        XCTAssertNil(session.finishedRendition(of: sheet, key))
        let first = try await session.rendition(of: sheet, key)
        XCTAssertEqual(session.finishedRendition(of: sheet, key)?.document, first.document)
        let again = try await session.rendition(of: sheet, key)
        XCTAssertEqual(again.document, first.document)
        XCTAssertNil(session.finishedRendition(of: sheet, .init(notes: .clean, title: "Jig", composer: "")))
        let rescored = try scoredFixture("jig_6_8")
        XCTAssertNil(session.finishedRendition(of: rescored, key), "a rendition belongs to the sheet it was written from")
    }
}

// MARK: - Repeats folded (upstream's detect_repeats)

@MainActor
final class ScoreRepeatsTests: XCTestCase {
    static let repeatCases = ["etude_4_4", "modulation_4_4", "sections_4_4", "pickup_4_4", "etude_4_4__rep2_4_1",
                              "etude_4_4__rep3_4_2", "jig_6_8__rep1_4_0", "sections_4_4__rep3_4_0", "sections_4_4__rep2_4_1",
                              "fixture_fr__rep1_4_1", "waltz_3_4__two", "etude_4_4__both_treble"]

    private func clefs(_ e: JSONValue) -> [Int: [MusicXMLWriter.ClefSegment]]? {
        guard e.has("clef_segments") else { return nil }
        var out: [Int: [MusicXMLWriter.ClefSegment]] = [:]
        for k in e["clef_segments"].keys {
            out[Int(k)!] = e["clef_segments"][k].array.map {
                .init(startBar: $0[0].int, endBar: $0[1].int, clef: MusicXMLWriter.Clef(rawValue: $0[2].string)!)
            }
        }
        return out
    }

    /// Writer cases (`tools/sheet-music/make_repeat_cases.py`): fixtures as they are and with
    /// passages copied (first and second endings of one and two bars, two repeats in a piece, next
    /// to a key change, key-release pedalling, explicit clefs), folded by upstream v0.4.3 with
    /// `detect_repeats=True`, with and without simplification. Byte for byte, and the repeat map
    /// (passes, endings, measures printed, the playthrough's times) exactly.
    func testRepeatCasesMatchUpstream() throws {
        var folded = 0, voltas = 0
        for name in Self.repeatCases {
            let e = try SheetMusicFixture.json("repeat_cases/\(name).json")
            let result = SheetMusicFixture.result(e, title: e["title"].string)
            func reference(_ suffix: String) throws -> String {
                try String(contentsOf: SheetMusicFixture.url("repeat_cases/\(name).rep\(suffix).musicxml"), encoding: .utf8)
            }
            let clefs = clefs(e)
            for mode in [nil] + ScoreSimplify.Mode.allCases.map(Optional.some) {
                let suffix = mode.map { ".\($0.rawValue)" } ?? ""
                let doc = try MusicXMLWriter.document(for: result, clefSegments: clefs, autoClefs: true, simplify: mode, detectRepeats: true)
                XCTAssertTrue(doc == (try reference(suffix)), "\(name)\(suffix): byte-identical")
            }
            let map = MusicXMLWriter.printedRecords(result, detectRepeats: true).repeats
            let ref = try SheetMusicFixture.json("repeat_cases/\(name).map.json")
            let refReps = ref.isNull ? [] : ref["repeats"].array
            XCTAssertEqual(map.repeats.count, refReps.count, name)
            func pair(_ v: JSONValue) -> ClosedRange<Int>? { v.isNull ? nil : v[0].int...v[1].int }
            for (a, b) in zip(map.repeats, refReps) {
                XCTAssertEqual(a.section.pass1, pair(b["unfolded_pass1"]), name)
                XCTAssertEqual(a.section.pass2, pair(b["unfolded_pass2"]), name)
                XCTAssertEqual(a.section.volta1, pair(b["volta1_unfolded"]), name)
                XCTAssertEqual(a.section.volta2, pair(b["volta2_unfolded"]), name)
                XCTAssertEqual(a.visualBody, pair(b["visual_body"]), name)
                XCTAssertEqual(pyRoundDigits(a.section.pitchF1, 6), b["similarity"]["pitch_f1"].double, name)
                if a.section.volta1 != nil { voltas += 1 }
            }
            if !ref.isNull {
                folded += 1
                let timeline = ref["playthrough_timeline"].array
                XCTAssertEqual(map.timeline.count, timeline.count, name)
                for (a, b) in zip(map.timeline, timeline) {
                    XCTAssertEqual(a.pass, b["pass_index"].int, name)
                    XCTAssertEqual(a.unfolded, pair(b["unfolded_measures"]), name)
                    XCTAssertEqual(a.visual, pair(b["visual_measures"]), name)
                    XCTAssertEqual(a.startSec.bitPattern, b["start_sec"].double.bitPattern, name)
                    XCTAssertEqual(a.endSec.bitPattern, b["end_sec"].double.bitPattern, name)
                }
                for k in ref["unfolded_to_visual"].keys {
                    XCTAssertEqual(map.unfoldedToVisual[Int(k)!], ref["unfolded_to_visual"][k].int, "\(name) bar \(k)")
                }
            } else {
                XCTAssertFalse(map.isFolded, name)
                XCTAssertEqual(try reference(""), try MusicXMLWriter.document(for: result, clefSegments: clefs), "\(name): nothing folded")
            }
        }
        XCTAssertGreaterThanOrEqual(folded, 10, "the cases fold")
        XCTAssertGreaterThanOrEqual(voltas, 3, "the cases have endings")
    }

    /// The app may refuse a repeat found; refusing all writes the piece out as it was played.
    func testARefusedRepeatIsWrittenOut() throws {
        let fx = try SheetMusicFixture.load("etude_4_4")
        let result = fx.expectedResult
        let none = MusicXMLWriter.printedRecords(result, detectRepeats: true, keepRepeat: { _ in false })
        XCTAssertFalse(none.repeats.isFolded)
        XCTAssertEqual(try MusicXMLWriter.document(printed: none, clefSegments: nil), fx.expectedMusicXML)
        let first = MusicXMLWriter.printedRecords(result, detectRepeats: true, keepRepeat: { $0.pass1.lowerBound == 5 })
        XCTAssertEqual(first.repeats.repeats.map(\.section.pass1), [5...8])
    }

    /// A repeat whose passes would print with different pinned clefs is not folded.
    func testPinnedClefsThatDifferBetweenPassesKeepTheRepeatWrittenOut() {
        let section = ScoreRepeats.Section(pass1: 5...8, pass2: 9...12, volta1: nil, volta2: nil,
                                           pitchOnsetF1: 1, pitchF1: 1, rhF1: 1, lhF1: 1, minBarF1: 1)
        let same: [Int: [MusicXMLWriter.ClefSegment]] = [2: [.init(startBar: 0, endBar: 20, clef: .bass)]]
        XCTAssertTrue(ScoredSheet.samePinnedClefs(same, section))
        // Bars 9-12 are 0-based bars 8-11: a treble pin there differs from bass in bars 4-7.
        let second: [Int: [MusicXMLWriter.ClefSegment]] = [2: [.init(startBar: 0, endBar: 10, clef: .bass),
                                                              .init(startBar: 10, endBar: 20, clef: .treble)]]
        XCTAssertFalse(ScoredSheet.samePinnedClefs(second, section))
        // A change after both passes does not matter.
        let after: [Int: [MusicXMLWriter.ClefSegment]] = [1: [.init(startBar: 0, endBar: 12, clef: .treble),
                                                             .init(startBar: 12, endBar: 20, clef: .bass)]]
        XCTAssertTrue(ScoredSheet.samePinnedClefs(after, section))
    }

    /// Folded, the reading score is upstream's folded document; its bars stay in recording order
    /// (one per measure played, so tap, seek and follow keep their times) with the number printed
    /// and the pass; adjusting shows the score as played.
    func testFoldedRenditionAndItsBars() async throws {
        let sheet = try scoredFixture("etude_4_4")
        let expected = try String(contentsOf: SheetMusicFixture.url("repeat_cases/etude_4_4.rep.musicxml"), encoding: .utf8)
        let key = SheetRendition.Key(notes: .all, foldRepeats: true, title: "etude_4_4", composer: "")
        let rendition = try sheet.rendition(key)
        XCTAssertTrue(rendition.document == expected, "byte-identical to upstream's folded document")
        XCTAssertTrue(rendition.repeats.isFolded)
        let bars = ScoreBars(rendition: rendition)
        let plain = ScoreBars(sheet: sheet)
        XCTAssertTrue(bars.isWellFormed)
        XCTAssertEqual(bars.bars.map(\.number), plain.bars.map(\.number), "every measure played, in order")
        XCTAssertEqual(bars.bars.map(\.start), plain.bars.map(\.start), "at the times played")
        XCTAssertNotEqual(bars.digest, plain.digest)
        // Bars 5-8 and 9-12 print as 5-8, first and second time; bar 13 is printed 9.
        for m in 5...8 {
            XCTAssertEqual(bars.bar(numbered: m)?.printedNumber, m)
            XCTAssertEqual(bars.bar(numbered: m)?.pass, 1)
            XCTAssertEqual(bars.bar(numbered: m + 4)?.printedNumber, m)
            XCTAssertEqual(bars.bar(numbered: m + 4)?.pass, 2)
        }
        XCTAssertEqual(bars.bar(numbered: 13)?.printedNumber, 9)
        XCTAssertEqual(bars.bar(numbered: 4)?.pass, nil)
        XCTAssertEqual(Set(bars.bars.map(\.printedNumber)).count, measureNumbers(rendition.document).count)
        // Numbers a fold can't give are not well formed.
        var odd = bars
        odd.bars[5].printed = 0
        XCTAssertFalse(odd.isWellFormed)
        odd = bars
        odd.bars[5].printed = odd.bars[5].number + 1
        XCTAssertFalse(odd.isWellFormed)
        odd = bars
        odd.bars[5].pass = 3
        XCTAssertFalse(odd.isWellFormed)
        // Stored and read back with its numbers.
        let stored = try StoredScoreBars(key: Data(repeating: 1, count: 32), bars: bars).encoded()
        XCTAssertEqual(StoredScoreBars.bars(from: stored, key: Data(repeating: 1, count: 32)), bars)
        // The roll numbers bars by the number printed.
        XCTAssertTrue(RollBarLines.isNumbered(try XCTUnwrap(bars.bar(numbered: 12)), stride: 4))
        XCTAssertFalse(RollBarLines.isNumbered(try XCTUnwrap(bars.bar(numbered: 16)), stride: 8))

        // Simplified and folded: upstream's easy folded document.
        let easy = try sheet.rendition(.init(notes: .easy, foldRepeats: true, title: "etude_4_4", composer: ""))
        XCTAssertTrue(easy.document == (try String(contentsOf: SheetMusicFixture.url("repeat_cases/etude_4_4.rep.easy.musicxml"), encoding: .utf8)))
    }

    func testFoldingIsAnOptionOffByDefault() async throws {
        XCTAssertFalse(ScoreOptions().foldRepeats)
        XCTAssertEqual(String(decoding: try ScoreOptions(notes: .all, foldRepeats: true).encoded(), as: UTF8.self),
                       #"{"foldRepeats":true,"formatVersion":1,"notes":"all"}"#)
        XCTAssertEqual(ScoreOptions.decode(Data(#"{"formatVersion":1,"notes":"clean","foldRepeats":true}"#.utf8)),
                       ScoreOptions(notes: .clean, foldRepeats: true))
        XCTAssertEqual(ScoreOptions.decode(Data(#"{"formatVersion":1,"notes":"clean","foldRepeats":"yes"}"#.utf8)),
                       ScoreOptions(notes: .clean))
        let events = Data("events".utf8)
        XCTAssertNotEqual(ScoreStoreKey.bars(eventsData: events, corrections: ScoreCorrections(), options: ScoreOptions(foldRepeats: true)),
                          ScoreStoreKey.bars(eventsData: events, corrections: ScoreCorrections()))

        let sheet = try scoredFixture("etude_4_4")
        let folded = try String(contentsOf: SheetMusicFixture.url("repeat_cases/etude_4_4.rep.musicxml"), encoding: .utf8)
        let model = SheetMusicModel(stored: nil, title: "etude_4_4", score: { _, _ in sheet }, save: { _ in })
        await model.load()
        XCTAssertEqual(model.document, sheet.document)
        model.setOptions(ScoreOptions(foldRepeats: true))
        await model.waitForRendition()
        XCTAssertEqual(model.document, folded)
        XCTAssertEqual(model.readingDocument, folded)
        model.isAdjusting = true
        XCTAssertEqual(model.document, sheet.document, "adjusting shows the score as played")
        XCTAssertEqual(model.readingDocument, folded)
    }
}
