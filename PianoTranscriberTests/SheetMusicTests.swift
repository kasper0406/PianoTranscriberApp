//
//  SheetMusicTests.swift
//  PianoTranscriberTests
//
//  Parity of the Swift port of the midi-to-score scorer against reference outputs produced by
//  the Python pipeline (`tools/sheet-music/make_reference.py`, midi-to-score v0.0.1,
//  `score_piece_m2(offset_semantics=1.0)`). Fixtures live in `Fixtures/SheetMusic/<name>/`:
//  `input.json` (notes and pedals), `expected.json` (beat grid, key, quantised notes),
//  `expected.musicxml` and `recordings.{json,f32z}` (every model window's inputs and JAX outputs).
//

import XCTest
import CoreML
import WebKit
@testable import PianoTranscriber

/// One reference piece.
private struct SheetMusicFixture {
    struct Input: Decodable {
        struct Note: Decodable { var id: String; var onset: Double; var offset: Double; var pitch: Int; var velocity: Int }
        struct Pedal: Decodable { var onset: Double; var offset: Double; var value: Double }
        var title: String
        var notes: [Note]
        var pedals: [Pedal]
    }

    struct Expected: Decodable {
        struct Segment: Decodable {
            var start_bar: Int
            var end_bar: Int
            var pulse_grouping_id: Int
            var written_ts_id: Int
            var quarters_per_beat: Double
            var runner_up_ts_id: Int?
            var ts_margin: Double
            var time_signature: String
        }
        struct Note: Decodable {
            var id: String
            var pitch: Int
            var onset_beat: Double
            var duration_beat: Double
            var onset_quarter: Double
            var duration_quarter: Double
            var measure: Int
            var beat_in_measure: Double
            var staff: Int
            var voice: Int
            var step: String
            var alter: Int
            var octave: Int
            var under_pedal: Bool
            var is_grace: Bool
            var grid_beat_pos: Double
            var grid_beat_in_bar: Double
            var grid_ibi: Double
            var grid_grouping: Int
            var grid_qpb: Double
            var grid_conf: Double
        }
        struct PedalLineJSON: Decodable {
            var onset_beat: Double
            var offset_beat: Double
            var onset_quarter: Double
            var offset_quarter: Double
        }
        var beats_sec: [Double]
        var beat_confidences: [Double]
        var downbeat_indices: [Int]
        var pickup_beats: Int
        var tempo_bpm_median: Double
        var num_candidates: Int
        var metre_segments: [Segment]
        var key_fifths: Int
        var key_mode: String
        var pickup_quarters: Double
        var notes: [Note]
        var pedal_lines: [PedalLineJSON]
    }

    struct Recordings: Decodable {
        struct ArrayRef: Decodable { var offset: Int; var shape: [Int] }
        struct M1Window: Decodable {
            var start_frame: Int
            var x: String
            var valid_mask: String
            var x_global: String
            var global_mask: String
            var outputs: [String: String]
        }
        struct M2Window: Decodable {
            var num_notes: Int
            var x: String
            var valid_mask: String
            var outputs: [String: String]
        }
        var arrays: [String: ArrayRef]
        var m1_windows: [M1Window]
        var m2_windows: [M2Window]
    }

    let name: String
    let input: Input
    let expected: Expected
    let expectedMusicXML: String
    let recordings: Recordings
    let blob: [Float]

    static let names = ["fixture", "waltz_3_4", "jig_6_8", "etude_4_4"]

    static func load(_ name: String) throws -> SheetMusicFixture {
        let bundle = Bundle(for: SheetMusicTests.self)
        let dir = "Fixtures/SheetMusic/\(name)"
        func url(_ file: String, _ ext: String) throws -> URL {
            guard let u = bundle.url(forResource: file, withExtension: ext, subdirectory: dir) else {
                throw XCTSkip("\(dir)/\(file).\(ext) is not in the test bundle")
            }
            return u
        }
        let decoder = JSONDecoder()
        let input = try decoder.decode(Input.self, from: Data(contentsOf: url("input", "json")))
        let expected = try decoder.decode(Expected.self, from: Data(contentsOf: url("expected", "json")))
        let xml = try String(contentsOf: url("expected", "musicxml"), encoding: .utf8)
        let recordings = try decoder.decode(Recordings.self, from: Data(contentsOf: url("recordings", "json")))
        let compressed = try Data(contentsOf: url("recordings", "f32z"))
        let raw = try (compressed as NSData).decompressed(using: .zlib) as Data
        let blob = raw.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        return SheetMusicFixture(name: name, input: input, expected: expected, expectedMusicXML: xml,
                                 recordings: recordings, blob: blob)
    }

    func array(_ name: String) -> [Float] {
        let ref = recordings.arrays[name]!
        let count = ref.shape.reduce(1, *)
        return Array(blob[ref.offset..<(ref.offset + count)])
    }

    var notes: [ScorerNote] {
        input.notes.map { ScorerNote(id: $0.id, onset: $0.onset, offset: $0.offset, pitch: $0.pitch, velocity: $0.velocity) }
    }

    var pedals: [ScorerPedal] {
        input.pedals.map { ScorerPedal(onset: $0.onset, offset: $0.offset, value: $0.value) }
    }

    func m1Outputs(_ w: Recordings.M1Window) -> BeatTrackerWindowOutputs {
        BeatTrackerWindowOutputs(
            eventLogits: array(w.outputs["event_logits"]!), groupingLogits: array(w.outputs["grouping_logits"]!),
            ibiLogits: array(w.outputs["ibi_logits"]!), phaseSC: array(w.outputs["phase_sc"]!),
            subframe: array(w.outputs["subframe"]!), tsChangeLogits: array(w.outputs["ts_change_logits"]!),
            writtenTSLogits: array(w.outputs["written_ts_logits"]!))
    }

    func m2Outputs(_ w: Recordings.M2Window) -> NoteRefinerWindowOutputs {
        NoteRefinerWindowOutputs(
            onsetLogits: array(w.outputs["onset_logits"]!), durationLogits: array(w.outputs["duration_logits"]!),
            staffLogits: array(w.outputs["staff_logits"]!), voiceLogits: array(w.outputs["voice_logits"]!))
    }
}

/// Element-wise comparison summary of two float arrays.
private struct Diff: CustomStringConvertible {
    var count = 0
    var mismatches = 0
    var maxAbs: Float = 0

    init(_ a: [Float], _ b: [Float]) {
        count = min(a.count, b.count)
        for i in 0..<count where a[i] != b[i] {
            mismatches += 1
            maxAbs = max(maxAbs, abs(a[i] - b[i]))
        }
    }

    var description: String { "\(mismatches)/\(count) differ, max |Δ| \(maxAbs)" }
}

/// Replays the recorded JAX outputs window by window and records how the Swift-built inputs
/// compare with the inputs the Python pipeline fed the models.
private final class ReplayRunner: ScoreModelRunner, @unchecked Sendable {
    let fixture: SheetMusicFixture
    var m1Index = 0
    var m2Index = 0
    var m1InputDiffs: [Diff] = []
    var m1GlobalDiffs: [Diff] = []
    var m1MaskDiffs: [Diff] = []
    var m2InputDiffs: [Diff] = []
    var m2MaskDiffs: [Diff] = []
    var m2FeatureMismatchColumns: [Int: Int] = [:]

    init(_ fixture: SheetMusicFixture) { self.fixture = fixture }

    func beatTracker(x: [Float], mask: [Float], globalX: [Float], globalMask: [Float]) throws -> BeatTrackerWindowOutputs {
        let w = fixture.recordings.m1_windows[m1Index]
        m1Index += 1
        m1InputDiffs.append(Diff(x, fixture.array(w.x)))
        m1MaskDiffs.append(Diff(mask, fixture.array(w.valid_mask)))
        m1GlobalDiffs.append(Diff(globalX, fixture.array(w.x_global)))
        m1MaskDiffs.append(Diff(globalMask, fixture.array(w.global_mask)))
        return fixture.m1Outputs(w)
    }

    func noteRefiner(x: [Float], mask: [Float]) throws -> NoteRefinerWindowOutputs {
        let w = fixture.recordings.m2_windows[m2Index]
        m2Index += 1
        let ref = fixture.array(w.x)
        m2InputDiffs.append(Diff(x, ref))
        m2MaskDiffs.append(Diff(mask, fixture.array(w.valid_mask)))
        let d = ScorerVocab.m2FeatureDim
        for i in 0..<min(x.count, ref.count) where x[i] != ref[i] { m2FeatureMismatchColumns[i % d, default: 0] += 1 }
        return fixture.m2Outputs(w)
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

    private func checkReplayParity(_ name: String) throws {
        let fx = try SheetMusicFixture.load(name)
        let runner = ReplayRunner(fx)
        let trace = SheetMusicTrace()
        let result = try SheetMusicPipeline.score(notes: fx.notes, pedals: fx.pedals, title: fx.input.title,
                                                  calibration: calibration(), runner: runner, trace: trace)
        let e = fx.expected

        // Model inputs: window counts and feature parity.
        XCTAssertEqual(runner.m1Index, fx.recordings.m1_windows.count, "\(name): Model 1 windows")
        XCTAssertEqual(runner.m2Index, fx.recordings.m2_windows.count, "\(name): Model 2 windows")
        for (i, w) in fx.recordings.m1_windows.enumerated() {
            XCTAssertEqual(BeatTrackerFeatures.windowStarts(totalFrames: trace.beatTrackerFeatures!.rows)[i], w.start_frame)
        }
        print("[SheetMusic] \(name) M1 x: \(runner.m1InputDiffs) global: \(runner.m1GlobalDiffs) masks: \(runner.m1MaskDiffs)")
        print("[SheetMusic] \(name) M2 x: \(runner.m2InputDiffs) masks: \(runner.m2MaskDiffs) columns: \(runner.m2FeatureMismatchColumns.sorted { $0.key < $1.key })")
        for d in runner.m1InputDiffs + runner.m1GlobalDiffs { XCTAssertLessThanOrEqual(d.maxAbs, 1e-5, "\(name): Model 1 input \(d)") }
        for d in runner.m1MaskDiffs + runner.m2MaskDiffs { XCTAssertEqual(d.mismatches, 0, "\(name): mask \(d)") }
        for d in runner.m2InputDiffs { XCTAssertLessThanOrEqual(d.maxAbs, 1e-5, "\(name): Model 2 input \(d)") }

        // Stitched emissions.
        let em = trace.emissions!
        let emDiffs = [
            ("event_probs", Diff(em.eventProbs, fx.array("emissions_event_probs"))),
            ("ibi_probs", Diff(em.ibiProbs, fx.array("emissions_ibi_probs"))),
            ("phase_sc", Diff(em.phaseSC, fx.array("emissions_phase_sc"))),
            ("subframe", Diff(em.subframe, fx.array("emissions_subframe"))),
            ("grouping_logits", Diff(em.groupingLogits, fx.array("emissions_grouping_logits"))),
            ("written_ts_logits", Diff(em.writtenTSLogits, fx.array("emissions_written_ts_logits"))),
            ("ts_change_probs", Diff(em.tsChangeProbs, fx.array("emissions_ts_change_probs"))),
        ]
        print("[SheetMusic] \(name) emissions: \(emDiffs.map { "\($0.0) \($0.1)" }.joined(separator: "; "))")
        for (head, d) in emDiffs { XCTAssertLessThanOrEqual(d.maxAbs, 1e-5, "\(name): emissions \(head) \(d)") }

        // Beat grid.
        let g = result.grid
        XCTAssertEqual(g.beatsSec.count, e.beats_sec.count, "\(name): beats")
        XCTAssertEqual(g.downbeatIndices, e.downbeat_indices, "\(name): downbeats")
        XCTAssertEqual(g.pickupBeats, e.pickup_beats, "\(name): pickup")
        XCTAssertEqual(g.numCandidates, e.num_candidates, "\(name): candidates")
        if g.beatsSec.count == e.beats_sec.count {
            let maxBeatErr = zip(g.beatsSec, e.beats_sec).map { abs($0 - $1) }.max() ?? 0
            let maxConfErr = zip(g.beatConfidences, e.beat_confidences).map { abs($0 - $1) }.max() ?? 0
            print("[SheetMusic] \(name) beats max |Δ| \(maxBeatErr) s, confidences max |Δ| \(maxConfErr)")
            XCTAssertLessThanOrEqual(maxBeatErr, 1e-6, "\(name): beat times")
            XCTAssertLessThanOrEqual(maxConfErr, 1e-5, "\(name): beat confidences")
        }
        XCTAssertEqual(g.tempoBPMMedian, e.tempo_bpm_median, accuracy: 1e-6, "\(name): tempo")
        XCTAssertEqual(g.metreSegments.count, e.metre_segments.count, "\(name): metre segments")
        for (s, es) in zip(g.metreSegments, e.metre_segments) {
            XCTAssertEqual(s.startBar, es.start_bar)
            XCTAssertEqual(s.endBar, es.end_bar)
            XCTAssertEqual(s.pulseGroupingID, es.pulse_grouping_id)
            XCTAssertEqual(s.writtenTSID, es.written_ts_id)
            XCTAssertEqual(s.quartersPerBeat, es.quarters_per_beat)
            XCTAssertEqual(s.runnerUpTSID, es.runner_up_ts_id)
            XCTAssertEqual(s.tsMargin, es.ts_margin, accuracy: 1e-6)
            XCTAssertEqual(s.timeSignature.description, es.time_signature, "\(name): time signature")
        }
        XCTAssertEqual(result.keyFifths, e.key_fifths, "\(name): key")
        XCTAssertEqual(result.keyMode, e.key_mode, "\(name): mode")
        XCTAssertEqual(result.pickupQuarters, e.pickup_quarters, accuracy: 1e-9, "\(name): pickup quarters")

        // Per-note grid conditioning, quantisation, staff, voice and spelling.
        let gi = trace.noteGridInputs!
        XCTAssertEqual(result.notes.count, e.notes.count, "\(name): notes")
        var mismatches: [String: Int] = [:]
        func check(_ field: String, _ ok: Bool) { if !ok { mismatches[field, default: 0] += 1 } }
        for (i, (n, en)) in zip(result.notes, e.notes).enumerated() {
            check("id", n.id == en.id)
            check("grid_beat_pos", abs(gi.beatPos[i] - en.grid_beat_pos) <= 1e-9)
            check("grid_beat_in_bar", abs(gi.beatInBar[i] - en.grid_beat_in_bar) <= 1e-9)
            check("grid_ibi", abs(gi.localIBI[i] - en.grid_ibi) <= 1e-9)
            check("grid_grouping", gi.groupingIDs[i] == en.grid_grouping)
            check("grid_qpb", gi.quartersPerBeat[i] == en.grid_qpb)
            check("grid_conf", abs(gi.confidence[i] - en.grid_conf) <= 1e-6)
            check("onset_beat", n.onsetBeat == en.onset_beat)
            check("duration_beat", n.durationBeat == en.duration_beat)
            check("onset_quarter", n.onsetQuarter == en.onset_quarter)
            check("duration_quarter", n.durationQuarter == en.duration_quarter)
            check("measure", n.measure == en.measure)
            check("beat_in_measure", abs(n.beatInMeasure - en.beat_in_measure) <= 1e-9)
            check("staff", n.staff == en.staff)
            check("voice", n.voice == en.voice)
            check("spelling", n.step == en.step && n.alter == en.alter && n.octave == en.octave)
            check("under_pedal", n.underPedal == en.under_pedal)
            check("is_grace", n.isGrace == en.is_grace)
        }
        print("[SheetMusic] \(name) notes=\(result.notes.count) beats=\(g.beatsSec.count) bars=\(g.downbeatIndices.count) ts=\(g.timeSignature) key=\(result.keyFifths) \(result.keyMode) note mismatches: \(mismatches.sorted { $0.key < $1.key })")
        XCTAssertTrue(mismatches.isEmpty, "\(name): note field mismatches \(mismatches)")

        XCTAssertEqual(result.pedalLines.count, e.pedal_lines.count, "\(name): pedal lines")
        for (p, ep) in zip(result.pedalLines, e.pedal_lines) {
            XCTAssertEqual(p.onsetBeat, ep.onset_beat)
            XCTAssertEqual(p.offsetBeat, ep.offset_beat)
            XCTAssertEqual(p.onsetQuarter, ep.onset_quarter, accuracy: 1e-9)
            XCTAssertEqual(p.offsetQuarter, ep.offset_quarter, accuracy: 1e-9)
        }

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

    /// Writes test output next to the other test artefacts so it can be checked with the Python validator.
    private func writeArtifact(_ text: String, name: String) throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("SheetMusicTests", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let url = dir.appendingPathComponent(name)
        try text.write(to: url, atomically: true, encoding: .utf8)
        print("[SheetMusic] wrote \(url.path)")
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

    func testReconcilerABIVersion() throws {
        XCTAssertNoThrow(try Reconciler.checkABIVersion())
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
            for w in fx.recordings.m1_windows {
                let out = try models.beatTracker(x: fx.array(w.x), mask: fx.array(w.valid_mask),
                                                 globalX: fx.array(w.x_global), globalMask: fx.array(w.global_mask))
                let ref = fx.m1Outputs(w)
                let frameValid = fx.array(w.valid_mask).map { $0 > 0.5 }
                let tokenValid = stride(from: 0, to: frameValid.count, by: ScorerVocab.m1Stride).map { frameValid[$0] }
                compare("event", out.eventLogits, ref.eventLogits, width: 3, validRows: frameValid)
                compare("ibi", out.ibiLogits, ref.ibiLogits, width: ScorerVocab.numIBIBins, validRows: frameValid)
                compare("phase", out.phaseSC, ref.phaseSC, width: 2, validRows: frameValid)
                compare("subframe", out.subframe, ref.subframe, width: 1, validRows: frameValid)
                compare("grouping", out.groupingLogits, ref.groupingLogits, width: 10, validRows: tokenValid)
                compare("written_ts", out.writtenTSLogits, ref.writtenTSLogits, width: 15, validRows: tokenValid)
                compare("ts_change", out.tsChangeLogits, ref.tsChangeLogits, width: 1, validRows: tokenValid)
            }
            for w in fx.recordings.m2_windows {
                let out = try models.noteRefiner(x: fx.array(w.x), mask: fx.array(w.valid_mask))
                let ref = fx.m2Outputs(w)
                let valid = fx.array(w.valid_mask).map { $0 > 0.5 }
                compare("onset", out.onsetLogits, ref.onsetLogits, width: ScorerVocab.numOnsetClasses, validRows: valid)
                compare("duration", out.durationLogits, ref.durationLogits, width: ScorerVocab.numDurationClasses, validRows: valid)
                compare("staff", out.staffLogits, ref.staffLogits, width: 2, validRows: valid)
                compare("voice", out.voiceLogits, ref.voiceLogits, width: ScorerVocab.m2VoiceLogits, validRows: valid)
            }
            let summary = worst.keys.sorted().map { k in
                let (a, t) = argmaxAgree[k]!
                return "\(k) max|Δ| \(String(format: "%.4f", worst[k]!)) argmax \(a)/\(t)"
            }
            print("[SheetMusic] Core ML \(label) \(name): \(summary.joined(separator: "; "))")
            // FP16 weights: logits stay within a few tenths of the FP32 reference; the decisive heads agree.
            for (head, err) in worst { XCTAssertLessThan(err, 0.5, "\(label) \(name) \(head)") }
            for head in ["event", "onset", "duration", "staff"] {
                let (a, t) = argmaxAgree[head]!
                XCTAssertGreaterThanOrEqual(Double(a), 0.99 * Double(t), "\(label) \(name) \(head) argmax agreement")
            }
        }
    }

    // MARK: - End to end with Core ML

    func testEndToEndCoreMLCPUMatchesReference() throws { try checkEndToEnd(.cpuOnly) }
    func testEndToEndCoreMLAllMatchesReference() throws { try checkEndToEnd(.all) }

    /// The FP16 models change a few logits; beats, bars, metre and key must still match the
    /// reference exactly. The voice decoder is a greedy left-to-right lane assignment, so one
    /// changed affinity can flip the lanes of the following notes in that staff: it gets a
    /// looser bound.
    private func checkEndToEnd(_ units: MLComputeUnits) throws {
        let models = try CoreMLScoreModels(computeUnits: units, bundle: Bundle(for: SheetMusicEngine.self))
        let label = TranscriptionEngine.describe(units)
        for name in SheetMusicFixture.names {
            let fx = try SheetMusicFixture.load(name)
            let started = ContinuousClock.now
            let result = try SheetMusicPipeline.score(notes: fx.notes, pedals: fx.pedals, title: fx.input.title,
                                                      calibration: calibration(), runner: models)
            let elapsed = ContinuousClock.now - started
            let e = fx.expected
            XCTAssertEqual(result.grid.beatsSec.count, e.beats_sec.count, "\(name): beats")
            XCTAssertEqual(result.grid.downbeatIndices.count, e.downbeat_indices.count, "\(name): bars")
            XCTAssertEqual(result.grid.timeSignature.description, e.metre_segments.first?.time_signature, "\(name): time signature")
            XCTAssertEqual(result.keyFifths, e.key_fifths, "\(name): key")
            XCTAssertEqual(result.keyMode, e.key_mode, "\(name): mode")
            XCTAssertEqual(result.notes.count, e.notes.count)
            var same: [String: Int] = [:]
            for (n, en) in zip(result.notes, e.notes) {
                if n.onsetQuarter == en.onset_quarter { same["onset", default: 0] += 1 }
                if n.durationQuarter == en.duration_quarter { same["duration", default: 0] += 1 }
                if n.staff == en.staff { same["staff", default: 0] += 1 }
                if n.voice == en.voice { same["voice", default: 0] += 1 }
            }
            let total = Double(max(1, e.notes.count))
            print("[SheetMusic] Core ML end-to-end \(label) \(name): \(elapsed) beats \(result.grid.beatsSec.count)/\(e.beats_sec.count) bars \(result.grid.downbeatIndices.count)/\(e.downbeat_indices.count) agreement \(same.sorted { $0.key < $1.key }.map { "\($0.key) \(String(format: "%.3f", Double($0.value) / total))" })")
            for field in ["onset", "duration", "staff"] {
                XCTAssertGreaterThanOrEqual(Double(same[field] ?? 0) / total, 0.97, "\(name): \(field) agreement")
            }
            XCTAssertGreaterThanOrEqual(Double(same["voice"] ?? 0) / total, 0.8, "\(label) \(name): voice agreement")
            let xml = MusicXMLWriter.document(for: result)
            try writeArtifact(xml, name: "\(name)-coreml-\(label).musicxml")
            try assertValidMusicXML(xml, name: name)
        }
    }

    // MARK: - Renderer

    /// The bundled renderer draws a score from a MusicXML string with the network blocked, and
    /// the page cannot reach the network.
    @MainActor
    func testScorePageRendersOfflineAndCannotReachNetwork() async throws {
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

    func wait() async throws {
        if let result { return try result.get() }
        try await withCheckedThrowingContinuation { continuation = $0 }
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
