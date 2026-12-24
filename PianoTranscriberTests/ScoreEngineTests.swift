//
//  ScoreEngineTests.swift
//  PianoTranscriberTests
//
//  The app's scoring is midi-to-score's own: each case in `Fixtures/ScoreEngine/<case>/` was scored
//  by upstream's Python pipeline (`tools/sheet-music/make_engine_reference.py`: `score_piece_m2`
//  driving the v2.0.0 Rust engine, the networks in JAX on the CPU), which recorded every network
//  call (a digest of each input, and the outputs). Here the app scores the same notes through its
//  own path (`SheetMusicEngine`: transcription → engine input → C ABI → renditions) with the
//  recorded outputs replayed in place of Core ML: every network input must hash to a recorded one
//  (so the app's notes, offsets, options and corrections reach the engine exactly as upstream's
//  did) and every document must equal upstream's byte for byte.
//
//  `input.json`: title, composer, input mode, notes, pedals and the locks the app sends for the
//  corrections in `corrections(for:)`. `expected*.musicxml`: upstream's `export_musicxml` with the
//  default repeats, without repeats (`RepeatConfig(min_bars=1_000_000)`), and simplified.
//  `expected_score.json`: measure map, repeat map, key segments and beats. `PROVENANCE.json`: the
//  upstream commit and checkpoints.
//

import XCTest
import CoreML
import CryptoKit
@testable import PianoTranscriber

extension XCTestCase {
    /// The engine with the bundled networks, on the compute units the app uses on a device.
    /// Skipped in the simulator, where nothing computes the fp16 networks correctly (as with the
    /// transcription model, see `modelEngine()`).
    nonisolated func networkEngine() throws -> SheetMusicEngine {
        #if targetEnvironment(simulator)
        throw XCTSkip("Needs the networks' real output: run on a device (the simulator cannot compute the fp16 models)")
        #else
        return SheetMusicEngine(computeUnits: .cpuAndGPU)
        #endif
    }
}

/// A reference case.
struct EngineReference {
    struct Input: Decodable {
        struct Note: Decodable { var id: String; var onset: Double; var offset: Double; var pitch: Int; var velocity: Int }
        struct Pedal: Decodable { var onset: Double; var offset: Double; var value: Double }
        struct Lock: Decodable { var kind: String; var time_sec: Double; var end_time_sec: Double?; var value: Double? }
        var title: String
        var composer: String
        var input_mode: String
        var notes: [Note]
        var pedals: [Pedal]
        var locks: [Lock]?
    }

    struct Models: Decodable {
        struct Output: Decodable { var shape: [Int]; var offset: Int; var count: Int }
        struct Row: Decodable { var model: String; var contract_key: String; var inputs: [String: String]; var outputs: [String: Output] }
        var rows: [Row]
    }

    struct ExpectedScore: Decodable {
        var measure_map: [EngineScore.Measure]
        var repeat_map: EngineScore.RepeatMap?
        var key_segments: [EngineScore.KeySegment]?
        var key_fifths: Int
        var key_mode: String
        var beats_sec: [Double]
    }

    static let names = ["fixture", "fixture_kr", "fixture_locks", "fixture_twice", "half_notes", "modulation_kr", "opening_locks", "pickup", "tempo_repair", "volta"]

    let name: String
    let input: Input
    let models: Models
    let blob: [Float]

    static func url(_ path: String) throws -> URL {
        let file = path as NSString
        return try XCTUnwrap(Bundle(for: ScoreEngineTests.self).url(
            forResource: (file.lastPathComponent as NSString).deletingPathExtension, withExtension: file.pathExtension,
            subdirectory: "Fixtures/ScoreEngine/" + file.deletingLastPathComponent),
            "Fixtures/ScoreEngine/\(path) is not in the test bundle")
    }

    static func load(_ name: String) throws -> EngineReference {
        let input = try JSONDecoder().decode(Input.self, from: Data(contentsOf: url("\(name)/input.json")))
        let models = try JSONDecoder().decode(Models.self, from: Data(contentsOf: url("\(name)/models.json")))
        let raw = try (Data(contentsOf: url("\(name)/models.f32z")) as NSData).decompressed(using: .zlib) as Data
        let blob = raw.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        return EngineReference(name: name, input: input, models: models, blob: blob)
    }

    func document(_ file: String) throws -> String {
        try String(contentsOf: Self.url("\(name)/\(file)"), encoding: .utf8)
    }

    func expectedScore() throws -> ExpectedScore {
        try JSONDecoder().decode(ExpectedScore.self, from: Data(contentsOf: Self.url("\(name)/expected_score.json")))
    }

    var noteOffsets: NoteOffsets { input.input_mode == "key_release" ? .keyRelease : .sustainExtended }

    /// The case as a transcription (whose sort keeps the notes in the order, and so with the ids,
    /// of `input.json`).
    var transcription: Transcription {
        Transcription(audioFileUrl: URL(filePath: "/dev/null"),
                      notes: input.notes.map { TranscribedNote(onset: $0.onset, offset: $0.offset, key: $0.pitch, velocity: $0.velocity) },
                      pedals: input.pedals.map { SustainPedalEvent(onset: $0.onset, offset: $0.offset) },
                      noteEnd: noteOffsets == .keyRelease ? .keyRelease : .soundEnd)
    }

    /// The corrections whose locks `input.json` lists.
    var corrections: ScoreCorrections {
        var c = ScoreCorrections()
        switch name {
        case "fixture_locks":
            c.sections = [ScoreCorrections.Section(start: 0, pins: .init(timeSignature: "3/4")),
                          ScoreCorrections.Section(start: 10.0, pins: .init(beatScale: 0.5))]
            c.downbeats = [12.006406017377904]
        case "opening_locks":
            // `fixture` with a bar start on its second beat, split at the next bar line and the
            // second section pinned to 3/4 (`ScoreCorrectionsTests.testSplitAtAPrintedBarLineChangesThatMeasure`).
            c.sections = [ScoreCorrections.Section(start: 0),
                          ScoreCorrections.Section(start: 2.0039284068346026, pins: .init(timeSignature: "3/4"))]
            c.downbeats = [0.5000142067566048]
        default:
            break
        }
        return c
    }
}

/// Answers the engine's network requests with upstream's recorded outputs, by the digest of every
/// named input. A request nobody recorded fails the scoring (its inputs differ from upstream's).
final class ReplayScoreModels: ScoreModelRunner, @unchecked Sendable {
    private let references: [EngineReference]
    private let lock = NSLock()
    private(set) var calls = 0
    private(set) var callsByModel: [String: Int] = [:]
    private(set) var misses: [String] = []
    /// Called after each answered request, with the number of calls so far.
    var afterCall: @Sendable (Int) -> Void = { _ in }

    /// Answers with the rows of any of `references` (cases with the same notes share rows).
    init(_ references: EngineReference...) {
        self.references = references
    }

    init(_ references: [EngineReference]) {
        self.references = references
    }

    static func kindName(_ model: ScoreModelKind) -> String {
        switch model {
        case .beatTrackerLong: "model1_long"
        case .beatMetre: "beat_metre"
        case .noteRefinerPass1: "model2_pass1"
        case .noteRefinerPass2: "model2_pass2"
        }
    }

    static func digest(_ values: [Float]) -> String {
        values.withUnsafeBytes { SHA256.hash(data: $0) }.map { String(format: "%02x", $0) }.joined()
    }

    func run(_ request: ScoreModelRequest) throws -> [ScoreTensor] {
        let (outputs, count) = try lock.withLock { () throws -> ([ScoreTensor], Int) in
            calls += 1
            let kind = Self.kindName(request.model)
            callsByModel[kind, default: 0] += 1
            var digests: [String: String] = [:]
            for tensor in request.inputs {
                guard tensor.shape.first == 1 else { throw SheetMusicError.predictionFailed("batch \(tensor.shape)") }
                digests[tensor.name] = Self.digest(tensor.values)
            }
            for reference in references {
                guard let row = reference.models.rows.first(where: {
                    $0.model == kind && $0.inputs == digests && ScoreModelRequest.function(contractKey: $0.contract_key) == request.function
                }) else { continue }
                let outputs = row.outputs.sorted { $0.key < $1.key }.map { name, output in
                    ScoreTensor(name: name, shape: [1] + output.shape,
                                values: Array(reference.blob[output.offset..<(output.offset + output.count)]))
                }
                return (outputs, calls)
            }
            misses.append(kind)
            throw SheetMusicError.predictionFailed("no recorded \(kind) output for these inputs")
        }
        afterCall(count)
        return outputs
    }
}

final class ScoreEngineTests: XCTestCase {
    /// Scores a reference case through the app's engine with upstream's network outputs replayed.
    static func score(_ reference: EngineReference, corrections: ScoreCorrections? = nil,
                      title: String? = nil) async throws -> (ScoredSheet, ReplayScoreModels) {
        let replay = ReplayScoreModels(reference)
        let engine = SheetMusicEngine(computeUnits: .cpuOnly) { _ in replay }
        let sheet = try await engine.sheet(for: reference.transcription, noteOffsets: reference.noteOffsets,
                                           title: title ?? reference.input.title,
                                           corrections: corrections ?? reference.corrections)
        return (sheet, replay)
    }

    func testEngineABIIsTheHeaders() {
        XCTAssertEqual(ScoreEngineCore.abiVersion, MTS_ABI_VERSION)
        XCTAssertEqual(MTS_ABI_VERSION, 1)
    }

    func testBundledConfigurationIsUpstreamsV200Export() throws {
        let url = try XCTUnwrap(SheetMusicEngine.configURL())
        let config = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any]
        XCTAssertEqual(config?["schema_version"] as? Int, 2)
        XCTAssertEqual(config?["engine_abi"] as? Int, 1)
        XCTAssertEqual(config?["model_version"] as? String, "v2.0.0")
        let core = try ScoreEngineCore(configJSON: String(contentsOf: url, encoding: .utf8))
        XCTAssertEqual(core.schemaVersion, 2)
        // Upstream fills a missing field with its default (`{}` is its default configuration),
        // but refuses another schema or ABI, and anything that is not JSON.
        XCTAssertThrowsError(try ScoreEngineCore(configJSON: #"{"schema_version": 1}"#))
        XCTAssertThrowsError(try ScoreEngineCore(configJSON: #"{"engine_abi": 2}"#))
        XCTAssertThrowsError(try ScoreEngineCore(configJSON: "not json"))
    }

    // MARK: Upstream parity

    func testFixtureMatchesUpstream() async throws { try await checkUpstreamParity("fixture") }
    func testKeyReleaseMatchesUpstream() async throws { try await checkUpstreamParity("fixture_kr") }
    func testCorrectionsMatchUpstream() async throws { try await checkUpstreamParity("fixture_locks") }
    func testRepeatedPassageMatchesUpstream() async throws { try await checkUpstreamParity("fixture_twice") }
    func testMultiWindowModulationMatchesUpstream() async throws { try await checkUpstreamParity("modulation_kr") }
    /// Its beats are half notes: BeatMetre is asked more often, for other beat scales.
    func testHalfNoteBeatsMatchUpstream() async throws { try await checkUpstreamParity("half_notes") }
    /// `fixture` from the third beat of its first bar on.
    func testPickupMatchesUpstream() async throws { try await checkUpstreamParity("pickup") }
    func testOpeningBarStartAndPinMatchUpstream() async throws { try await checkUpstreamParity("opening_locks") }
    func testEndingsMatchUpstream() async throws { try await checkUpstreamParity("volta") }
    /// Two minutes of eighths at 120 bpm: the engine compares beat grids with several rows of the
    /// note refiner in one request, whatever batch size it was given.
    func testTempoRepairMatchesUpstream() async throws { try await checkUpstreamParity("tempo_repair") }

    /// A request of several rows is run a row at a time, without the copies that fill it up.
    func testABatchIsRunRowByRow() throws {
        final class Doubler: ScoreModelRunner, @unchecked Sendable {
            var inputs: [[ScoreTensor]] = []
            func run(_ request: ScoreModelRequest) throws -> [ScoreTensor] {
                inputs.append(request.inputs)
                let x = request.inputs[0]
                return [ScoreTensor(name: "y", shape: [1, 2], values: x.values.map { $0 * 2 }),
                        ScoreTensor(name: "z", shape: [1], values: [x.values[0]])]
            }
        }
        let runner = Doubler()
        let outputs = try runner.runRows(of: ScoreModelRequest(model: .noteRefinerPass1, inputs: [
            ScoreTensor(name: "x", shape: [4, 2], values: [1, 2, 3, 4, 5, 6, 5, 6]),
            ScoreTensor(name: "valid_mask", shape: [4, 1], values: [1, 0, 1, 1]),
        ]))
        XCTAssertEqual(outputs, [ScoreTensor(name: "y", shape: [4, 2], values: [2, 4, 6, 8, 10, 12, 10, 12]),
                                 ScoreTensor(name: "z", shape: [4], values: [1, 3, 5, 5])])
        XCTAssertEqual(runner.inputs.count, 3)
        XCTAssertEqual(runner.inputs[1], [ScoreTensor(name: "x", shape: [1, 2], values: [3, 4]),
                                          ScoreTensor(name: "valid_mask", shape: [1, 1], values: [0])])
    }

    private func checkUpstreamParity(_ name: String) async throws {
        let reference = try EngineReference.load(name)
        let (sheet, replay) = try await Self.score(reference)
        XCTAssertEqual(replay.misses, [], "\(name): network inputs upstream never saw")
        // The engine asks for a row it has already had (tempo repair) without the network running again.
        let distinct = Set(reference.models.rows.map { row in
            [row.model, row.contract_key] + row.inputs.sorted { $0.key < $1.key }.flatMap { [$0.key, $0.value] }
        })
        XCTAssertEqual(replay.calls, distinct.count, "\(name): network calls")
        let title = reference.input.title, composer = reference.input.composer
        let renditions: [(SheetRendition.Key, String)] = [
            (.init(notes: .all, foldRepeats: true, title: title, composer: composer), "expected.musicxml"),
            (.init(notes: .all, foldRepeats: false, title: title, composer: composer), "expected_unfolded.musicxml"),
            (.init(notes: .clean, foldRepeats: true, title: title, composer: composer), "expected_clean.musicxml"),
            (.init(notes: .clean, foldRepeats: false, title: title, composer: composer), "expected_clean_unfolded.musicxml"),
            (.init(notes: .easy, foldRepeats: true, title: title, composer: composer), "expected_easy.musicxml"),
            (.init(notes: .easy, foldRepeats: false, title: title, composer: composer), "expected_easy_unfolded.musicxml"),
        ]
        for (key, file) in renditions {
            let rendition = try sheet.rendition(key)
            let expected = try reference.document(file)
            XCTAssertEqual(rendition.document, expected, "\(name): \(file) differs from upstream")
            Self.assertValidMusicXML(rendition.document, name: "\(name): \(file)")
            XCTAssertTrue(rendition.bars.isWellFormed, "\(name): \(file) bars")
        }
        // The engine's own engraving (session defaults) is the folded document (the session is
        // given no composer: the composer's line is left out of both).
        let composerLine = "\n    <creator type=\"composer\">\(composer)</creator>"
        XCTAssertEqual(sheet.result.musicXML.replacingOccurrences(of: composerLine, with: ""),
                       try reference.document("expected.musicxml").replacingOccurrences(of: composerLine, with: ""))

        // What the app reads from the score JSON is what upstream's Python result says.
        let expected = try reference.expectedScore()
        let metadata = sheet.score.metadata
        XCTAssertEqual(metadata.measureMap.count, expected.measure_map.count, name)
        for (a, b) in zip(metadata.measureMap, expected.measure_map) {
            XCTAssertEqual(a.measure, b.measure)
            XCTAssertEqual(a.isPickup, b.isPickup)
            XCTAssertEqual(a.displayTimeSignature, b.displayTimeSignature)
            XCTAssertEqual(a.startQuarter, b.startQuarter, accuracy: 1e-9)
            XCTAssertEqual(a.startSec, b.startSec, accuracy: 1e-9)
            XCTAssertEqual(a.endSec, b.endSec, accuracy: 1e-9)
        }
        XCTAssertEqual(metadata.repeatMap?.folded ?? false, expected.repeat_map?.folded ?? false, name)
        XCTAssertEqual(metadata.repeatMap?.repeats, expected.repeat_map?.repeats, name)
        XCTAssertEqual(metadata.repeatMap?.unfoldedToVisual, expected.repeat_map?.unfoldedToVisual, name)
        XCTAssertEqual(metadata.keySegments, expected.key_segments ?? [], name)
        XCTAssertEqual(sheet.score.score?.keyFifths, expected.key_fifths)
        XCTAssertEqual(sheet.score.score?.keyMode, expected.key_mode)
        let beats = try XCTUnwrap(sheet.score.score?.beatGrid.beatsSec)
        XCTAssertEqual(beats.count, expected.beats_sec.count)
        for (a, b) in zip(beats, expected.beats_sec) { XCTAssertEqual(a, b, accuracy: 1e-9) }
        XCTAssertEqual(sheet.unappliedCorrections, 0, name)
    }

    // MARK: What reaches the engine

    func testCorrectionsBecomeTheLocksUpstreamWasGiven() throws {
        for name in ["fixture_locks", "opening_locks"] { try checkLocks(name) }
    }

    private func checkLocks(_ name: String) throws {
        let reference = try EngineReference.load(name)
        let sent = reference.corrections.engineLocks()
        let given = try XCTUnwrap(reference.input.locks)
        XCTAssertEqual(sent.count, given.count)
        let names: [EngineLock.Kind: String] = [.downbeat: "downbeat", .beat: "beat", .grouping: "grouping",
                                                .tempoScale: "tempo_scale", .writtenTS: "written_ts"]
        for (lock, expected) in zip(sent, given) {
            XCTAssertEqual(names[lock.kind], expected.kind)
            XCTAssertEqual(lock.time, expected.time_sec, accuracy: 1e-12)
            XCTAssertEqual(lock.end ?? -1, expected.end_time_sec ?? -1, accuracy: 1e-12)
            switch lock.value {
            case .none: XCTAssertNil(expected.value)
            case .int(let v): XCTAssertEqual(Double(v), expected.value)
            case .float(let v): XCTAssertEqual(v, expected.value)
            }
        }
    }

    func testEngineInputIsUpstreamsMIDIReading() throws {
        let transcription = Transcription(audioFileUrl: URL(filePath: "/dev/null"), notes: [
            TranscribedNote(onset: 1.0, offset: 1.0, key: 60, velocity: 0),
            TranscribedNote(onset: 2.0, offset: 1.5, key: 62, velocity: 130),
            TranscribedNote(onset: 3.0, offset: 3.5, key: 64, velocity: 64),
        ], pedals: [SustainPedalEvent(onset: 0.5, offset: 2.5)], noteEnd: .soundEnd)
        let input = try SheetMusicPipeline.input(from: transcription)
        XCTAssertEqual(input.notes.map(\.id), ["n0", "n1", "n2"])
        XCTAssertEqual(input.notes.map(\.offset), [1.02, 2.02, 3.5])
        XCTAssertEqual(input.notes.map(\.velocity), [1, 127, 64])
        XCTAssertEqual(input.pedals, [EnginePedal(onset: 0.5, offset: 2.5, value: 1)])
    }

    func testMalformedInputIsRejected() {
        func input(_ notes: [TranscribedNote]) throws {
            _ = try SheetMusicPipeline.input(from: Transcription(audioFileUrl: URL(filePath: "/dev/null"), notes: notes))
        }
        XCTAssertThrowsError(try input([])) { XCTAssertEqual($0 as? SheetMusicError, .noNotes) }
        XCTAssertThrowsError(try input([TranscribedNote(onset: 0, offset: 1, key: 10, velocity: 60)]))
        XCTAssertThrowsError(try input([TranscribedNote(onset: .nan, offset: 1, key: 60, velocity: 60)]))
        XCTAssertThrowsError(try input([TranscribedNote(onset: 0, offset: SheetMusicPipeline.maxSeconds + 1, key: 60, velocity: 60)]))
        XCTAssertNoThrow(try input([TranscribedNote(onset: 0, offset: SheetMusicPipeline.maxSeconds, key: 60, velocity: 60)]))
    }

    func testEngineFailuresAreReportedNotCrashed() async throws {
        // A runner that returns the wrong outputs: the engine refuses them with a status.
        final class Wrong: ScoreModelRunner, @unchecked Sendable {
            func run(_ request: ScoreModelRequest) throws -> [ScoreTensor] {
                [ScoreTensor(name: "nonsense", shape: [1, 2], values: [0, 0])]
            }
        }
        let reference = try EngineReference.load("fixture")
        let engine = SheetMusicEngine(computeUnits: .cpuOnly) { _ in Wrong() }
        do {
            _ = try await engine.sheet(for: reference.transcription, noteOffsets: reference.noteOffsets, title: "x")
            XCTFail("scored with wrong outputs")
        } catch let error as SheetMusicError {
            guard case .engine = error else { return XCTFail("\(error)") }
        }
    }

    func testCancellingStopsTheSession() async throws {
        let reference = try EngineReference.load("modulation_kr")
        let replay = ReplayScoreModels(reference)
        // Cancelled while the engine waits for the first network's outputs.
        replay.afterCall = { _ in withUnsafeCurrentTask { $0?.cancel() } }
        let engine = SheetMusicEngine(computeUnits: .cpuOnly) { _ in replay }
        let task = Task { try await engine.sheet(for: reference.transcription, noteOffsets: reference.noteOffsets, title: "x") }
        do {
            _ = try await task.value
            XCTFail("not cancelled")
        } catch is CancellationError {
        }
        XCTAssertEqual(replay.calls, 1, "no network runs after the cancellation")
        XCTAssertGreaterThan(reference.models.rows.count, 1)
    }

    /// A correction runs again only the networks whose inputs it changes: a time signature, beat
    /// scale and bar start leave the beat tracker's input as it was. The title changes none.
    func testReScoringRunsOnlyTheNetworksACorrectionChanges() async throws {
        let plain = try EngineReference.load("fixture")
        let corrected = try EngineReference.load("fixture_locks")
        let replay = ReplayScoreModels(plain, corrected)
        let engine = SheetMusicEngine(computeUnits: .cpuOnly) { _ in replay }
        _ = try await engine.sheet(for: plain.transcription, noteOffsets: plain.noteOffsets, title: "a")
        XCTAssertEqual(replay.callsByModel, ["model1_long": 1, "beat_metre": 2, "model2_pass1": 1, "model2_pass2": 1])
        let sheet = try await engine.sheet(for: corrected.transcription, noteOffsets: corrected.noteOffsets, title: "b",
                                           corrections: corrected.corrections)
        XCTAssertEqual(replay.callsByModel, ["model1_long": 1, "beat_metre": 4, "model2_pass1": 2, "model2_pass2": 2])
        XCTAssertEqual(try sheet.rendition(.init(notes: .all, foldRepeats: false, title: corrected.input.title, composer: "")).document,
                       try corrected.document("expected_unfolded.musicxml"))
        _ = try await engine.sheet(for: plain.transcription, noteOffsets: plain.noteOffsets, title: "c")
        XCTAssertEqual(replay.calls, 9, "both scorings remembered")
        XCTAssertEqual(replay.misses, [])
    }

    func testRenditionsOfOneResultCanBeWrittenConcurrently() async throws {
        let reference = try EngineReference.load("fixture_twice")
        let (sheet, _) = try await Self.score(reference)
        let keys = ScoreOptions.Notes.allCases.flatMap { notes in
            [true, false].map { SheetRendition.Key(notes: notes, foldRepeats: $0, title: "t", composer: "c") }
        }
        let documents = try await withThrowingTaskGroup(of: (SheetRendition.Key, String).self) { group in
            for key in keys + keys { group.addTask { (key, try sheet.rendition(key).document) } }
            var out: [SheetRendition.Key: Set<String>] = [:]
            for try await (key, doc) in group { out[key, default: []].insert(doc) }
            return out
        }
        for key in keys { XCTAssertEqual(documents[key]?.count, 1, "\(key) wrote different documents") }
    }

    // MARK: Bars

    func testFoldedBarsCarryPrintedNumbersAndPasses() async throws {
        let reference = try EngineReference.load("volta")
        let (sheet, _) = try await Self.score(reference)
        let unfolded = try sheet.rendition(.init(notes: .all, foldRepeats: false, title: "v", composer: ""))
        let folded = try sheet.rendition(.init(notes: .all, foldRepeats: true, title: "v", composer: ""))
        XCTAssertEqual(unfolded.bars.bars.count, folded.bars.bars.count, "one bar per measure played")
        XCTAssertTrue(unfolded.bars.bars.allSatisfy { $0.printed == nil && $0.pass == nil })
        let map = try XCTUnwrap(sheet.score.metadata.repeatMap)
        XCTAssertTrue(map.folded)
        for bar in folded.bars.bars where !bar.isPickup {
            XCTAssertEqual(bar.printedNumber, map.unfoldedToVisual[String(bar.number)], "bar \(bar.number)")
        }
        let repeat0 = try XCTUnwrap(map.repeats.first)
        XCTAssertEqual(folded.bars.bar(numbered: repeat0.unfoldedPass1[0])?.pass, 1)
        XCTAssertEqual(folded.bars.bar(numbered: repeat0.unfoldedPass2[0])?.pass, 2)
        XCTAssertEqual(folded.bars.bar(numbered: try XCTUnwrap(repeat0.volta2Unfolded)[0])?.pass, 2)
        XCTAssertTrue(folded.document.contains("<ending "))
        // A simplified sheet folds its own way: its bars are every bar played, numbered as that
        // sheet prints them.
        for notes in [ScoreOptions.Notes.clean, .easy] {
            let simplified = try sheet.rendition(.init(notes: notes, foldRepeats: true, title: "v", composer: ""))
            let written = try sheet.rendition(.init(notes: notes, foldRepeats: false, title: "v", composer: ""))
            XCTAssertTrue(simplified.document.contains("<repeat "), "\(notes): the reference folds")
            XCTAssertTrue(simplified.bars.isWellFormed)
            XCTAssertEqual(simplified.bars.bars.map(\.start), written.bars.bars.map(\.start), "\(notes)")
            XCTAssertEqual(simplified.bars.bars.count, MusicXMLMeasures.numbers(in: written.document).count, "\(notes)")
            let printed = MusicXMLMeasures.numbers(in: simplified.document)
            XCTAssertGreaterThan(simplified.bars.bars.count, printed.count, "\(notes)")
            XCTAssertEqual(Set(simplified.bars.bars.map(\.printedNumber)), Set(printed), "\(notes): the numbers the sheet prints")
            XCTAssertEqual(Set(simplified.bars.bars.compactMap(\.pass)), [1, 2], "\(notes)")
        }
    }

    // MARK: Keys and clefs, and what the networks make of the metre

    /// A pinned key and clefs are written over exactly their section, in every rendition, without
    /// running a network again; the rest of the score stays as it was.
    func testPinnedKeyAndClefsAreWrittenInTheirSection() async throws {
        let reference = try EngineReference.load("modulation_kr")
        let replay = ReplayScoreModels(reference)
        let engine = SheetMusicEngine(computeUnits: .cpuOnly) { _ in replay }
        func score(_ c: ScoreCorrections) async throws -> ScoredSheet {
            try await engine.sheet(for: reference.transcription, noteOffsets: reference.noteOffsets, title: "m", corrections: c)
        }
        let plain = try await score(ScoreCorrections())
        let calls = replay.calls
        XCTAssertEqual(plain.sections.map(\.key), [ScoreKey(fifths: 0, mode: "major"), ScoreKey(fifths: -3, mode: "major")])
        XCTAssertEqual(plain.sections[0].clef(staff: 1), .treble)

        var c = ScoreCorrections()
        c.sections = [.init(start: 0), .init(start: plain.barLines[4], pins: .init(key: ScoreKey(fifths: 2, mode: "major"), rightHandClef: .bass, leftHandClef: .treble)),
                      .init(start: plain.barLines[8])]
        let pinned = try await score(c)
        XCTAssertEqual(replay.calls, calls, "no network runs for a key or a clef")
        XCTAssertEqual(pinned.unappliedCorrections, 0)
        XCTAssertEqual(pinned.score.metadata.notationLocks?.map(\.kind), ["key_major", "clef_bass", "clef_treble"])
        XCTAssertEqual(pinned.barLines, plain.barLines, "the bars stay")
        XCTAssertEqual(pinned.sections.map(\.startBar), [0, 4, 8])
        XCTAssertEqual(pinned.sections.map(\.key.fifths), [0, 2, 0])
        XCTAssertEqual(pinned.sections.map { $0.clef(staff: 1) }, [plain.sections[0].clef(staff: 1), .bass, pinned.sections[2].clef(staff: 1)])
        XCTAssertEqual(pinned.sections[1].clef(staff: 2), .treble)

        func measures(_ document: String) -> [String] { document.components(separatedBy: "<measure ").dropFirst().map { String($0) } }
        let before = measures(plain.document), after = measures(pinned.document)
        XCTAssertEqual(before.count, after.count)
        XCTAssertEqual(Array(before[0..<4]), Array(after[0..<4]), "the bars before are untouched")
        XCTAssertTrue(after[4].contains("<fifths>2</fifths>"))
        XCTAssertTrue(after[8].contains("<fifths>0</fifths>"), "back to the automatic key")
        for notes in ScoreOptions.Notes.allCases {
            let rendition = try pinned.rendition(.init(notes: notes, foldRepeats: true, title: "m", composer: ""))
            XCTAssertTrue(rendition.document.contains("<fifths>2</fifths>"), "\(notes)")
            Self.assertValidMusicXML(rendition.document, name: "\(notes)")
        }
        let again = try await score(ScoreCorrections())
        XCTAssertEqual(again.document, plain.document)

        // A key pinned from after the last bar has nothing to apply to, and that is said.
        var beyond = ScoreCorrections()
        beyond.sections = [.init(start: 0), .init(start: 500, pins: .init(key: ScoreKey(fifths: 2, mode: "major")))]
        let beyondEnd = try await score(beyond)
        XCTAssertEqual(beyondEnd.score.metadata.notationLocks?.map(\.noBars), [true])
        XCTAssertEqual(beyondEnd.unappliedCorrections, 1)
        XCTAssertEqual(beyondEnd.document, plain.document)
    }

    /// Every section has the networks' probabilities of the time signatures offered; pinning
    /// or an automatic time signature that is likely shows no doubt.
    @MainActor
    func testSectionsCarryTheMetreEvidence() async throws {
        for name in EngineReference.names {
            let (sheet, _) = try await Self.score(EngineReference.load(name))
            for section in sheet.sections {
                let p = section.timeSignatureProbabilities
                XCTAssertEqual(Set(p.keys), Set(MetreChoice.labels), name)
                XCTAssertEqual(p.values.reduce(0, +), 1, accuracy: 1e-6, name)
            }
            print("[SheetMusic] metre evidence \(name): " + sheet.sections.map { "\($0.timeSignature) \(String(format: "%.2f", $0.timeSignatureProbabilities[$0.timeSignature] ?? -1))" }.joined(separator: ", "))
        }
    }

    // MARK: Long pieces

    /// The longest piece the app scores (an hour, many windows of the long beat tracker) is
    /// scored to its end.
    func testHourLongPieceIsScored() async throws {
        let engine = try networkEngine()
        let seconds = SheetMusicPipeline.maxSeconds
        let transcription = generatedPiece(beats: Int(seconds * 2) - 10)
        let start = Date()
        let sheet = try await engine.sheet(for: transcription, noteOffsets: .keyRelease, title: "Long")
        print("[SheetMusic] 1 h, \(transcription.notes.count) notes: \(Date().timeIntervalSince(start)) s")
        XCTAssertGreaterThan(try XCTUnwrap(sheet.bars.bars.last).end, seconds - 10)
        XCTAssertEqual(sheet.score.score?.notes.count, transcription.notes.count)
    }

    /// A longer piece is refused before any network runs, and the message names the limit.
    func testPieceOverTheLimitIsRefused() async throws {
        let engine = SheetMusicEngine(computeUnits: .cpuAndGPU)
        let transcription = generatedPiece(beats: Int(SheetMusicPipeline.maxSeconds * 2) + 10)
        do {
            _ = try await engine.sheet(for: transcription, noteOffsets: .keyRelease, title: "Too long")
            XCTFail("a piece over the limit was scored")
        } catch {
            XCTAssertEqual(error as? SheetMusicError, .invalidInput("it is longer than an hour"))
        }
    }

    // MARK: Networks that fail

    /// Fails its first `failures` calls, then answers as `base` does.
    private final class Flaky: ScoreModelRunner, @unchecked Sendable {
        let base: ReplayScoreModels
        private let lock = NSLock()
        private var failures: Int
        init(_ base: ReplayScoreModels, failures: Int) { self.base = base; self.failures = failures }
        func run(_ request: ScoreModelRequest) throws -> [ScoreTensor] {
            let fails = lock.withLock { failures -= 1; return failures >= 0 }
            if fails { throw SheetMusicError.predictionFailed("no GPU") }
            return try base.run(request)
        }
    }

    /// iOS refuses the GPU to an app in the background: scoring goes on once the app is back, as
    /// often as that happens. A failure in the foreground is tried once more, then reported.
    func testFailedNetworksRunAgainInTheForeground() async throws {
        let reference = try EngineReference.load("fixture")
        final class Waits: @unchecked Sendable { var count = 0 }
        func score(failures: Int, backgrounded: Bool) async throws -> (ScoredSheet, Int) {
            let waits = Waits()
            let runner = Flaky(ReplayScoreModels(reference), failures: failures)
            let engine = SheetMusicEngine(computeUnits: .cpuOnly, makeRunner: { _ in runner }) {
                waits.count += 1
                return backgrounded
            }
            let sheet = try await engine.sheet(for: reference.transcription, noteOffsets: reference.noteOffsets, title: reference.input.title)
            return (sheet, waits.count)
        }
        let (resumed, waits) = try await score(failures: 3, backgrounded: true)
        XCTAssertEqual(waits, 3)
        XCTAssertEqual(resumed.document, try reference.document("expected_unfolded.musicxml").replacingOccurrences(
            of: "\n    <creator type=\"composer\">\(reference.input.composer)</creator>", with: ""))
        _ = try await score(failures: 1, backgrounded: false)
        do {
            _ = try await score(failures: 2, backgrounded: false)
            XCTFail("scored although the networks kept failing")
        } catch let error as SheetMusicError {
            XCTAssertEqual(error, .predictionFailed("no GPU"))
        }
    }

    func testBarsAreTheDocumentsMeasuresOnTheRecording() async throws {
        let reference = try EngineReference.load("pickup")
        let (sheet, _) = try await Self.score(reference)
        let numbers = MusicXMLMeasures.numbers(in: sheet.document)
        XCTAssertEqual(sheet.bars.bars.map(\.number), numbers)
        XCTAssertTrue(sheet.bars.isWellFormed)
        let beats = try XCTUnwrap(sheet.score.score?.beatGrid.beatsSec)
        for bar in sheet.bars.bars {
            XCTAssertTrue(bar.beats.allSatisfy { b in beats.contains(b) && bar.contains(b) || abs(b - bar.start) < 1e-6 })
        }
        let map = sheet.score.metadata.measureMap
        for bar in sheet.bars.bars {
            let entry = try XCTUnwrap(map.first { $0.measure == bar.number })
            XCTAssertEqual(bar.start, entry.startSec)
            XCTAssertEqual(bar.timeSignatureLabel, entry.displayTimeSignature)
        }
    }

    // MARK: Core ML

    /// The bundled Core ML models (fp16 but BeatMetre) against upstream's JAX outputs for the same
    /// inputs: close, not equal (the app's scores may differ from upstream's where a decision is close).
    func testCoreMLIsCloseToJAX() async throws {
        _ = try networkEngine()
        let units = MLComputeUnits.cpuAndGPU
        // Its long beat tracker is another length than the other cases'.
        for name in ["fixture", "modulation_kr"] { try await checkCoreML(units, name) }
    }

    private func checkCoreML(_ units: MLComputeUnits, _ name: String) async throws {
        let reference = try EngineReference.load(name)
        let models = try CoreMLScoreModels(computeUnits: units)
        // Record what the engine asks the networks while it scores with the replayed outputs.
        final class Tee: ScoreModelRunner, @unchecked Sendable {
            let replay: ReplayScoreModels
            let models: CoreMLScoreModels
            var worst: [String: Float] = [:]
            init(_ replay: ReplayScoreModels, _ models: CoreMLScoreModels) { self.replay = replay; self.models = models }
            func run(_ request: ScoreModelRequest) throws -> [ScoreTensor] {
                let expected = try replay.run(request)
                let actual = try models.run(request)
                for e in expected {
                    guard let a = actual.first(where: { $0.name == e.name }) else { throw SheetMusicError.incompatibleModel(e.name) }
                    precondition(a.shape == e.shape, "\(e.name) \(a.shape) \(e.shape)")
                    let key = "\(ReplayScoreModels.kindName(request.model)).\(e.name)"
                    worst[key] = max(worst[key] ?? 0, zip(a.values, e.values).map { abs($0 - $1) }.max() ?? 0)
                }
                return expected
            }
        }
        let tee = Tee(ReplayScoreModels(reference), models)
        let engine = SheetMusicEngine(computeUnits: units) { _ in tee }
        _ = try await engine.sheet(for: reference.transcription, noteOffsets: reference.noteOffsets, title: "x")
        XCTAssertEqual(Set(tee.worst.keys.map { $0.split(separator: ".")[0] }), ["model1_long", "beat_metre", "model2_pass1", "model2_pass2"])
        for (name, error) in tee.worst.sorted(by: { $0.key < $1.key }) {
            // fp16, but for the positions in the long tracker (`tools/sheet-music/convert_long_tracker.py`).
            XCTAssertLessThan(error, 0.15, "\(name) max abs error \(error)")
        }
    }

    /// The app's whole path with the bundled Core ML models on every reference case. The FP16
    /// models change a few logits: the beat count, the bars (which beats start them), the pickup,
    /// the time signatures and the keys must still be upstream's exactly (beat times may move
    /// slightly); onsets, durations, staves and spellings agree for 97% of the notes; voices, where
    /// one changed affinity can move a run of notes to the other lane, for 80%. (The bars of the
    /// Swift port's end-to-end test.)
    func testCoreMLEndToEndMatchesUpstream() async throws {
        let units = MLComputeUnits.cpuAndGPU
        let label = TranscriptionEngine.describe(units)
        for name in EngineReference.names {
            let reference = try EngineReference.load(name)
            let engine = try networkEngine()
            let sheet = try await engine.sheet(for: reference.transcription, noteOffsets: reference.noteOffsets,
                                               title: reference.input.title, corrections: reference.corrections)
            let expected = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: EngineReference.url("\(name)/expected_score.json"))) as? [String: Any])
            let actual = try XCTUnwrap(JSONSerialization.jsonObject(with: sheet.result.scoreJSON) as? [String: Any])
            let score = try XCTUnwrap(actual["score"] as? [String: Any])
            let grid = try XCTUnwrap(score["beat_grid"] as? [String: Any])
            let metadata = try XCTUnwrap(actual["metadata"] as? [String: Any])
            func same(_ a: Any?, _ b: Any?) -> Bool {
                guard let a, let b else { return a == nil && b == nil }
                return NSArray(array: [a]).isEqual(to: [b])
            }
            XCTAssertEqual((grid["beats_sec"] as? [Double])?.count, (expected["beats_sec"] as? [Double])?.count, "\(label) \(name): beats")
            XCTAssertTrue(same(grid["downbeat_indices"], expected["downbeat_indices"]), "\(label) \(name): bars")
            XCTAssertTrue(same(grid["pickup_beats"], expected["pickup_beats"]), "\(label) \(name): pickup")
            XCTAssertTrue(same(metadata["metre_segments"], expected["metre_segments"]), "\(label) \(name): time signatures")
            XCTAssertTrue(same(metadata["key_segments"], expected["key_segments"]), "\(label) \(name): keys")
            XCTAssertTrue(same(score["key_mode"], expected["key_mode"]), "\(label) \(name): mode")

            let expectedNotes = try XCTUnwrap(expected["notes"] as? [[String: Any]])
            let notes = Dictionary((score["notes"] as? [[String: Any]] ?? []).map { ($0["note_id"] as? String ?? "", $0) },
                                   uniquingKeysWith: { a, _ in a })
            XCTAssertEqual(notes.count, expectedNotes.count, "\(label) \(name): notes")
            var agree: [String: Int] = [:]
            for e in expectedNotes {
                guard let id = e["note_id"] as? String, let n = notes[id] else { continue }
                for field in ["onset_quarter", "duration_quarter", "staff", "voice"] where same(n[field], e[field]) {
                    agree[field, default: 0] += 1
                }
                if same(n["step"], e["step"]) && same(n["alter"], e["alter"]) { agree["spelling", default: 0] += 1 }
            }
            let total = Double(max(1, expectedNotes.count))
            print("[SheetMusic] Core ML end-to-end \(label) \(name): \(sheet.seconds) s, agreement " +
                  agree.sorted { $0.key < $1.key }.map { "\($0.key) \(String(format: "%.3f", Double($0.value) / total))" }.joined(separator: ", "))
            for field in ["onset_quarter", "duration_quarter", "staff", "spelling"] {
                XCTAssertGreaterThanOrEqual(Double(agree[field] ?? 0) / total, 0.97, "\(label) \(name): \(field) agreement")
            }
            XCTAssertGreaterThanOrEqual(Double(agree["voice"] ?? 0) / total, 0.8, "\(label) \(name): voice agreement")
            XCTAssertEqual(sheet.unappliedCorrections, 0)
            let timings = await engine.lastTimings
            XCTAssertEqual(timings?.computeUnits, units, "\(label) \(name): ran as asked")
            for notes in ScoreOptions.Notes.allCases {
                for fold in [true, false] {
                    let rendition = try sheet.rendition(.init(notes: notes, foldRepeats: fold, title: "e2e", composer: ""))
                    XCTAssertTrue(rendition.document.contains("<score-partwise"))
                    Self.assertValidMusicXML(rendition.document, name: "\(label) \(name) \(notes) \(fold)")
                    XCTAssertTrue(rendition.bars.isWellFormed && !rendition.bars.isEmpty, "\(label) \(name) \(notes) \(fold)")
                }
            }
        }
    }

    /// Well-formed XML whose every measure fills exactly its time signature in each voice, with
    /// balanced ties and pedals (the invariants upstream's `validate_musicxml` checks).
    static func assertValidMusicXML(_ xml: String, name: String, file: StaticString = #filePath, line: UInt = #line) {
        let checker = MusicXMLChecker()
        let parser = XMLParser(data: Data(xml.utf8))
        parser.delegate = checker
        XCTAssertTrue(parser.parse(), "\(name): MusicXML is not well-formed: \(String(describing: parser.parserError))", file: file, line: line)
        XCTAssertEqual(checker.tieStarts, checker.tieStops, "\(name): ties", file: file, line: line)
        XCTAssertEqual(checker.pedalStarts, checker.pedalStops, "\(name): pedals", file: file, line: line)
        XCTAssertGreaterThan(checker.notes, 0, "\(name): notes", file: file, line: line)
        XCTAssertTrue(checker.badMeasures.isEmpty, "\(name): measures with wrong voice durations: \(checker.badMeasures)", file: file, line: line)
    }
}

/// Counts ties/pedals and checks each voice of each measure sums to the measure length (a voice's
/// `<forward>` skips count towards it). The Swift port's test checker, unchanged.
private final class MusicXMLChecker: NSObject, XMLParserDelegate {
    var tieStarts = 0, tieStops = 0, pedalStarts = 0, pedalStops = 0, notes = 0
    var badMeasures: [String] = []

    private var divisions = 24
    private var beats = 4, beatType = 4
    private var measureNumber = ""
    private var implicit = false
    private var voiceTotals: [Int: Int] = [:]
    private var text = ""
    private var inNote = false, isChord = false, isRest = false
    private var noteDuration = 0, noteVoice = 0
    private var inForward = false, forwardDuration = 0, forwardVoice = 0

    func parser(_ parser: XMLParser, didStartElement name: String, namespaceURI: String?, qualifiedName: String?,
                attributes: [String: String] = [:]) {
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
        text = ""
    }
}
