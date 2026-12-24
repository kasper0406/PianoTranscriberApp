//
//  ScoreEngine.swift
//  PianoTranscriber
//
//  midi-to-score's Rust scoring engine (`crates/score-ffi`, C ABI v1, bundled as
//  `model_utils/ScoreFFI.xcframework` with its header `model_utils/Headers/midi_to_score.h`),
//  driven from Swift. The engine does all of the scoring (features, beat tracking, bars, metre,
//  notes, voices, keys, spelling, clefs, dynamics, octave lines, rolled chords, repeats,
//  simplification, MusicXML); it asks the host to run its four networks and hands back MusicXML
//  and a score JSON. This file only moves data across the C ABI: the session loop
//  (`next → run the network → submit`), the networks on Core ML, ownership of the engine's
//  handles, and Decodable views of the JSON fields the app reads.
//
//  Upstream's own Swift package (`ios/MidiToScore`) drives the same ABI the same way; the app does
//  it itself because the package's model runner can't be replaced (the reference tests replay
//  upstream's own network outputs) or remembered between re-scorings.
//

import CoreML
import CryptoKit
import Foundation

// MARK: - Errors

/// A failure reported by the engine (`MTS_Status` and its message).
struct ScoreEngineError: Error, Equatable, CustomStringConvertible {
    var status: Int32
    var message: String

    var description: String { "midi-to-score engine status \(status): \(message)" }

    var isInvalidInput: Bool { status == Int32(MTS_STATUS_INVALID_ARGUMENT.rawValue) }

    static func check(_ status: Int32, _ message: @autoclosure () -> UnsafePointer<CChar>?) throws {
        guard status != Int32(MTS_STATUS_OK.rawValue) else { return }
        if status == Int32(MTS_STATUS_CANCELLED.rawValue) { throw CancellationError() }
        throw ScoreEngineError(status: status, message: message().map { String(cString: $0) } ?? "no message")
    }
}

// MARK: - Inputs

/// The engine's networks (`MTS_ModelKind`) that the bundled configuration uses. Kind 1, the half-minute
/// beat tracker, is not among them: since v1.1.0 the long beat tracker works alone.
enum ScoreModelKind: UInt32, Sendable, CaseIterable {
    case beatMetre = 2
    case noteRefinerPass1 = 3
    case noteRefinerPass2 = 4
    /// Follows the beat over up to about 7 minutes at once. One Core ML package with a function for each input length (`ScoreModelRequest.function`).
    case beatTrackerLong = 5

    /// The bundled Core ML model (`convert_coreml.py`'s names, as `runtime_config.json` gives them).
    var coreMLName: String {
        switch self {
        case .beatTrackerLong: "MidiToScore_BeatTrackerLong"
        case .beatMetre: "MidiToScore_BeatMetre"
        case .noteRefinerPass1: "MidiToScore_NoteRefinerPass1"
        case .noteRefinerPass2: "MidiToScore_NoteRefinerPass2"
        }
    }
}

/// A named float32 tensor, row-major and contiguous.
struct ScoreTensor: Sendable, Equatable {
    var name: String
    var shape: [Int]
    var values: [Float]
}

/// A network the engine asks for, with its named inputs (batch dimension included).
struct ScoreModelRequest: Sendable {
    var model: ScoreModelKind
    /// The function of the model's Core ML package to run, for a package with several (the long
    /// beat tracker's input lengths, "XS" to "L"): the part of the engine's contract key
    /// (`model1_long_beat_tracker:XS`) after the colon. Nil for a package with one.
    var function: String?
    var inputs: [ScoreTensor]

    static func function(contractKey: String) -> String? {
        contractKey.firstIndex(of: ":").map { String(contractKey[contractKey.index(after: $0)...]) }
    }
}

/// Runs one of the engine's networks and returns its named outputs.
protocol ScoreModelRunner: AnyObject, Sendable {
    /// Runs one row: every input's batch dimension is 1, as the bundled models take.
    func run(_ request: ScoreModelRequest) throws -> [ScoreTensor]
}

extension ScoreModelRunner {
    /// Answers a request of any batch size, one row at a time. The session is asked for batches of
    /// 1, but where the engine compares beat grids with the note refiner (its tempo repair) it sends
    /// 2, 4 or a multiple of 8 rows whatever the options say, filled up with copies of the last one.
    /// A row equal to the one before it is not run again.
    func runRows(of request: ScoreModelRequest) throws -> [ScoreTensor] {
        guard let rows = request.inputs.first?.shape.first, rows != 1 else { return try run(request) }
        guard rows > 0, request.inputs.allSatisfy({ $0.shape.first == rows && $0.values.count.isMultiple(of: rows) }) else {
            throw SheetMusicError.predictionFailed("the inputs have different batch sizes")
        }
        var outputs: [ScoreTensor] = []
        var previous: (inputs: [ScoreTensor], outputs: [ScoreTensor])?
        for row in 0..<rows {
            try Task.checkCancellation()
            let inputs = request.inputs.map { tensor in
                let count = tensor.values.count / rows
                return ScoreTensor(name: tensor.name, shape: [1] + tensor.shape.dropFirst(),
                                   values: Array(tensor.values[(row * count)..<((row + 1) * count)]))
            }
            let result: [ScoreTensor]
            if let previous, previous.inputs == inputs {
                result = previous.outputs
            } else {
                result = try run(ScoreModelRequest(model: request.model, function: request.function, inputs: inputs))
            }
            previous = (inputs, result)
            if row == 0 {
                outputs = result.map { ScoreTensor(name: $0.name, shape: [rows] + $0.shape.dropFirst(), values: $0.values) }
            } else {
                guard result.map(\.name) == outputs.map(\.name) else {
                    throw SheetMusicError.predictionFailed("the outputs differ between rows")
                }
                for i in outputs.indices { outputs[i].values += result[i].values }
            }
        }
        return outputs
    }
}

/// A note as the engine takes it: recording seconds, MIDI pitch and velocity.
struct EngineNote: Sendable, Equatable {
    var id: String
    var onset: Double
    var offset: Double
    var pitch: Int
    var velocity: Int
}

/// A sustain pedal hold (`value` its depth, 1 for on/off pedals).
struct EnginePedal: Sendable, Equatable {
    var onset: Double
    var offset: Double
    var value: Double = 1
}

/// A user correction as the engine takes it (`MTS_UserLock`, upstream's `UserOverrideLock`),
/// in recording seconds.
struct EngineLock: Sendable, Equatable, Codable {
    enum Kind: UInt32, Sendable, Codable {
        case downbeat = 1
        case beat = 2
        /// Value: pulse grouping id.
        case grouping = 3
        /// Value: beat scale (0.5 halves the beats, 2 doubles them).
        case tempoScale = 4
        /// Value: written time signature id.
        case writtenTS = 5
        /// Value: fifths, -7 (flats) to 7. The kinds from here on only change how the bars are
        /// written, never the beats, the bars or what the networks are asked.
        case keyMajor = 6
        case keyMinor = 7
        /// Value: staff, 1 (upper) or 2 (lower).
        case clefTreble = 8
        case clefBass = 9
    }

    enum Value: Sendable, Equatable, Codable {
        case none
        case int(Int32)
        case float(Double)
    }

    var kind: Kind
    var time: Double
    var end: Double?
    var value: Value = .none
}

/// Session options the app sets (`MTS_SessionOptions`; everything else stays upstream's default
/// except the batch sizes, 1 as the bundled models take; see `ScoreModelRunner.runRows(of:)`).
struct EngineOptions: Sendable, Equatable {
    /// 1 for sustain-extended note lengths, 0 for key releases (upstream's `--sustain-extended`).
    var offsetSemantics: Double
    var title = ""
    var composer = ""
}

// MARK: - Engine

/// An engine created from a runtime configuration (`runtime_config.json`, schema 2). Sessions may
/// be run from any thread, one at a time per engine.
final class ScoreEngineCore: @unchecked Sendable {
    static var abiVersion: UInt32 { mts_abi_version() }

    private let handle: OpaquePointer
    private let lock = NSLock()
    let schemaVersion: UInt32

    init(configJSON: String) throws {
        guard Self.abiVersion == MTS_ABI_VERSION else {
            throw ScoreEngineError(status: -2, message: "library ABI \(Self.abiVersion), header ABI \(MTS_ABI_VERSION)")
        }
        var engine: OpaquePointer?
        try ScoreEngineError.check(configJSON.withCString { mts_engine_create($0, &engine) }, mts_last_error_message())
        guard let engine else { throw ScoreEngineError(status: Int32(MTS_STATUS_NULL_POINTER.rawValue), message: "no engine") }
        handle = engine
        schemaVersion = mts_engine_schema_version(engine)
    }

    deinit {
        mts_engine_destroy(handle)
    }

    /// Scores the notes: runs a session to its end, asking `runner` for every network request.
    /// `onRequest` is called before each request runs. Checks for task cancellation between steps.
    func score(notes: [EngineNote], pedals: [EnginePedal], locks: [EngineLock], options: EngineOptions,
               runner: ScoreModelRunner, onRequest: (ScoreModelKind) -> Void = { _ in }) throws -> EngineResult {
        let session = try lock.withLock { try makeSession(notes: notes, pedals: pedals, locks: locks, options: options) }
        defer { mts_session_destroy(session) }
        func stopIfCancelled() throws {
            guard Task.isCancelled else { return }
            _ = mts_session_cancel(session)
            throw CancellationError()
        }
        while true {
            try stopIfCancelled()
            var action = MTS_NextAction()
            try ScoreEngineError.check(mts_session_next(session, &action), mts_session_last_error(session))
            let kind = action.kind
            var request: (id: UInt64, model: ScoreModelRequest)?
            do {
                defer { mts_next_action_release(&action) }
                if kind == UInt32(MTS_ACTION_RUN_MODEL.rawValue) {
                    request = try Self.copyRequest(action.request)
                }
            }
            switch kind {
            case UInt32(MTS_ACTION_DONE.rawValue):
                var result: OpaquePointer?
                try ScoreEngineError.check(mts_session_take_result(session, &result), mts_session_last_error(session))
                guard let result else { throw ScoreEngineError(status: Int32(MTS_STATUS_NULL_POINTER.rawValue), message: "no result") }
                return try EngineResult(handle: result)
            case UInt32(MTS_ACTION_CANCELLED.rawValue):
                throw CancellationError()
            case UInt32(MTS_ACTION_RUN_MODEL.rawValue):
                guard let request else { continue }
                onRequest(request.model.model)
                let outputs = try runner.runRows(of: request.model)
                // A prediction can take a while: don't let the engine go on with work nobody wants.
                try stopIfCancelled()
                try Self.submit(outputs, requestID: request.id, session: session)
            default:
                throw ScoreEngineError(status: Int32(MTS_STATUS_STATE_ERROR.rawValue), message: "unknown action \(kind)")
            }
        }
    }

    private func makeSession(notes: [EngineNote], pedals: [EnginePedal], locks: [EngineLock],
                             options: EngineOptions) throws -> OpaquePointer {
        var opts = MTS_SessionOptions()
        try ScoreEngineError.check(mts_session_options_default(&opts), mts_last_error_message())
        opts.mode = MTS_SESSION_MODE_FULL_SCORE
        opts.topk_rerank = 1
        opts.offset_semantics = options.offsetSemantics
        opts.trim_silence = 1
        opts.engrave_musicxml = 1
        opts.simplify_mode = UInt8(MTS_SIMPLIFY_NONE)
        opts.has_beat_metre = UInt8(MTS_BEAT_METRE_AUTO)
        opts.model1_batch_size = 1
        opts.beat_metre_batch_size = 1
        opts.model2_batch_size = 1

        let cPedals = pedals.map { MTS_PedalInterval(onset_sec: $0.onset, offset_sec: $0.offset, value: $0.value) }
        let cLocks = locks.map { lock -> MTS_UserLock in
            var c = MTS_UserLock()
            c.kind = lock.kind.rawValue
            c.time_sec = lock.time
            if let end = lock.end {
                c.has_end_time = 1
                c.end_time_sec = end
            }
            switch lock.value {
            case .none: break
            case .int(let v):
                c.has_int_value = 1
                c.int_value = v
            case .float(let v):
                c.has_float_value = 1
                c.float_value = v
            }
            return c
        }
        // Note ids, NUL-terminated, in one buffer that outlives the call.
        var ids = ContiguousArray<CChar>()
        var idOffsets: [Int] = []
        idOffsets.reserveCapacity(notes.count)
        for note in notes {
            idOffsets.append(ids.count)
            ids.append(contentsOf: note.id.utf8CString)
        }
        return try ids.withUnsafeBufferPointer { idBuffer in
            let cNotes = notes.indices.map { i in
                MTS_NoteEvent(onset_sec: notes[i].onset, offset_sec: notes[i].offset, pitch: Int32(notes[i].pitch),
                              velocity: Int32(notes[i].velocity), note_id: idBuffer.baseAddress!.advanced(by: idOffsets[i]))
            }
            return try options.title.withCString { title in
                try options.composer.withCString { composer in
                    opts.title = title
                    opts.composer = composer
                    var session: OpaquePointer?
                    let status = cNotes.withUnsafeBufferPointer { n in
                        cPedals.withUnsafeBufferPointer { p in
                            cLocks.withUnsafeBufferPointer { l in
                                mts_session_from_events(handle, n.baseAddress, UInt32(n.count), p.baseAddress, UInt32(p.count),
                                                        l.baseAddress, UInt32(l.count), &opts, &session)
                            }
                        }
                    }
                    try ScoreEngineError.check(status, mts_last_error_message())
                    guard let session else { throw ScoreEngineError(status: Int32(MTS_STATUS_NULL_POINTER.rawValue), message: "no session") }
                    return session
                }
            }
        }
    }

    /// The request's inputs, copied out of the engine's buffers (row-major).
    private static func copyRequest(_ request: MTS_ModelRequest) throws -> (UInt64, ScoreModelRequest) {
        guard let model = ScoreModelKind(rawValue: request.model) else {
            throw ScoreEngineError(status: Int32(MTS_STATUS_STATE_ERROR.rawValue), message: "unknown model \(request.model)")
        }
        guard let inputs = request.inputs else {
            throw ScoreEngineError(status: Int32(MTS_STATUS_NULL_POINTER.rawValue), message: "request without inputs")
        }
        var tensors: [ScoreTensor] = []
        for i in 0..<Int(request.input_count) {
            let input = inputs[i]
            guard let cName = input.name, let data = input.view.data, input.view.dtype == MTS_DTYPE_F32 else {
                throw ScoreEngineError(status: Int32(MTS_STATUS_INVALID_ARGUMENT.rawValue), message: "input \(i) is not a float32 tensor")
            }
            let rank = Int(input.view.rank)
            guard (1...Int(MTS_MAX_TENSOR_RANK)).contains(rank) else {
                throw ScoreEngineError(status: Int32(MTS_STATUS_INVALID_ARGUMENT.rawValue), message: "input \(i) has rank \(rank)")
            }
            let shape = withUnsafeBytes(of: input.view.shape) { Array($0.bindMemory(to: UInt64.self).prefix(rank)).map { Int($0) } }
            let strides = withUnsafeBytes(of: input.view.strides) { Array($0.bindMemory(to: UInt64.self).prefix(rank)).map { Int($0) } }
            let count = shape.reduce(1, *)
            let source = data.assumingMemoryBound(to: Float.self)
            var values = [Float](repeating: 0, count: count)
            let contiguous = strides == Self.rowMajorStrides(shape)
            values.withUnsafeMutableBufferPointer { out in
                if contiguous {
                    out.baseAddress!.update(from: source, count: count)
                } else {
                    for flat in 0..<count {
                        var rest = flat, offset = 0
                        for axis in stride(from: rank - 1, through: 0, by: -1) {
                            offset += (rest % shape[axis]) * strides[axis]
                            rest /= shape[axis]
                        }
                        out[flat] = source[offset]
                    }
                }
            }
            tensors.append(ScoreTensor(name: String(cString: cName), shape: shape, values: values))
        }
        let function = request.contract_key.flatMap { ScoreModelRequest.function(contractKey: String(cString: $0)) }
        return (request.request_id, ScoreModelRequest(model: model, function: function, inputs: tensors))
    }

    static func rowMajorStrides(_ shape: [Int]) -> [Int] {
        var strides = [Int](repeating: 1, count: shape.count)
        var step = 1
        for axis in stride(from: shape.count - 1, through: 0, by: -1) {
            strides[axis] = step
            step *= shape[axis]
        }
        return strides
    }

    private static func submit(_ outputs: [ScoreTensor], requestID: UInt64, session: OpaquePointer) throws {
        var names: [UnsafeMutablePointer<CChar>] = []
        defer { names.forEach { free($0) } }
        var views: [MTS_NamedTensorView] = []
        // The views point into `outputs`' arrays, which stay alive and unchanged through the call.
        func pin(_ index: Int, _ body: () throws -> Void) throws {
            guard index < outputs.count else { return try body() }
            let tensor = outputs[index]
            guard tensor.shape.count <= Int(MTS_MAX_TENSOR_RANK), tensor.shape.reduce(1, *) == tensor.values.count else {
                throw ScoreEngineError(status: Int32(MTS_STATUS_INVALID_ARGUMENT.rawValue), message: "output '\(tensor.name)' has a bad shape")
            }
            try tensor.values.withUnsafeBufferPointer { buffer in
                var shape: (UInt64, UInt64, UInt64, UInt64) = (0, 0, 0, 0)
                var strides: (UInt64, UInt64, UInt64, UInt64) = (0, 0, 0, 0)
                withUnsafeMutableBytes(of: &shape) { raw in
                    for (i, d) in tensor.shape.enumerated() { raw.storeBytes(of: UInt64(d), toByteOffset: i * 8, as: UInt64.self) }
                }
                withUnsafeMutableBytes(of: &strides) { raw in
                    for (i, s) in rowMajorStrides(tensor.shape).enumerated() { raw.storeBytes(of: UInt64(s), toByteOffset: i * 8, as: UInt64.self) }
                }
                let name = strdup(tensor.name)!
                names.append(name)
                let view = MTS_TensorView(data: UnsafeRawPointer(buffer.baseAddress), byte_length: UInt64(buffer.count * 4),
                                          dtype: MTS_DTYPE_F32, rank: UInt32(tensor.shape.count), shape: shape, strides: strides)
                views.append(MTS_NamedTensorView(name: UnsafePointer(name), view: view))
                try pin(index + 1, body)
            }
        }
        try pin(0) {
            try views.withUnsafeBufferPointer { v in
                try ScoreEngineError.check(mts_session_submit(session, requestID, v.baseAddress, UInt32(v.count)),
                                           mts_session_last_error(session))
            }
        }
    }
}

// MARK: - Result

/// A finished scoring: upstream's MusicXML, its score JSON, and re-engraving (writing the same
/// score again with other options, no networks run). Calls on one result are serialised.
final class EngineResult: @unchecked Sendable {
    private let lock = NSLock()
    private var handle: OpaquePointer?
    /// The MusicXML the session wrote (upstream's defaults: every note, repeats as detected).
    let musicXML: String
    /// The score JSON (`ScorePayloadJson`).
    let scoreJSON: Data

    fileprivate init(handle: OpaquePointer) throws {
        self.handle = handle
        do {
            var xml: UnsafePointer<CChar>?
            var xmlLength: UInt64 = 0
            try ScoreEngineError.check(mts_result_musicxml(handle, &xml, &xmlLength), mts_result_last_error(handle))
            var json: UnsafePointer<CChar>?
            var jsonLength: UInt64 = 0
            try ScoreEngineError.check(mts_result_score_json(handle, &json, &jsonLength), mts_result_last_error(handle))
            guard let xml, let json else { throw ScoreEngineError(status: Int32(MTS_STATUS_NULL_POINTER.rawValue), message: "empty result") }
            musicXML = String(decoding: UnsafeRawBufferPointer(start: xml, count: Int(xmlLength)), as: UTF8.self)
            scoreJSON = Data(bytes: json, count: Int(jsonLength))
        } catch {
            mts_result_destroy(handle)
            self.handle = nil
            throw error
        }
    }

    deinit {
        if let handle { mts_result_destroy(handle) }
    }

    /// Options for engraving (`mts_result_engrave`'s JSON).
    struct Engraving: Sendable, Hashable, Encodable {
        /// "clean" or "easy", nil for every note.
        var simplify: String?
        var title: String
        var composer: String
        /// Whether a passage played twice is written once between repeat signs (upstream's
        /// default detection).
        var foldRepeats: Bool

        private enum CodingKeys: String, CodingKey { case simplify, title, composer, detectRepeats = "detect_repeats" }

        func encode(to encoder: any Encoder) throws {
            var c = encoder.container(keyedBy: CodingKeys.self)
            try c.encode(simplify ?? "none", forKey: .simplify)
            try c.encode(title, forKey: .title)
            try c.encode(composer, forKey: .composer)
            if !foldRepeats { try c.encode(false, forKey: .detectRepeats) }
        }

        func json() throws -> String {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            return String(decoding: try encoder.encode(self), as: UTF8.self)
        }
    }

    /// The score written again with `engraving`, and how that document is laid out.
    func engrave(_ engraving: Engraving) throws -> (document: String, layout: EngineLayout) {
        let options = try engraving.json()
        let (document, layout) = try lock.withLock { () throws -> (String, Data) in
            guard let handle else { throw ScoreEngineError(status: Int32(MTS_STATUS_STATE_ERROR.rawValue), message: "result released") }
            var xml: UnsafeMutablePointer<CChar>?, json: UnsafeMutablePointer<CChar>?
            var xmlLength: UInt64 = 0, jsonLength: UInt64 = 0
            try ScoreEngineError.check(options.withCString { mts_result_engrave(handle, $0, &xml, &xmlLength, &json, &jsonLength) },
                                       mts_result_last_error(handle))
            defer {
                mts_string_free(xml)
                mts_string_free(json)
            }
            guard let xml, let json else { throw ScoreEngineError(status: Int32(MTS_STATUS_NULL_POINTER.rawValue), message: "no document") }
            return (String(decoding: UnsafeRawBufferPointer(start: xml, count: Int(xmlLength)), as: UTF8.self),
                    Data(bytes: json, count: Int(jsonLength)))
        }
        return (document, try JSONDecoder().decode(EngineLayout.self, from: layout))
    }

    /// What the networks make of the metre of `[start, end)` recording seconds: the probability of
    /// each written time signature ("3/4"). Empty where there are no beats.
    func writtenTimeSignatures(from start: Double, to end: Double) throws -> [String: Double] {
        struct Evidence: Decodable {
            struct Choice: Decodable { var label: String; var probability: Double }
            var written_ts: [Choice]
        }
        let data = try lock.withLock { () throws -> Data in
            guard let handle else { throw ScoreEngineError(status: Int32(MTS_STATUS_STATE_ERROR.rawValue), message: "result released") }
            var json: UnsafeMutablePointer<CChar>?
            var length: UInt64 = 0
            try ScoreEngineError.check(mts_result_metre_evidence_json(handle, start, end, &json, &length), mts_result_last_error(handle))
            guard let json else { throw ScoreEngineError(status: Int32(MTS_STATUS_NULL_POINTER.rawValue), message: "no evidence") }
            defer { mts_string_free(json) }
            return Data(bytes: json, count: Int(length))
        }
        let choices = try JSONDecoder().decode(Evidence.self, from: data).written_ts
        return Dictionary(choices.map { ($0.label, $0.probability) }, uniquingKeysWith: { a, _ in a })
    }

    func decodeScore() throws -> EngineScore {
        try EngineScore.decode(scoreJSON)
    }
}

// MARK: - Layout JSON

/// The fields of an engraving's layout JSON (`mts_result_engrave`) the app reads.
struct EngineLayout: Decodable, Sendable, Equatable {
    struct Measure: Decodable, Sendable, Equatable {
        /// The measure (in recording order) whose notes are printed here.
        var sourceMeasure: Int
        /// "treble" or "bass" where the measure starts, for the upper and the lower staff.
        var clefs: [String]

        private enum CodingKeys: String, CodingKey { case sourceMeasure = "source_measure", clefs }
    }

    var printedMeasures: [Measure]
    /// How this document folds repeats (a simplified one can fold others than the score's own).
    var repeatMap: EngineScore.RepeatMap?

    private enum CodingKeys: String, CodingKey { case printedMeasures = "printed_measures", repeatMap = "repeat_map" }
}

// MARK: - Score JSON

/// The fields of the engine's score JSON the app reads, by the engine's own (snake_case) names, so
/// any `JSONDecoder` reads them. Times are recording seconds.
struct EngineScore: Decodable, Sendable, Equatable {
    struct Grid: Decodable, Sendable, Equatable {
        var beatsSec: [Double]
        var downbeatIndices: [Int]
        var locks: [Lock]?

        private enum CodingKeys: String, CodingKey { case beatsSec = "beats_sec", downbeatIndices = "downbeat_indices", locks }

        struct Lock: Decodable, Sendable, Equatable {
            var kind: String
            var timeSec: Double
            var endTimeSec: Double?

            private enum CodingKeys: String, CodingKey { case kind, timeSec = "time_sec", endTimeSec = "end_time_sec" }
        }

        var downbeatsSec: [Double] { downbeatIndices.compactMap { beatsSec.indices.contains($0) ? beatsSec[$0] : nil } }
    }

    struct Note: Decodable, Sendable, Equatable {
        var noteId: String
        var pitch: Int
        var onsetSec: Double
        var onsetQuarter: Double
        var measure: Int
        var isGrace: Bool

        private enum CodingKeys: String, CodingKey {
            case noteId = "note_id", pitch, onsetSec = "onset_sec", onsetQuarter = "onset_quarter", measure, isGrace = "is_grace"
        }
    }

    struct Score: Decodable, Sendable, Equatable {
        var beatGrid: Grid
        var keyFifths: Int
        var keyMode: String
        var notes: [Note]
        var title: String
        var composer: String

        private enum CodingKeys: String, CodingKey {
            case beatGrid = "beat_grid", keyFifths = "key_fifths", keyMode = "key_mode", notes, title, composer
        }
    }

    struct Measure: Decodable, Sendable, Equatable {
        var measure: Int
        var isPickup: Bool
        var displayTimeSignature: String
        var nominalTimeSignature: String
        var startBeat: Double
        var endBeat: Double
        var startQuarter: Double
        var endQuarter: Double
        var startSec: Double
        var endSec: Double

        private enum CodingKeys: String, CodingKey {
            case measure, isPickup = "is_pickup", displayTimeSignature = "display_time_signature"
            case nominalTimeSignature = "nominal_time_signature", startBeat = "start_beat", endBeat = "end_beat"
            case startQuarter = "start_quarter", endQuarter = "end_quarter", startSec = "start_sec", endSec = "end_sec"
        }
    }

    struct KeySegment: Decodable, Sendable, Equatable {
        var startBar: Int
        var endBar: Int
        var fifths: Int
        var mode: String

        init(from decoder: any Decoder) throws {
            var c = try decoder.unkeyedContainer()
            startBar = try c.decode(Int.self)
            endBar = try c.decode(Int.self)
            fifths = try c.decode(Int.self)
            mode = try c.decode(String.self)
        }

        init(startBar: Int, endBar: Int, fifths: Int, mode: String) {
            self.startBar = startBar
            self.endBar = endBar
            self.fifths = fifths
            self.mode = mode
        }
    }

    struct RepeatMap: Decodable, Sendable, Equatable {
        struct Section: Decodable, Sendable, Equatable {
            var unfoldedPass1: [Int]
            var unfoldedPass2: [Int]
            var volta1Unfolded: [Int]?
            var volta2Unfolded: [Int]?

            private enum CodingKeys: String, CodingKey {
                case unfoldedPass1 = "unfolded_pass1", unfoldedPass2 = "unfolded_pass2"
                case volta1Unfolded = "volta1_unfolded", volta2Unfolded = "volta2_unfolded"
            }
        }

        var folded: Bool
        var repeats: [Section]
        /// Unfolded measure number (as a string) → printed measure number.
        var unfoldedToVisual: [String: Int]

        private enum CodingKeys: String, CodingKey { case folded, repeats, unfoldedToVisual = "unfolded_to_visual" }
    }

    /// A key or clef lock the engine took (`beatGrid.locks` lists the others).
    struct NotationLock: Decodable, Sendable, Equatable {
        var kind: String
        var timeSec: Double
        /// Set when the lock covers no bar, so has no effect.
        var noBars: Bool?

        private enum CodingKeys: String, CodingKey { case kind, timeSec = "time_sec", noBars = "no_bars" }
    }

    struct Metadata: Decodable, Sendable, Equatable {
        var keySegments: [KeySegment]
        var measureMap: [Measure]
        var repeatMap: RepeatMap?
        var trimOffsetSec: Double
        var notationLocks: [NotationLock]?

        private enum CodingKeys: String, CodingKey {
            case keySegments = "key_segments", measureMap = "measure_map", repeatMap = "repeat_map", trimOffsetSec = "trim_offset_sec"
            case notationLocks = "notation_locks"
        }
    }

    var hasScore: Bool
    var score: Score?
    var metadata: Metadata

    private enum CodingKeys: String, CodingKey { case hasScore = "has_score", score, metadata }

    static func decode(_ data: Data) throws -> EngineScore {
        try JSONDecoder().decode(EngineScore.self, from: data)
    }
}

// MARK: - Core ML

/// The bundled Core ML models, run on `computeUnits`. Outputs are float32 whatever the model
/// computes in; a non-finite value fails the prediction.
///
/// The models but BeatMetre compute in fp16, which Core ML's CPU kernels get wrong (Apple
/// FB26047485, FB26047507): they are for the GPU (`SheetMusicEngine.defaultComputeUnits`).
final class CoreMLScoreModels: ScoreModelRunner, @unchecked Sendable {
    let computeUnits: MLComputeUnits
    private let bundle: Bundle
    private let models: [ScoreModelKind: MLModel]
    /// The long beat tracker for the input length used last. Only one is kept: each length is a
    /// model of its own to Core ML, and a piece uses one (two when the engine listens again at
    /// half speed).
    private var long: (function: String, model: MLModel)?
    private let lock = NSLock()

    static func bundledURL(_ model: ScoreModelKind, bundle: Bundle = .main) -> URL? {
        bundle.url(forResource: model.coreMLName, withExtension: "mlmodelc")
    }

    init(computeUnits: MLComputeUnits, bundle: Bundle = .main) throws {
        var models: [ScoreModelKind: MLModel] = [:]
        for kind in ScoreModelKind.allCases where kind != .beatTrackerLong {
            models[kind] = try Self.load(kind, function: nil, computeUnits: computeUnits, bundle: bundle)
        }
        self.models = models
        self.computeUnits = computeUnits
        self.bundle = bundle
    }

    private static func load(_ kind: ScoreModelKind, function: String?, computeUnits: MLComputeUnits, bundle: Bundle) throws -> MLModel {
        guard let url = bundledURL(kind, bundle: bundle) else { throw SheetMusicError.modelNotFound }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits
        configuration.functionName = function
        do {
            return try MLModel(contentsOf: url, configuration: configuration)
        } catch {
            throw SheetMusicError.incompatibleModel(error.localizedDescription)
        }
    }

    private func model(for request: ScoreModelRequest) throws -> MLModel {
        guard request.model == .beatTrackerLong else {
            guard let model = models[request.model] else { throw SheetMusicError.modelNotFound }
            return model
        }
        guard let function = request.function else { throw SheetMusicError.incompatibleModel("no input length given") }
        return try lock.withLock {
            if let long, long.function == function { return long.model }
            // Released before the next is loaded, so two are never held.
            long = nil
            let model = try Self.load(.beatTrackerLong, function: function, computeUnits: computeUnits, bundle: bundle)
            long = (function, model)
            return model
        }
    }

    func run(_ request: ScoreModelRequest) throws -> [ScoreTensor] {
        let mlModel = try model(for: request)
        return try autoreleasepool {
            var features: [String: MLFeatureValue] = [:]
            for tensor in request.inputs {
                let array = try MLMultiArray(shape: tensor.shape.map { NSNumber(value: $0) }, dataType: .float32)
                // The strides and buffer to write are the ones this access gives (it may move the storage).
                let copied = array.withUnsafeMutableBytes { raw, strides -> Bool in
                    guard Array(strides) == ScoreEngineCore.rowMajorStrides(tensor.shape),
                          raw.count >= tensor.values.count * MemoryLayout<Float>.size else { return false }
                    tensor.values.withUnsafeBytes { raw.copyMemory(from: $0) }
                    return true
                }
                guard copied else { throw SheetMusicError.incompatibleModel("input '\(tensor.name)' is not a row-major float32 array") }
                features[tensor.name] = MLFeatureValue(multiArray: array)
            }
            let output: MLFeatureProvider
            do {
                output = try mlModel.prediction(from: try MLDictionaryFeatureProvider(dictionary: features))
            } catch {
                throw SheetMusicError.predictionFailed(error.localizedDescription)
            }
            return try mlModel.modelDescription.outputDescriptionsByName.keys.sorted().map { name in
                guard let array = output.featureValue(for: name)?.multiArrayValue else {
                    throw SheetMusicError.incompatibleModel("missing output '\(name)'")
                }
                let tensor = try Self.read(array, name: name)
                guard tensor.values.allSatisfy(\.isFinite) else {
                    throw SheetMusicError.predictionFailed("'\(name)' contains non-finite values")
                }
                return tensor
            }
        }
    }

    private static func read(_ array: MLMultiArray, name: String) throws -> ScoreTensor {
        let shape = array.shape.map(\.intValue)
        let strides = array.strides.map(\.intValue)
        let count = shape.reduce(1, *)
        var values = [Float](repeating: 0, count: count)
        func gather<T>(_ type: T.Type, _ convert: (T) -> Float) {
            array.withUnsafeBytes { raw in
                let p = raw.bindMemory(to: T.self)
                for flat in 0..<count {
                    var rest = flat, offset = 0
                    for axis in stride(from: shape.count - 1, through: 0, by: -1) {
                        offset += (rest % shape[axis]) * strides[axis]
                        rest /= shape[axis]
                    }
                    values[flat] = convert(p[offset])
                }
            }
        }
        switch array.dataType {
        case .float32: gather(Float32.self) { $0 }
        case .float16: gather(Float16.self) { Float($0) }
        default: throw SheetMusicError.incompatibleModel("'\(name)' has an unsupported data type")
        }
        return ScoreTensor(name: name, shape: shape, values: values)
    }
}

// MARK: - Remembered outputs

/// Remembers network outputs by a digest of the network and all of its named inputs, so scoring
/// the same transcription again (after a correction, or for another screen) runs only the
/// windows whose inputs changed. The networks are deterministic for a compute unit, so a
/// remembered output is the one the network would give again. Bounded by bytes, oldest first out.
final class MemoizingScoreModelRunner: ScoreModelRunner, @unchecked Sendable {
    let base: ScoreModelRunner
    private let byteBudget: Int
    private var outputs: [SHA256Digest: [ScoreTensor]] = [:]
    private var order: [(key: SHA256Digest, bytes: Int)] = []
    private var bytes = 0
    private(set) var hits = 0
    private(set) var misses = 0

    init(_ base: ScoreModelRunner, byteBudget: Int = 96 << 20) {
        self.base = base
        self.byteBudget = byteBudget
    }

    static func digest(_ request: ScoreModelRequest) -> SHA256Digest {
        var hasher = SHA256()
        withUnsafeBytes(of: request.model.rawValue) { hasher.update(bufferPointer: $0) }
        for tensor in request.inputs.sorted(by: { $0.name < $1.name }) {
            hasher.update(data: Data(tensor.name.utf8))
            for d in tensor.shape { withUnsafeBytes(of: Int64(d)) { hasher.update(bufferPointer: $0) } }
            tensor.values.withUnsafeBytes { hasher.update(bufferPointer: $0) }
        }
        return hasher.finalize()
    }

    func run(_ request: ScoreModelRequest) throws -> [ScoreTensor] {
        let key = Self.digest(request)
        if let hit = outputs[key] {
            hits += 1
            return hit
        }
        misses += 1
        let result = try base.run(request)
        let size = result.reduce(0) { $0 + $1.values.count * 4 }
        outputs[key] = result
        order.append((key, size))
        bytes += size
        while bytes > byteBudget, let oldest = order.first {
            order.removeFirst()
            outputs[oldest.key] = nil
            bytes -= oldest.bytes
        }
        return result
    }
}
