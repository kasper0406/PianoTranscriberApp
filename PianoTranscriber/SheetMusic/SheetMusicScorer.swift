//
//  SheetMusicScorer.swift
//  PianoTranscriber
//
//  The on-device midi-to-score pipeline: transcribed notes and pedals → Model 1 beat tracker →
//  reconciler → Model 2 note refiner → key, spelling, voices → `ScoreResult` / MusicXML.
//  Mirrors midi-to-score `score_piece_m2` with `offset_semantics = 1.0` (sustain-extended notes).
//

import CoreML
import Foundation
import os

/// Runs the two neural networks of the scorer for one window at a time.
protocol ScoreModelRunner: AnyObject, Sendable {
    /// Inputs `[1536, 208]`, `[1536]`, `[192, 48]`, `[192]` (row-major, batch dimension dropped).
    func beatTracker(x: [Float], mask: [Float], globalX: [Float], globalMask: [Float]) throws -> BeatTrackerWindowOutputs
    /// Inputs `[512, 64]`, `[512]`.
    func noteRefiner(x: [Float], mask: [Float]) throws -> NoteRefinerWindowOutputs
}

enum SheetMusicError: LocalizedError, Equatable {
    case noNotes
    case modelNotFound
    case incompatibleModel(String)
    case predictionFailed(String)
    case configurationMissing
    case invalidInput(String)

    var errorDescription: String? {
        switch self {
        case .noNotes: "This transcription has no notes to write as sheet music."
        case .invalidInput(let detail): "This transcription can't be written as sheet music (\(detail))."
        case .modelNotFound: "The sheet music models are missing from the app."
        case .incompatibleModel(let detail): "The sheet music models could not be used (\(detail))."
        case .predictionFailed(let detail): "The sheet music models failed (\(detail))."
        case .configurationMissing: "The sheet music configuration is missing from the app."
        }
    }

    /// Failures a different compute unit might avoid.
    var isModelFailure: Bool {
        switch self {
        case .incompatibleModel, .predictionFailed: true
        case .noNotes, .modelNotFound, .configurationMissing, .invalidInput: false
        }
    }
}

enum SheetMusicProgress: Equatable, Sendable {
    case findingBeats(Double)
    case placingBars
    case placingNotes(Double)
    case writingScore

    /// Overall fraction for a single progress bar.
    var fraction: Double {
        switch self {
        case .findingBeats(let f): 0.05 + 0.45 * f
        case .placingBars: 0.55
        case .placingNotes(let f): 0.6 + 0.35 * f
        case .writingScore: 0.97
        }
    }
}

/// Intermediate results kept for tests and diagnostics.
final class SheetMusicTrace {
    var beatTrackerFeatures: FloatMatrix?
    var emissions: BeatEmissions?
    var noteGridInputs: NoteGridInputs?
}

enum SheetMusicPipeline {
    /// The scorer was trained to read note offsets as sustain-extended sounding lengths (1.0)
    /// or key releases (0.0). The transcription model's offsets include the sustain pedal.
    static let offsetSemantics = 1.0

    static func notes(from transcription: Transcription) -> (notes: [ScorerNote], pedals: [ScorerPedal]) {
        let notes = transcription.notes.enumerated().map { i, n in
            ScorerNote(id: "n\(i)", onset: n.onset, offset: n.offset, pitch: n.key, velocity: n.velocity)
        }
        let pedals = transcription.pedals.map { ScorerPedal(onset: $0.onset, offset: $0.offset) }
        return (notes, pedals)
    }

    /// Longest piece the scorer accepts. Frame features take about 150 MB per hour, so this bounds
    /// memory well above the app's one-hour recording limit.
    static let maxSeconds = 2.0 * 3600

    /// Rejects input the feature encoders cannot index safely: pitches off the 88-key piano,
    /// velocities outside MIDI range, and non-finite, negative or over-long times.
    /// A finite `offset <= onset` is allowed; the encoders give it the minimum duration.
    static func validate(notes: [ScorerNote], pedals: [ScorerPedal]) throws {
        guard !notes.isEmpty else { throw SheetMusicError.noNotes }
        func validTime(_ t: Double) -> Bool { t.isFinite && t >= 0 && t <= maxSeconds }
        for n in notes {
            guard (pianoLowestMidiKey...(pianoLowestMidiKey + 87)).contains(n.pitch) else {
                throw SheetMusicError.invalidInput("a note is outside the piano range")
            }
            guard (0...127).contains(n.velocity) else {
                throw SheetMusicError.invalidInput("a note has an invalid velocity")
            }
            guard validTime(n.onset), validTime(n.offset) else {
                throw SheetMusicError.invalidInput(
                    n.onset.isFinite && n.offset.isFinite && max(n.onset, n.offset) > maxSeconds
                        ? "it is longer than two hours" : "a note has an invalid time")
            }
        }
        for p in pedals {
            guard validTime(p.onset), validTime(p.offset) else {
                throw SheetMusicError.invalidInput(
                    p.onset.isFinite && p.offset.isFinite && max(p.onset, p.offset) > maxSeconds
                        ? "it is longer than two hours" : "a pedal has an invalid time")
            }
        }
    }

    /// Runs the full pipeline. `progress` is called synchronously from the calling thread.
    static func score(notes: [ScorerNote], pedals: [ScorerPedal], title: String, composer: String = "",
                      calibration: ScorerCalibration, runner: ScoreModelRunner,
                      trace: SheetMusicTrace? = nil,
                      progress: (SheetMusicProgress) -> Void = { _ in }) throws -> ScoreResult {
        try validate(notes: notes, pedals: pedals)
        try Task.checkCancellation()
        let ordered = notes.sorted(by: ScorerNote.referenceOrder)
        let orderedPedals = pedals.sorted(by: ScorerPedal.referenceOrder)

        // Model 1: 50 Hz frame features → overlapping 30.72 s windows → stitched emissions.
        progress(.findingBeats(0))
        let x = BeatTrackerFeatures.encodePieceFrames(notes: ordered, pedals: orderedPedals, offsetSemantics: offsetSemantics)
        try Task.checkCancellation()
        let global = BeatTrackerFeatures.globalContext(x)
        trace?.beatTrackerFeatures = x
        let starts = BeatTrackerFeatures.windowStarts(totalFrames: x.rows)
        var m1Outputs: [(start: Int, outputs: BeatTrackerWindowOutputs)] = []
        for (i, s) in starts.enumerated() {
            try Task.checkCancellation()
            let local = BeatTrackerFeatures.window(x, start: s)
            let g = BeatTrackerFeatures.globalWindow(global, localStart: s)
            let out = try runner.beatTracker(x: local.x, mask: local.mask, globalX: g.x, globalMask: g.mask)
            m1Outputs.append((s, out))
            progress(.findingBeats(Double(i + 1) / Double(starts.count)))
        }
        try Task.checkCancellation()
        let emissions = BeatTrackerStitching.stitch(m1Outputs, totalFrames: x.rows, calibration: calibration)
        trace?.emissions = emissions

        try Task.checkCancellation()
        progress(.placingBars)
        let grid = try Reconciler.reconcile(emissions, calibration: calibration)

        // Model 2: 512-note windows with beat-grid conditioning → onsets, durations, staves, voices.
        let gridInputs = NoteRefinerFeatures.gridInputs(ordered, grid: grid)
        trace?.noteGridInputs = gridInputs
        let m2Starts = NoteRefinerFeatures.windowStarts(noteCount: ordered.count)
        var m2Outputs: [(start: Int, outputs: NoteRefinerWindowOutputs)] = []
        progress(.placingNotes(0))
        for (i, s) in m2Starts.enumerated() {
            try Task.checkCancellation()
            let e = min(ordered.count, s + ScorerVocab.m2WindowNotes)
            let w = NoteRefinerFeatures.window(notes: ordered, range: s..<e, pedals: orderedPedals, grid: gridInputs,
                                               offsetSemantics: offsetSemantics)
            m2Outputs.append((s, try runner.noteRefiner(x: w.x, mask: w.mask)))
            progress(.placingNotes(Double(i + 1) / Double(m2Starts.count)))
        }
        try Task.checkCancellation()
        var qnotes = NoteRefinerDecoding.decode(ordered: ordered, pedals: orderedPedals, grid: grid,
                                                gridInputs: gridInputs, windows: m2Outputs)

        try Task.checkCancellation()
        progress(.writingScore)
        let key = KeyEstimation.estimate(ordered)
        let spellings = PitchSpeller.spell(qnotes.map(\.pitch), keyFifths: key.fifths)
        for i in qnotes.indices {
            qnotes[i].step = spellings[i].step
            qnotes[i].alter = spellings[i].alter
            qnotes[i].octave = spellings[i].octave
        }
        return ScoreResult(grid: grid, keyFifths: key.fifths, keyMode: key.mode, notes: qnotes,
                           pedalLines: PedalLines.simplify(orderedPedals, grid: grid),
                           title: title, composer: composer,
                           pickupQuarters: grid.beatToQuarter(Double(grid.pickupBeats)))
    }
}

// MARK: - Core ML

/// The bundled Core ML models (`MidiToScore_BeatTracker`, `MidiToScore_NoteRefiner`, FP16 weights,
/// float32 I/O). Predictions are serialised by the owning actor.
final class CoreMLScoreModels: ScoreModelRunner, @unchecked Sendable {
    private let beatTrackerModel: MLModel
    private let noteRefinerModel: MLModel
    let computeUnits: MLComputeUnits

    static func bundledURL(_ name: String, bundle: Bundle = .main) -> URL? {
        bundle.url(forResource: name, withExtension: "mlmodelc")
    }

    init(computeUnits: MLComputeUnits, bundle: Bundle = .main) throws {
        guard let m1 = Self.bundledURL("MidiToScore_BeatTracker", bundle: bundle),
              let m2 = Self.bundledURL("MidiToScore_NoteRefiner", bundle: bundle) else {
            throw SheetMusicError.modelNotFound
        }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits
        do {
            beatTrackerModel = try MLModel(contentsOf: m1, configuration: configuration)
            noteRefinerModel = try MLModel(contentsOf: m2, configuration: configuration)
        } catch {
            throw SheetMusicError.incompatibleModel(error.localizedDescription)
        }
        self.computeUnits = computeUnits
    }

    private static func multiArray(_ values: [Float], shape: [Int]) throws -> MLMultiArray {
        let array = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float32)
        array.withUnsafeMutableBytes { raw, strides in
            let base = raw.bindMemory(to: Float32.self).baseAddress!
            if shape.count == 3 {
                let (rows, cols) = (shape[1], shape[2])
                for r in 0..<rows {
                    for c in 0..<cols { base[r * strides[1] + c * strides[2]] = values[r * cols + c] }
                }
            } else {
                for i in 0..<shape[1] { base[i * strides[1]] = values[i] }
            }
        }
        return array
    }

    /// Reads an output as a row-major `[rows, cols]` float array (batch dimension dropped).
    private static func read(_ features: MLFeatureProvider, _ name: String, rows: Int, cols: Int?) throws -> [Float] {
        guard let array = features.featureValue(for: name)?.multiArrayValue else {
            throw SheetMusicError.incompatibleModel("missing output '\(name)'")
        }
        let shape = array.shape.map(\.intValue)
        let expected = cols.map { [1, rows, $0] } ?? [1, rows]
        guard shape == expected else {
            throw SheetMusicError.incompatibleModel("'\(name)' has shape \(shape), expected \(expected)")
        }
        let c = cols ?? 1
        var out = [Float](repeating: 0, count: rows * c)
        let strides = array.strides.map(\.intValue)
        let rowStride = strides[1]
        let colStride = cols == nil ? 0 : strides[2]
        switch array.dataType {
        case .float32:
            array.withUnsafeBytes { raw in
                let p = raw.bindMemory(to: Float32.self)
                for r in 0..<rows { for k in 0..<c { out[r * c + k] = p[r * rowStride + k * colStride] } }
            }
        case .float16:
            array.withUnsafeBytes { raw in
                let p = raw.bindMemory(to: Float16.self)
                for r in 0..<rows { for k in 0..<c { out[r * c + k] = Float(p[r * rowStride + k * colStride]) } }
            }
        default:
            throw SheetMusicError.incompatibleModel("'\(name)' has an unsupported data type")
        }
        guard out.allSatisfy(\.isFinite) else {
            throw SheetMusicError.predictionFailed("'\(name)' contains non-finite values")
        }
        return out
    }

    private static func predict(_ model: MLModel, _ inputs: [String: MLMultiArray]) throws -> MLFeatureProvider {
        do {
            let provider = try MLDictionaryFeatureProvider(dictionary: inputs.mapValues { MLFeatureValue(multiArray: $0) })
            return try model.prediction(from: provider)
        } catch {
            throw SheetMusicError.predictionFailed(error.localizedDescription)
        }
    }

    func beatTracker(x: [Float], mask: [Float], globalX: [Float], globalMask: [Float]) throws -> BeatTrackerWindowOutputs {
        let w = ScorerVocab.m1WindowFrames, t = ScorerVocab.m1Tokens, g = ScorerVocab.m1GlobalTokens
        return try autoreleasepool {
            let out = try Self.predict(beatTrackerModel, [
                "x": try Self.multiArray(x, shape: [1, w, ScorerVocab.m1InputDim]),
                "valid_mask": try Self.multiArray(mask, shape: [1, w]),
                "x_global": try Self.multiArray(globalX, shape: [1, g, ScorerVocab.m1GlobalDim]),
                "global_mask": try Self.multiArray(globalMask, shape: [1, g]),
            ])
            return BeatTrackerWindowOutputs(
                eventLogits: try Self.read(out, "event_logits", rows: w, cols: ScorerVocab.numEventClasses),
                groupingLogits: try Self.read(out, "grouping_logits", rows: t, cols: ScorerVocab.numPulseGroupings),
                ibiLogits: try Self.read(out, "ibi_logits", rows: w, cols: ScorerVocab.numIBIBins),
                phaseSC: try Self.read(out, "phase_sc", rows: w, cols: 2),
                subframe: try Self.read(out, "subframe", rows: w, cols: nil),
                tsChangeLogits: try Self.read(out, "ts_change_logits", rows: t, cols: nil),
                writtenTSLogits: try Self.read(out, "written_ts_logits", rows: t, cols: ScorerVocab.numWrittenTS))
        }
    }

    func noteRefiner(x: [Float], mask: [Float]) throws -> NoteRefinerWindowOutputs {
        let n = ScorerVocab.m2WindowNotes
        return try autoreleasepool {
            let out = try Self.predict(noteRefinerModel, [
                "x": try Self.multiArray(x, shape: [1, n, ScorerVocab.m2FeatureDim]),
                "valid_mask": try Self.multiArray(mask, shape: [1, n]),
            ])
            return NoteRefinerWindowOutputs(
                onsetLogits: try Self.read(out, "onset_logits", rows: n, cols: ScorerVocab.numOnsetClasses),
                durationLogits: try Self.read(out, "duration_logits", rows: n, cols: ScorerVocab.numDurationClasses),
                staffLogits: try Self.read(out, "staff_logits", rows: n, cols: 2),
                voiceLogits: try Self.read(out, "voice_logits", rows: n, cols: ScorerVocab.m2VoiceLogits))
        }
    }
}

// MARK: - Engine

/// Runs the scorer off the main thread; loads the models once and falls back to the CPU if
/// another compute unit fails or returns non-finite values.
actor SheetMusicEngine {
    static let shared = SheetMusicEngine()

    private static let logger = Logger(
        subsystem: Bundle.main.bundleIdentifier ?? "PianoTranscriber", category: "SheetMusic")

    /// Sheet music models are small; the GPU keeps closest to the reference on the Mac.
    /// The simulator runs them on the CPU (as it does the transcription model).
    /// In DEBUG builds `-PTScoreComputeUnits cpuAndGPU|cpuAndNeuralEngine|all|cpuOnly` overrides it.
    static var defaultComputeUnits: MLComputeUnits {
        #if DEBUG
        if let override = TranscriptionEngine.parseComputeUnits(UserDefaults.standard.string(forKey: "PTScoreComputeUnits")) {
            return override
        }
        #endif
        #if targetEnvironment(simulator)
        return .cpuOnly
        #else
        return .cpuAndGPU
        #endif
    }

    struct Timings: Sendable, Equatable {
        var computeUnits: MLComputeUnits
        var seconds: Double
        var usedCPUFallback: Bool
    }

    private let computeUnits: MLComputeUnits
    private var models: CoreMLScoreModels?
    private var calibration: ScorerCalibration?
    private(set) var lastTimings: Timings?

    init(computeUnits: MLComputeUnits = SheetMusicEngine.defaultComputeUnits) {
        self.computeUnits = computeUnits
    }

    static func loadCalibration(bundle: Bundle = .main) throws -> ScorerCalibration {
        guard let url = bundle.url(forResource: "MidiToScoreConfig", withExtension: "json") else {
            throw SheetMusicError.configurationMissing
        }
        return try ScorerCalibration.load(from: url)
    }

    /// Scores `transcription` and writes the MusicXML document, all off the main actor.
    func musicXML(for transcription: Transcription, title: String,
                  progress: @escaping @Sendable (SheetMusicProgress) -> Void) async throws -> String {
        let result = try await score(transcription, title: title, progress: progress)
        try Task.checkCancellation()
        return MusicXMLWriter.document(for: result)
    }

    func score(_ transcription: Transcription, title: String,
               progress: @escaping @Sendable (SheetMusicProgress) -> Void) async throws -> ScoreResult {
        // A request cancelled while queued behind another should not load models or encode features.
        try Task.checkCancellation()
        let (notes, pedals) = SheetMusicPipeline.notes(from: transcription)
        try SheetMusicPipeline.validate(notes: notes, pedals: pedals)
        let calibration = try calibration ?? Self.loadCalibration()
        self.calibration = calibration
        let started = ContinuousClock.now
        // After a CPU fallback the cached models are CPU-only; report and retry by what actually runs.
        var units = models?.computeUnits ?? computeUnits
        var usedFallback = false
        var result: ScoreResult
        do {
            let models = try models ?? CoreMLScoreModels(computeUnits: units)
            self.models = models
            try Task.checkCancellation()
            result = try SheetMusicPipeline.score(notes: notes, pedals: pedals, title: title, calibration: calibration,
                                                  runner: models, progress: progress)
        } catch let error as SheetMusicError where units != .cpuOnly && error.isModelFailure {
            Self.logger.warning("Sheet music failed on \(TranscriptionEngine.describe(units), privacy: .public) (\(error.localizedDescription, privacy: .public)); retrying on cpuOnly")
            try Task.checkCancellation()
            units = .cpuOnly
            usedFallback = true
            let models = try CoreMLScoreModels(computeUnits: .cpuOnly)
            self.models = models
            result = try SheetMusicPipeline.score(notes: notes, pedals: pedals, title: title, calibration: calibration,
                                                  runner: models, progress: progress)
        }
        let elapsed = ContinuousClock.now - started
        let seconds = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18
        lastTimings = Timings(computeUnits: units, seconds: seconds, usedCPUFallback: usedFallback)
        Self.logger.info("Scored: notes=\(notes.count) computeUnits=\(TranscriptionEngine.describe(units), privacy: .public) seconds=\(seconds, format: .fixed(precision: 3)) cpuFallback=\(usedFallback)")
        return result
    }
}
