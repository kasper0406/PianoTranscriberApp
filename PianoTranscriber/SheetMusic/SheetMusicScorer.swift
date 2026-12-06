//
//  SheetMusicScorer.swift
//  PianoTranscriber
//
//  The on-device midi-to-score v0.1.0 pipeline: transcribed notes and pedals → silence trimming →
//  Model 1 beat tracker → reconciler → BeatMetre refiner → Model 2 Pass 1 / Pass 2 → voices, key
//  segments, spelling → `ScoreResult` / MusicXML. Mirrors midi-to-score `score_piece_m2` as
//  `score_midi.py --sustain-extended` runs it (`offset_semantics = 1.0`, BeatMetre on, `topk_rerank = 1`).
//

import CoreML
import Foundation
import os

/// Runs the four neural networks of the scorer for one window at a time (row-major, batch dimension dropped).
protocol ScoreModelRunner: AnyObject, Sendable {
    /// Inputs `[1536, 272]`, `[1536]`, `[192, 64]`, `[192]`.
    func beatTracker(x: [Float], mask: [Float], globalX: [Float], globalMask: [Float]) throws -> BeatTrackerWindowOutputs
    /// Inputs `[1024, 48]`, `[1024]`.
    func beatMetre(x: [Float], mask: [Float]) throws -> BeatMetreWindowOutputs
    /// Inputs `[512, 64]`, `[512]`.
    func noteRefinerPass1(x: [Float], mask: [Float]) throws -> NoteRefinerPass1Outputs
    /// Inputs `[512, 84]`, `[512]`.
    func noteRefinerPass2(x: [Float], mask: [Float]) throws -> NoteRefinerPass2Outputs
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
    var trimOffsetSec: Double?
    var workNotes: [ScorerNote]?
    var beatTrackerFeatures: FloatMatrix?
    var emissions: BeatEmissions?
    var reconciledGrid: BeatGrid?
    var beatMetre: BeatMetrePredictions?
    var refinedGrid: BeatGrid?
    var noteRefiner: NoteRefinerPrediction?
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

    /// Runs the full pipeline. `progress` is called synchronously from the calling thread. `locks` are
    /// user corrections in the input's time frame (none yet; kept for a correction UI).
    static func score(notes: [ScorerNote], pedals: [ScorerPedal], title: String, composer: String = "",
                      calibration: ScorerCalibration, runner: ScoreModelRunner, locks: [ReconcilerLock] = [],
                      trace: SheetMusicTrace? = nil,
                      progress: (SheetMusicProgress) -> Void = { _ in }) throws -> ScoreResult {
        try validate(notes: notes, pedals: pedals)
        try Task.checkCancellation()
        // Sanitize, sort and trim leading silence; everything below runs in the trimmed time frame.
        let work = SilenceTrimming.prepare(notes: notes, pedals: pedals)
        guard !work.notes.isEmpty else { throw SheetMusicError.noNotes }
        trace?.trimOffsetSec = work.trimOffsetSec
        trace?.workNotes = work.notes

        // Model 1: 50 Hz frame features → overlapping 30.72 s windows → stitched emissions.
        progress(.findingBeats(0))
        let x = BeatTrackerFeatures.encodePieceFrames(notes: work.notes, pedals: work.pedals, offsetSemantics: offsetSemantics)
        try Task.checkCancellation()
        let workLocks = locks.isEmpty ? [] : SilenceTrimming.shiftLocks(
            locks, deltaSec: -work.trimOffsetSec, activeHorizonSec: Double(x.rows) * ScorerVocab.frameHopSec)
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

        // Reconciler, then the BeatMetre transformer refines bar phase, grouping and written metre.
        try Task.checkCancellation()
        progress(.placingBars)
        var grid = try Reconciler.reconcile(emissions, calibration: calibration, locks: workLocks)
        trace?.reconciledGrid = grid
        let m1 = BeatMetreM1Inputs(frameCount: emissions.frames, eventProbs: emissions.eventProbs,
                                   tokenCount: emissions.tokens, groupingLogits: emissions.groupingLogits,
                                   writtenTSLogits: emissions.writtenTSLogits)
        let bm = try BeatMetre.predict(notes: work.notes, pedals: work.pedals, beatsSec: grid.beatsSec, m1: m1) { x, mask in
            try Task.checkCancellation()
            return try runner.beatMetre(x: x, mask: mask)
        }
        trace?.beatMetre = bm
        // Locks on bar lines or metre are the user's word: keep the reconciled grid as it is.
        let hasMetreOrPhaseLock = workLocks.contains {
            switch $0.kind {
            case .downbeat, .beat, .grouping, .writtenTS: true
            case .tempoScale: false
            }
        }
        if !hasMetreOrPhaseLock {
            grid = BeatMetre.refineGrid(grid, predictions: bm, m1: m1)
        }
        if grid.beatsSec.isEmpty {
            grid = fallbackGrid(work.notes, debug: grid.debug)
        }
        trace?.refinedGrid = grid

        // Model 2: Pass 1 (onsets, staves) and Pass 2 (durations, voices, spelling) over 512-note windows.
        let m2Windows = 2 * NoteRefinerFeatures.windowStarts(noteCount: work.notes.count).count
        var m2Done = 0
        func m2Step() {
            m2Done += 1
            progress(.placingNotes(Double(m2Done) / Double(m2Windows)))
        }
        progress(.placingNotes(0))
        guard let m2 = try NoteRefinerDecoding.predict(
            notes: work.notes, pedals: work.pedals, grid: grid, offsetSemantics: offsetSemantics,
            pass1: { x, mask in
                try Task.checkCancellation()
                defer { m2Step() }
                return try runner.noteRefinerPass1(x: x, mask: mask)
            },
            keySignature: { KeyEstimation.estimate($0) },
            pass2: { x, mask in
                try Task.checkCancellation()
                defer { m2Step() }
                return try runner.noteRefinerPass2(x: x, mask: mask)
            }) else { throw SheetMusicError.noNotes }
        trace?.noteRefiner = m2

        try Task.checkCancellation()
        progress(.writingScore)
        var qnotes = m2.qnotes
        VoiceDecoding.assignVoicesStructured(&qnotes, edgeSum: m2.pass2.edgeSum, edgeWeight: m2.pass2.edgeWeight,
                                             vSpec: m2.pass2.voiceSpec)
        let key = PitchSpeller.spellWithKeySegments(&qnotes, stitchedSpellingLogits: m2.pass2.spellingLogits,
                                                    keyFifths: m2.keyFifths, keyMode: m2.keyMode)
        let result = ScoreResult(
            grid: grid, keyFifths: key.openFifths, keyMode: key.openMode, notes: qnotes,
            pedalLines: PedalLines.simplify(work.pedals, grid: grid), title: title, composer: composer,
            pickupQuarters: grid.beatToQuarter(Double(grid.pickupBeats)),
            keySegments: key.segments,
            tempoSegments: MusicXMLWriter.estimateTempoSegments(grid),
            metreQPBSegments: grid.metreSegments.map { ($0.startBar, $0.endBar, $0.quartersPerBeat) },
            scaleProbs: m2.pass1.scaleProbs)
        return SilenceTrimming.restoreTimestamps(result, trimOffsetSec: work.trimOffsetSec)
    }

    /// `score_piece_m2`'s anchor grid for an ultra-short piece the reconciler finds no beats in:
    /// beats every 0.5 s from the first onset, a bar every 4 beats.
    static func fallbackGrid(_ notes: [ScorerNote], debug: [String: Double]) -> BeatGrid {
        let t0 = notes[0].onset
        let t1 = pyMax(t0 + 0.5, notes.map(\.offset).max()!)
        // np.arange(t0, t1 + 0.5, 0.5): length ceil((stop - start) / step); numpy fills from the first
        // two values, so the step is (t0 + 0.5) - t0.
        let count = max(0, Int((((t1 + 0.5) - t0) / 0.5).rounded(.up)))
        let step = (t0 + 0.5) - t0
        var beats = (0..<count).map { $0 == 1 ? t0 + 0.5 : t0 + Double($0) * step }
        if beats.count < 2 { beats = [t0, t0 + 0.5] }
        let downbeats = Array(stride(from: 0, to: beats.count, by: 4))
        var grid = BeatGrid(beatsSec: beats, downbeatIndices: downbeats,
                            metreSegments: [MetreSegment(startBar: 0, endBar: max(1, downbeats.count), pulseGroupingID: 2,
                                                         writtenTSID: 0, quartersPerBeat: 1)],
                            pickupBeats: 0, tempoBPMMedian: 120, beatConfidences: Array(repeating: 1, count: beats.count))
        grid.debug = debug
        return grid
    }
}

// MARK: - Core ML

/// The bundled Core ML models (`MidiToScore_BeatTracker`, `MidiToScore_BeatMetre`,
/// `MidiToScore_NoteRefinerPass1`, `MidiToScore_NoteRefinerPass2`; FP16 weights, float32 I/O).
/// Predictions are serialised by the owning actor.
final class CoreMLScoreModels: ScoreModelRunner, @unchecked Sendable {
    static let modelNames = ["MidiToScore_BeatTracker", "MidiToScore_BeatMetre",
                             "MidiToScore_NoteRefinerPass1", "MidiToScore_NoteRefinerPass2"]
    private let beatTrackerModel: MLModel
    private let beatMetreModel: MLModel
    private let pass1Model: MLModel
    private let pass2Model: MLModel
    let computeUnits: MLComputeUnits

    static func bundledURL(_ name: String, bundle: Bundle = .main) -> URL? {
        bundle.url(forResource: name, withExtension: "mlmodelc")
    }

    init(computeUnits: MLComputeUnits, bundle: Bundle = .main) throws {
        let urls = Self.modelNames.compactMap { Self.bundledURL($0, bundle: bundle) }
        guard urls.count == Self.modelNames.count else { throw SheetMusicError.modelNotFound }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits
        do {
            beatTrackerModel = try MLModel(contentsOf: urls[0], configuration: configuration)
            beatMetreModel = try MLModel(contentsOf: urls[1], configuration: configuration)
            pass1Model = try MLModel(contentsOf: urls[2], configuration: configuration)
            pass2Model = try MLModel(contentsOf: urls[3], configuration: configuration)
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
                subbeatLogits: try Self.read(out, "subbeat_logits", rows: w, cols: nil),
                subframe: try Self.read(out, "subframe", rows: w, cols: nil),
                tsChangeLogits: try Self.read(out, "ts_change_logits", rows: t, cols: nil),
                writtenTSLogits: try Self.read(out, "written_ts_logits", rows: t, cols: ScorerVocab.numWrittenTS))
        }
    }

    func beatMetre(x: [Float], mask: [Float]) throws -> BeatMetreWindowOutputs {
        let n = ScorerVocab.bmMaxBeats
        return try autoreleasepool {
            let out = try Self.predict(beatMetreModel, [
                "x_beats": try Self.multiArray(x, shape: [1, n, ScorerVocab.bmFeatureDim]),
                "valid_mask": try Self.multiArray(mask, shape: [1, n]),
            ])
            return BeatMetreWindowOutputs(
                downbeatLogits: try Self.read(out, "downbeat_logits", rows: n, cols: nil),
                groupingLogits: try Self.read(out, "grouping_logits", rows: n, cols: ScorerVocab.numPulseGroupings),
                writtenTSLogits: try Self.read(out, "written_ts_logits", rows: n, cols: ScorerVocab.numWrittenTS),
                octaveLogits: try Self.read(out, "octave_logits", rows: n, cols: 3))
        }
    }

    func noteRefinerPass1(x: [Float], mask: [Float]) throws -> NoteRefinerPass1Outputs {
        let n = ScorerVocab.m2WindowNotes
        return try autoreleasepool {
            let out = try Self.predict(pass1Model, [
                "x": try Self.multiArray(x, shape: [1, n, ScorerVocab.m2Pass1Dim]),
                "valid_mask": try Self.multiArray(mask, shape: [1, n]),
            ])
            return NoteRefinerPass1Outputs(
                onsetLogits: try Self.read(out, "onset_logits", rows: n, cols: ScorerVocab.numOnsetClasses),
                scaleLogits: try Self.read(out, "scale_logits", rows: 3, cols: nil),
                staffLogits: try Self.read(out, "staff_logits", rows: n, cols: 2))
        }
    }

    func noteRefinerPass2(x: [Float], mask: [Float]) throws -> NoteRefinerPass2Outputs {
        let n = ScorerVocab.m2WindowNotes
        return try autoreleasepool {
            let out = try Self.predict(pass2Model, [
                "x": try Self.multiArray(x, shape: [1, n, ScorerVocab.m2Pass2Dim]),
                "valid_mask": try Self.multiArray(mask, shape: [1, n]),
            ])
            return NoteRefinerPass2Outputs(
                durationLogQ: try Self.read(out, "duration_log_q", rows: n, cols: nil),
                durationLogits: try Self.read(out, "duration_logits", rows: n, cols: ScorerVocab.numDurationClasses),
                spellingLogits: try Self.read(out, "spelling_logits", rows: n, cols: ScorerVocab.numSpellingSteps),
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
