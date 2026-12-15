//
//  SheetMusicEngine.swift
//  PianoTranscriber
//
//  Scores a transcription with midi-to-score's engine (`ScoreEngine.swift`): the app's notes and
//  corrections in, a `ScoredSheet` out. The engine does the scoring; this file prepares its input
//  the way upstream's MIDI reader does, keeps the engine and the networks loaded, falls back to the
//  CPU when another compute unit fails, and reads what the app shows from the engine's result.
//

import CoreML
import Foundation
import os

enum SheetMusicError: LocalizedError, Equatable {
    case noNotes
    case modelNotFound
    case incompatibleModel(String)
    case predictionFailed(String)
    case configurationMissing
    case invalidInput(String)
    /// The engine failed (its status and message).
    case engine(String)
    /// The corrections leave the engine no usable bars.
    case infeasibleCorrections

    var errorDescription: String? {
        switch self {
        case .noNotes: "This transcription has no notes to write as sheet music."
        case .invalidInput(let detail): "This transcription can't be written as sheet music (\(detail))."
        case .modelNotFound: "The sheet music models are missing from the app."
        case .incompatibleModel(let detail): "The sheet music models could not be used (\(detail))."
        case .predictionFailed(let detail): "The sheet music models failed (\(detail))."
        case .configurationMissing: "The sheet music configuration is missing from the app."
        case .engine(let detail): "The sheet music could not be written (\(detail))."
        case .infeasibleCorrections: "These corrections don't fit the beats."
        }
    }

    /// Failures a different compute unit might avoid.
    var isModelFailure: Bool {
        switch self {
        case .incompatibleModel, .predictionFailed: true
        case .noNotes, .modelNotFound, .configurationMissing, .invalidInput, .engine, .infeasibleCorrections: false
        }
    }
}

/// How far scoring got, by the network the engine asked for last.
enum SheetMusicProgress: Equatable, Sendable {
    case findingBeats
    case placingBars
    case placingNotes
    case writingScore

    var fraction: Double {
        switch self {
        case .findingBeats: 0.1
        case .placingBars: 0.45
        case .placingNotes: 0.7
        case .writingScore: 0.95
        }
    }

    init(_ model: ScoreModelKind) {
        switch model {
        case .beatTracker: self = .findingBeats
        case .beatMetre: self = .placingBars
        case .noteRefinerPass1, .noteRefinerPass2: self = .placingNotes
        }
    }
}

/// What a transcription's note offsets mean (upstream's `offset_semantics`).
enum NoteOffsets: Sendable, Hashable {
    /// Key-up times; the sustain pedal is only in the pedal intervals (audio-to-midi v0.5.0).
    /// `offset_semantics = 0.0`.
    case keyRelease
    /// Sounding lengths with the sustain pedal folded in (audio-to-midi v0.4.0, upstream's
    /// `--sustain-extended`). `offset_semantics = 1.0`.
    case sustainExtended

    var semantics: Double {
        switch self {
        case .keyRelease: 0.0
        case .sustainExtended: 1.0
        }
    }
}

enum SheetMusicPipeline {
    /// The offset semantics of a transcription's notes: the one place `NoteEnd` maps to `NoteOffsets`.
    /// Transcriptions by audio-to-midi v0.5.0 and later (stored events format 2) end their notes at the
    /// key release, with the sustain pedal in their pedal presses; those by earlier models (format 1)
    /// are sounding lengths with the pedal folded in, and keep scoring as sustain-extended.
    static func noteOffsets(for noteEnd: NoteEnd) -> NoteOffsets {
        switch noteEnd {
        case .keyRelease: .keyRelease
        case .soundEnd: .sustainExtended
        }
    }

    /// Longest piece the app scores, as before the engine: well above the app's 20-minute recording
    /// and import limit, and transcriptions made when the limit was an hour.
    static let maxSeconds = 2.0 * 3600

    /// The engine's input for a transcription, as upstream reads a performance MIDI file
    /// (`parse_performance_midi`): a note whose end is not after its start sounds for 20 ms, and
    /// velocities are clamped to 1...127. Note ids are `n0`, `n1`, ... in the transcription's order;
    /// the app's pedal events are on/off, so their value is 1. Rejects what the engine can't take.
    static func input(from transcription: Transcription) throws -> (notes: [EngineNote], pedals: [EnginePedal]) {
        guard !transcription.notes.isEmpty else { throw SheetMusicError.noNotes }
        func validTime(_ t: Double) -> Bool { t.isFinite && t >= 0 && t <= maxSeconds }
        func timeError(_ a: Double, _ b: Double) -> SheetMusicError {
            .invalidInput(a.isFinite && b.isFinite && max(a, b) > maxSeconds ? "it is longer than two hours" : "an event has an invalid time")
        }
        var notes: [EngineNote] = []
        notes.reserveCapacity(transcription.notes.count)
        for (i, n) in transcription.notes.enumerated() {
            guard (pianoLowestMidiKey...(pianoLowestMidiKey + 87)).contains(n.key) else {
                throw SheetMusicError.invalidInput("a note is outside the piano range")
            }
            guard validTime(n.onset), validTime(n.offset) else { throw timeError(n.onset, n.offset) }
            notes.append(EngineNote(id: "n\(i)", onset: n.onset, offset: n.offset > n.onset ? n.offset : n.onset + 0.02,
                                    pitch: n.key, velocity: min(127, max(1, n.velocity))))
        }
        var pedals: [EnginePedal] = []
        for p in transcription.pedals {
            guard validTime(p.onset), validTime(p.offset) else { throw timeError(p.onset, p.offset) }
            pedals.append(EnginePedal(onset: p.onset, offset: p.offset))
        }
        return (notes, pedals)
    }
}

// MARK: - Scored sheet

/// A transcription scored with the user's corrections: the engine's result (which writes the
/// renditions), what the app reads from it, and the sheet as Adjust shows it.
struct ScoredSheet: Sendable {
    /// Identifies this scoring (its renditions are cached by it).
    let id = UUID()
    let result: EngineResult
    let score: EngineScore
    /// The title it was scored for.
    var title: String
    /// Every note, repeats written out, no composer: the sheet Adjust shows, whose bars the
    /// corrections are made in.
    var document: String
    /// The measures of `document` on the recording's time axis.
    var bars: ScoreBars
    var corrections: ScoreCorrections
    var sections: [ScoreSection]
    /// Corrections sent to the engine that it did not apply (its returned grid lacks them).
    var unappliedCorrections: Int
    /// Wall-clock time of this scoring.
    var seconds: Double

    /// Recording seconds of each bar line of `document`'s full bars: bar 0 is measure 1.
    var barLines: [Double] { bars.bars.filter { !$0.isPickup }.map(\.start) }

    /// The `document`'s engraving options.
    static func adjustEngraving(title: String) -> EngineResult.Engraving {
        EngineResult.Engraving(simplify: nil, title: title, composer: "", foldRepeats: false)
    }
}

// MARK: - Engine

/// Runs the engine off the main thread; loads it and the networks once and falls back to the CPU
/// if another compute unit fails or returns non-finite values. Remembers network outputs by input,
/// so re-scoring after a correction only re-runs what the correction changes.
actor SheetMusicEngine {
    static let shared = SheetMusicEngine()

    private static let logger = Logger(
        subsystem: Bundle.main.bundleIdentifier ?? "PianoTranscriber", category: "SheetMusic")

    /// Whether an engine error message is upstream's rejection of the locks it was given.
    static func isLockRejection(_ message: String) -> Bool {
        message.localizedCaseInsensitiveContains("infeasible") || message.localizedCaseInsensitiveContains("failed user lock verification")
    }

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

    /// The bundled runtime configuration (`runtime_config.json` of the model export).
    static func configURL(bundle: Bundle = .main) -> URL? {
        bundle.url(forResource: "MidiToScoreRuntimeConfig", withExtension: "json")
    }

    struct Timings: Sendable, Equatable {
        var computeUnits: MLComputeUnits
        var seconds: Double
        var usedCPUFallback: Bool
    }

    private let computeUnits: MLComputeUnits
    private let makeRunner: @Sendable (MLComputeUnits) throws -> ScoreModelRunner
    private var core: ScoreEngineCore?
    private var models: MemoizingScoreModelRunner?
    private var modelUnits: MLComputeUnits?
    private(set) var lastTimings: Timings?

    /// `makeRunner` makes the networks for a compute unit (tests replay recorded outputs).
    init(computeUnits: MLComputeUnits = SheetMusicEngine.defaultComputeUnits,
         makeRunner: (@Sendable (MLComputeUnits) throws -> ScoreModelRunner)? = nil) {
        self.computeUnits = computeUnits
        self.makeRunner = makeRunner ?? { try CoreMLScoreModels(computeUnits: $0) }
    }

    private func engineCore() throws -> ScoreEngineCore {
        if let core { return core }
        guard let url = Self.configURL(), let json = try? String(contentsOf: url, encoding: .utf8) else {
            throw SheetMusicError.configurationMissing
        }
        do {
            let core = try ScoreEngineCore(configJSON: json)
            self.core = core
            return core
        } catch let error as ScoreEngineError {
            throw SheetMusicError.engine(error.description)
        }
    }

    /// Scores `transcription`, whose note offsets mean `noteOffsets`, with `corrections` applied and
    /// writes the sheet Adjust shows.
    func sheet(for transcription: Transcription, noteOffsets: NoteOffsets, title: String,
               corrections: ScoreCorrections = ScoreCorrections(),
               progress: @escaping @Sendable (SheetMusicProgress) -> Void = { _ in }) async throws -> ScoredSheet {
        // A request cancelled while queued behind another should not load models or run the engine.
        try Task.checkCancellation()
        let input = try SheetMusicPipeline.input(from: transcription)
        let core = try engineCore()
        let started = ContinuousClock.now
        let locks = corrections.engineLocks()
        let options = EngineOptions(offsetSemantics: noteOffsets.semantics, title: title)
        var units = modelUnits ?? computeUnits
        var usedFallback = false

        func run(_ runner: ScoreModelRunner) throws -> EngineResult {
            do {
                return try core.score(notes: input.notes, pedals: input.pedals, locks: locks, options: options, runner: runner) {
                    progress(SheetMusicProgress($0))
                }
            } catch let error as ScoreEngineError {
                // Upstream reports locks no beat grid satisfies as an invalid argument whose message
                // says so (it has no status of its own for them): "Infeasible user override locks"
                // from its reconciler, or "… beatgrid failed user lock verification." from its
                // session (`crates/score-engine/src/session.rs`).
                if !locks.isEmpty, error.isInvalidInput, Self.isLockRejection(error.message) {
                    throw SheetMusicError.infeasibleCorrections
                }
                throw SheetMusicError.engine(error.description)
            }
        }

        var result: EngineResult
        do {
            let models = try models ?? MemoizingScoreModelRunner(makeRunner(units))
            self.models = models
            modelUnits = units
            result = try run(models)
        } catch let error as SheetMusicError where units != .cpuOnly && error.isModelFailure {
            Self.logger.warning("Sheet music failed on \(TranscriptionEngine.describe(units), privacy: .public) (\(error.localizedDescription, privacy: .public)); retrying on cpuOnly")
            try Task.checkCancellation()
            units = .cpuOnly
            usedFallback = true
            let models = MemoizingScoreModelRunner(try makeRunner(.cpuOnly))
            self.models = models
            modelUnits = .cpuOnly
            result = try run(models)
        }
        try Task.checkCancellation()
        progress(.writingScore)
        let score: EngineScore
        do {
            score = try EngineScore.decode(result.scoreJSON)
        } catch {
            throw SheetMusicError.engine("unreadable score: \(error.localizedDescription)")
        }
        guard score.hasScore, score.score != nil else { throw SheetMusicError.noNotes }
        let document: String
        do {
            document = try result.reEngrave(ScoredSheet.adjustEngraving(title: title))
        } catch let error as ScoreEngineError {
            throw SheetMusicError.engine(error.description)
        }
        let bars = ScoreBars(score: score, document: document)
        let sections = ScoreSection.derive(score: score, bars: bars, corrections: corrections)
        let applied = score.score?.beatGrid.locks?.count ?? 0
        // Locks the engine dropped, and pins that could not be sent as locks.
        let unapplied = max(0, locks.count - applied) + corrections.unsentPinCount

        let elapsed = ContinuousClock.now - started
        let seconds = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18
        lastTimings = Timings(computeUnits: units, seconds: seconds, usedCPUFallback: usedFallback)
        Self.logger.notice("Scored: notes=\(input.notes.count) computeUnits=\(TranscriptionEngine.describe(units), privacy: .public) seconds=\(seconds, format: .fixed(precision: 3)) cpuFallback=\(usedFallback) locks=\(locks.count) unapplied=\(unapplied) memoHits=\(self.models?.hits ?? 0) memoMisses=\(self.models?.misses ?? 0)")
        return ScoredSheet(result: result, score: score, title: title, document: document, bars: bars, corrections: corrections,
                           sections: sections, unappliedCorrections: unapplied, seconds: seconds)
    }
}
