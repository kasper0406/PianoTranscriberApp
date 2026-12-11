//
//  SheetMusicScorer.swift
//  PianoTranscriber
//
//  The on-device midi-to-score v0.4.3 pipeline: transcribed notes and pedals → silence trimming →
//  Model 1 beat tracker → reconciler → opening-beat prepend → BeatMetre refiner → Model 2 Pass 1 /
//  Pass 2 (with the lead shift) → coupled durations and voices, key segments, ps13 spelling,
//  augmented-unison respelling → `ScoreResult` / MusicXML.
//  Mirrors midi-to-score `score_piece_m2` as `score_midi.py` runs it (BeatMetre on, `topk_rerank = 1`,
//  `written_scale_check` off), with the input's offset semantics (`ScorerInput.offsets`).
//

import CoreML
import CryptoKit
import Foundation
import os

/// Runs the four neural networks of the scorer for one window at a time (row-major, batch dimension dropped).
protocol ScoreModelRunner: AnyObject, Sendable {
    /// Inputs `[1536, 284]`, `[1536]`, `[192, 64]`, `[192]`.
    func beatTracker(x: [Float], mask: [Float], globalX: [Float], globalMask: [Float]) throws -> BeatTrackerWindowOutputs
    /// Inputs `[1024, 96]`, `[1024]`.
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

// MARK: - Input

/// What a transcription's note offsets mean (upstream's `offset_semantics`).
enum NoteOffsets: Sendable, Hashable {
    /// Key-up times; the sustain pedal is only in the pedal intervals (audio-to-midi v0.5.0
    /// `--finger-release --emit-pedal-cc`, what midi-to-score v0.4.3 is trained for). `offset_semantics = 0.0`.
    case keyRelease
    /// Sounding lengths with the sustain pedal folded in (audio-to-midi v0.4.0, `score_midi.py
    /// --sustain-extended`). `offset_semantics = 1.0`.
    case sustainExtended

    /// The value the frame and note features carry and the duration decoder reads.
    var semantics: Double {
        switch self {
        case .keyRelease: 0.0
        case .sustainExtended: 1.0
        }
    }
}

/// The scorer's input: one performance in seconds from the start of the recording.
struct ScorerInput: Sendable {
    /// Notes with unique ids, any order (the scorer sorts them by `(onset, pitch, id)`).
    var notes: [ScorerNote]
    /// Sustain pedal (CC64) holds: on at CC64 >= 64, off below; `value` is the hold's deepest CC64 / 127
    /// (`parse_midi_pedals`), 1 for an on/off pedal.
    var pedals: [ScorerPedal]
    var offsets: NoteOffsets
}

/// Intermediate results kept for tests and diagnostics.
final class SheetMusicTrace {
    var trimOffsetSec: Double?
    var workNotes: [ScorerNote]?
    var beatTrackerFeatures: FloatMatrix?
    var emissions: BeatEmissions?
    var reconciledGrid: BeatGrid?
    /// The reconciled grid after `prepend_opening_beats_for_notes`.
    var prependedGrid: BeatGrid?
    var beatMetreFeatures: FloatMatrix?
    var beatMetre: BeatMetrePredictions?
    /// The grid Model 2 starts from (BeatMetre-refined, or the anchor grid of an ultra-short piece).
    var refinedGrid: BeatGrid?
    /// Its `grid` is the effective grid of the score (with the lead shift's beats).
    var noteRefiner: NoteRefinerPrediction?
}

enum SheetMusicPipeline {
    /// The offset semantics of a transcription's notes: the one place `NoteEnd` maps to `NoteOffsets`.
    /// Transcriptions by audio-to-midi v0.5.0 and later (stored events format 2) end their notes at the
    /// key release, with the sustain pedal in their pedal presses; those by earlier models (format 1:
    /// `v0.4.0` and the development models `phase24-80k`, `phase22-100k`, ...) are sounding lengths
    /// with the pedal folded in, and keep scoring as sustain-extended.
    static func noteOffsets(for noteEnd: NoteEnd) -> NoteOffsets {
        switch noteEnd {
        case .keyRelease: .keyRelease
        case .soundEnd: .sustainExtended
        }
    }

    /// The scorer input of a transcription, with the offset semantics its `noteEnd` says. Note ids are
    /// `n0`, `n1`, ... in the transcription's order; the app's pedal events are on/off, so their `value` is 1.
    static func input(from transcription: Transcription) -> ScorerInput {
        input(from: transcription, offsets: noteOffsets(for: transcription.noteEnd))
    }

    static func input(from transcription: Transcription, offsets: NoteOffsets) -> ScorerInput {
        let notes = transcription.notes.enumerated().map { i, n in
            ScorerNote(id: "n\(i)", onset: n.onset, offset: n.offset, pitch: n.key, velocity: n.velocity)
        }
        let pedals = transcription.pedals.map { ScorerPedal(onset: $0.onset, offset: $0.offset) }
        return ScorerInput(notes: notes, pedals: pedals, offsets: offsets)
    }

    /// Longest piece the scorer accepts. Frame features take about 150 MB per hour, so this bounds
    /// memory well above the app's 20-minute recording limit, and still scores transcriptions made
    /// when the limit was an hour.
    static let maxSeconds = 2.0 * 3600

    /// Rejects input the feature encoders cannot index safely: pitches off the 88-key piano,
    /// velocities outside MIDI range, and non-finite, negative or over-long times.
    /// A finite `offset <= onset` is allowed (see `scoredNotes`).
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

    /// The notes the scorer runs on. A key release at or before its onset sounds for 20 ms, as
    /// upstream reads key-release MIDI (`parse_performance_midi`). Sustain-extended notes are kept as
    /// they are: a zero or negative duration takes the encoders' minimum duration.
    static func scoredNotes(_ input: ScorerInput) -> [ScorerNote] {
        guard input.offsets == .keyRelease else { return input.notes }
        return input.notes.map { n in
            var out = n
            if out.offset <= out.onset { out.offset = out.onset + 0.02 }
            return out
        }
    }

    /// Runs the full pipeline. `progress` is called synchronously from the calling thread. `locks` and
    /// `keyOverrides` are user corrections in the input's time frame.
    static func score(_ input: ScorerInput, title: String, composer: String = "",
                      calibration: ScorerCalibration, runner: ScoreModelRunner, locks: [ReconcilerLock] = [],
                      keyOverrides: [KeyOverride] = [], trace: SheetMusicTrace? = nil,
                      progress: (SheetMusicProgress) -> Void = { _ in }) throws -> ScoreResult {
        let beats = try findBeats(input, calibration: calibration, runner: runner, trace: trace, progress: progress)
        return try score(beats, title: title, composer: composer, calibration: calibration, runner: runner, locks: locks,
                         keyOverrides: keyOverrides, trace: trace, progress: progress)
    }

    /// Everything before the reconciler: no correction changes it, so a correction UI keeps it
    /// and re-runs only `score(_:...)`.
    struct FoundBeats: Sendable {
        /// Sanitized, sorted and trimmed input; everything later runs in this time frame.
        var notes: [ScorerNote]
        var pedals: [ScorerPedal]
        var offsets: NoteOffsets
        var trimOffsetSec: Double
        /// 50 Hz frames of the Model 1 input.
        var frames: Int
        var emissions: BeatEmissions
    }

    /// Validation, silence trimming and Model 1 (50 Hz frame features, overlapping 30.72 s windows,
    /// stitched emissions).
    static func findBeats(_ input: ScorerInput, calibration: ScorerCalibration,
                          runner: ScoreModelRunner, trace: SheetMusicTrace? = nil,
                          progress: (SheetMusicProgress) -> Void = { _ in }) throws -> FoundBeats {
        try validate(notes: input.notes, pedals: input.pedals)
        try Task.checkCancellation()
        // Sanitize, sort and trim leading silence; everything below runs in the trimmed time frame.
        let work = SilenceTrimming.prepare(notes: scoredNotes(input), pedals: input.pedals)
        guard !work.notes.isEmpty else { throw SheetMusicError.noNotes }
        trace?.trimOffsetSec = work.trimOffsetSec
        trace?.workNotes = work.notes

        progress(.findingBeats(0))
        let x = BeatTrackerFeatures.encodePieceFrames(notes: work.notes, pedals: work.pedals,
                                                      offsetSemantics: input.offsets.semantics)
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
        return FoundBeats(notes: work.notes, pedals: work.pedals, offsets: input.offsets, trimOffsetSec: work.trimOffsetSec,
                          frames: x.rows, emissions: emissions)
    }

    /// Reconciler, opening-beat prepend, BeatMetre refiner, Model 2, voices, keys and spelling from the
    /// Model 1 emissions.
    static func score(_ beats: FoundBeats, title: String, composer: String = "", calibration: ScorerCalibration,
                      runner: ScoreModelRunner, locks: [ReconcilerLock] = [], keyOverrides: [KeyOverride] = [],
                      sectionMetre: SectionMetre? = nil,
                      trace: SheetMusicTrace? = nil, progress: (SheetMusicProgress) -> Void = { _ in }) throws -> ScoreResult {
        let work = (notes: beats.notes, pedals: beats.pedals, trimOffsetSec: beats.trimOffsetSec)
        let emissions = beats.emissions
        let horizon = Double(beats.frames) * ScorerVocab.frameHopSec
        var workLocks = locks.isEmpty ? [] : SilenceTrimming.shiftLocks(locks, deltaSec: -work.trimOffsetSec, activeHorizonSec: horizon)

        // Reconciler, beats before the first one for opening attacks it left out, then the BeatMetre
        // transformer refines bar phase, grouping and written metre.
        try Task.checkCancellation()
        progress(.placingBars)
        var grid: BeatGrid
        if let sectionMetre, !workLocks.isEmpty {
            grid = try reconcileKeepingPinnedMetresInTheirSections(
                sectionMetre, locks: &workLocks, emissions: emissions, calibration: calibration, notes: work.notes,
                trimOffsetSec: work.trimOffsetSec, horizon: horizon)
        } else {
            grid = try Reconciler.reconcile(emissions, calibration: calibration, locks: workLocks)
        }
        trace?.reconciledGrid = grid
        grid = Reconciler.prependOpeningBeats(grid, notes: work.notes, locks: workLocks)
        trace?.prependedGrid = grid
        // Locks on bar lines or metre are the user's word: keep the grid as it is (and skip the
        // BeatMetre network, whose predictions would go unused).
        let hasMetreOrPhaseLock = workLocks.contains {
            switch $0.kind {
            case .downbeat, .beat, .grouping, .writtenTS: true
            case .tempoScale: false
            }
        }
        if !hasMetreOrPhaseLock {
            let m1 = BeatMetreM1Inputs(frameCount: emissions.frames, eventProbs: emissions.eventProbs,
                                       tokenCount: emissions.tokens, groupingLogits: emissions.groupingLogits,
                                       writtenTSLogits: emissions.writtenTSLogits, tsChangeProbs: emissions.tsChangeProbs,
                                       subbeatProbs: emissions.subbeatProbs, ibiProbs: emissions.ibiProbs)
            let features = BeatMetre.extractBeatSyncFeatures(notes: work.notes, pedals: work.pedals, beatsSec: grid.beatsSec, m1: m1)
            trace?.beatMetreFeatures = features
            let bm = try BeatMetre.predict(features: features) { x, mask in
                try Task.checkCancellation()
                return try runner.beatMetre(x: x, mask: mask)
            }
            trace?.beatMetre = bm
            grid = BeatMetre.refineGrid(grid, predictions: bm, m1: m1, config: calibration.beatMetreRefiner)
        }
        if grid.beatsSec.isEmpty {
            grid = fallbackGrid(work.notes, debug: grid.debug)
        }
        trace?.refinedGrid = grid

        // Model 2: Pass 1 (onsets, staves) and Pass 2 (durations, voices) over 512-note windows. It may
        // put beats before the grid for notes ahead of its first beat (the lead shift): from here on
        // everything runs on its effective grid.
        let m2Windows = 2 * NoteRefinerFeatures.windowStarts(noteCount: work.notes.count).count
        var m2Done = 0
        func m2Step() {
            m2Done += 1
            progress(.placingNotes(Double(m2Done) / Double(m2Windows)))
        }
        progress(.placingNotes(0))
        let hasBeatOrDownbeatLock = workLocks.contains {
            switch $0.kind {
            case .beat, .downbeat: true
            case .grouping, .writtenTS, .tempoScale: false
            }
        }
        guard let m2 = try NoteRefinerDecoding.predict(
            notes: work.notes, pedals: work.pedals, grid: grid, offsetSemantics: beats.offsets.semantics,
            hasBeatOrDownbeatLock: hasBeatOrDownbeatLock,
            pass1: { x, mask in
                try Task.checkCancellation()
                defer { m2Step() }
                return try runner.noteRefinerPass1(x: x, mask: mask)
            },
            keySignature: { KeyEstimation.estimate($0) },
            // User keys over the bars nearest their times (trimmed frame) on Model 2's effective grid,
            // for Pass 2 and the spelling.
            keyOverrides: { ScoreCorrections.keySegments(keyOverrides, grid: $0, trimOffsetSec: work.trimOffsetSec) },
            pass2: { x, mask in
                try Task.checkCancellation()
                defer { m2Step() }
                return try runner.noteRefinerPass2(x: x, mask: mask)
            }) else { throw SheetMusicError.noNotes }
        trace?.noteRefiner = m2
        let effective = m2.grid
        let pinnedBars = m2.keyOverrides
        let pickupQuarters = effective.beatToQuarter(Double(effective.pickupBeats))

        try Task.checkCancellation()
        progress(.writingScore)
        // Durations and voices are already decoded (coupled) by the note refiner.
        var qnotes = m2.qnotes
        let printed = pinnedBars.isEmpty ? nil : MusicXMLWriter.PrintedMeasures(
            grid: effective, pickupQuarters: pickupQuarters, lastQuarter: qnotes.map(\.onsetQuarter).max() ?? 0)
        let key = PitchSpeller.spellWithKeySegments(&qnotes, keyFifths: m2.keyFifths, keyMode: m2.keyMode,
                                                    keyOverrides: pinnedBars, printedMeasures: printed)
        let result = withPinnedKeys(ScoreResult(
            grid: effective, keyFifths: key.openFifths, keyMode: key.openMode, notes: qnotes,
            pedalLines: PedalLines.simplify(work.pedals, grid: effective), title: title, composer: composer,
            pickupQuarters: pickupQuarters,
            keySegments: key.segments,
            tempoSegments: MusicXMLWriter.estimateTempoSegments(effective),
            metreQPBSegments: effective.metreSegments.map { ($0.startBar, $0.endBar, $0.quartersPerBeat) },
            scaleProbs: m2.pass1.scaleProbs), keyBars: pinnedBars)
        return SilenceTrimming.restoreTimestamps(result, trimOffsetSec: work.trimOffsetSec)
    }

    /// App-only additions to the user's locks that keep each pinned metre to its section (see
    /// `ScoreCorrections.sectionMetre`). Used only with corrections, so an uncorrected score is
    /// exactly the Python scorer's.
    struct SectionMetre {
        /// Downbeat locks at the edges of sections whose pins place bars.
        var edges: [ReconcilerLock]
        /// Grouping locks for the automatic sections a pinned grouping spilled into, from a grid
        /// and a way to get the grid without pinned metres (recording time).
        var spill: (_ grid: BeatGrid, _ unpinned: () -> BeatGrid?) -> [ReconcilerLock]
    }

    /// The reconciler's grid for `locks` (trimmed frame) with the section edges and the spill locks
    /// of `sectionMetre` added; `locks` gains the ones used.
    ///
    /// The reconciler may start its path at the first bar-line lock and leave out every beat before
    /// it, when the metre pinned there fits the playing badly. Edges or spill locks that do that are
    /// left out (the user's own bar starts are kept).
    private static func reconcileKeepingPinnedMetresInTheirSections(
        _ sectionMetre: SectionMetre, locks: inout [ReconcilerLock], emissions: BeatEmissions,
        calibration: ScorerCalibration, notes: [ScorerNote], trimOffsetSec: Double, horizon: Double
    ) throws -> BeatGrid {
        let firstOnset = notes.map(\.onset).min() ?? 0
        /// The grid starts at a bar-line lock well after the first note: the beats before it are gone.
        func losesOpening(_ g: BeatGrid, _ locks: [ReconcilerLock]) -> Bool {
            guard let first = g.beatsSec.first else { return false }
            return first > firstOnset + 1 && locks.contains { $0.kind == .downbeat && abs($0.timeSec - first) < 0.05 }
        }
        func shifted(_ l: [ReconcilerLock]) -> [ReconcilerLock] {
            SilenceTrimming.shiftLocks(l, deltaSec: -trimOffsetSec, activeHorizonSec: horizon)
        }
        var grid: BeatGrid?
        let edges = shifted(sectionMetre.edges)
        if !edges.isEmpty {
            do {
                let withEdges = try Reconciler.reconcile(emissions, calibration: calibration, locks: locks + edges)
                if !losesOpening(withEdges, locks + edges) {
                    grid = withEdges
                    locks += edges
                }
            } catch ReconcilerError.infeasibleLocks {}
            try Task.checkCancellation()
        }
        var reconciled = try grid ?? Reconciler.reconcile(emissions, calibration: calibration, locks: locks)
        // The grid without pinned metres, for an automatic section a pinned metre fills entirely.
        let unpinnedLocks = locks.filter {
            switch $0.kind {
            case .grouping, .writtenTS: false
            case .downbeat, .beat, .tempoScale: true
            }
        }
        let unpinned = { () -> BeatGrid? in
            (try? Reconciler.reconcile(emissions, calibration: calibration, locks: unpinnedLocks))?.shiftingTime(by: trimOffsetSec)
        }
        let spill = shifted(sectionMetre.spill(reconciled.shiftingTime(by: trimOffsetSec), unpinned))
        if !spill.isEmpty {
            try Task.checkCancellation()
            do {
                let kept = try Reconciler.reconcile(emissions, calibration: calibration, locks: locks + spill)
                if !losesOpening(kept, locks + spill) {
                    reconciled = kept
                    locks += spill
                }
            } catch ReconcilerError.infeasibleLocks {}
        }
        return reconciled
    }

    /// `result` with the keys the user pinned (`keyBars`) over all of their printed measures: the
    /// estimated key segments end at the last attack, but a pinned key also covers measures after
    /// it (a final measure of tied-over notes). Without pins `result` is unchanged.
    static func withPinnedKeys(_ result: ScoreResult, keyBars: [KeySegment]) -> ScoreResult {
        guard !keyBars.isEmpty else { return result }
        var out = result
        out.keySegments = KeyEstimation.applying(keyBars, to: result.keySegments,
                                                 throughBar: MusicXMLWriter.buildLayout(result).lastMeasure)
        out.pinnedKeys = keyBars
        return out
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

// MARK: - Memoised model outputs

/// Remembers the outputs of the BeatMetre and note refiner networks by a digest of their inputs, so
/// re-scoring after a correction runs only the windows whose inputs changed (a key correction, for
/// example, changes only the Pass 2 inputs). The networks are deterministic for a given compute
/// unit, so a remembered output is the output the network would give again.
final class MemoizingScoreModelRunner: ScoreModelRunner, @unchecked Sendable {
    let base: ScoreModelRunner
    /// Entries per network before the oldest half is dropped.
    private let capacity: Int
    private var beatMetreOutputs = Memo<BeatMetreWindowOutputs>()
    private var pass1Outputs = Memo<NoteRefinerPass1Outputs>()
    private var pass2Outputs = Memo<NoteRefinerPass2Outputs>()
    private(set) var hits = 0
    private(set) var misses = 0

    private struct Memo<Value> {
        var values: [SHA256Digest: Value] = [:]
        var order: [SHA256Digest] = []
    }

    init(_ base: ScoreModelRunner, capacity: Int = 256) {
        self.base = base
        self.capacity = capacity
    }

    private static func digest(_ x: [Float], _ mask: [Float]) -> SHA256Digest {
        var hasher = SHA256()
        x.withUnsafeBytes { hasher.update(bufferPointer: $0) }
        mask.withUnsafeBytes { hasher.update(bufferPointer: $0) }
        return hasher.finalize()
    }

    private func cached<Value>(_ memo: inout Memo<Value>, _ x: [Float], _ mask: [Float], _ run: () throws -> Value) rethrows -> Value {
        let key = Self.digest(x, mask)
        if let value = memo.values[key] {
            hits += 1
            return value
        }
        misses += 1
        let value = try run()
        memo.values[key] = value
        memo.order.append(key)
        if memo.order.count > capacity {
            for old in memo.order.prefix(capacity / 2) { memo.values[old] = nil }
            memo.order.removeFirst(capacity / 2)
        }
        return value
    }

    func beatTracker(x: [Float], mask: [Float], globalX: [Float], globalMask: [Float]) throws -> BeatTrackerWindowOutputs {
        try base.beatTracker(x: x, mask: mask, globalX: globalX, globalMask: globalMask)
    }

    func beatMetre(x: [Float], mask: [Float]) throws -> BeatMetreWindowOutputs {
        try cached(&beatMetreOutputs, x, mask) { try base.beatMetre(x: x, mask: mask) }
    }

    func noteRefinerPass1(x: [Float], mask: [Float]) throws -> NoteRefinerPass1Outputs {
        try cached(&pass1Outputs, x, mask) { try base.noteRefinerPass1(x: x, mask: mask) }
    }

    func noteRefinerPass2(x: [Float], mask: [Float]) throws -> NoteRefinerPass2Outputs {
        try cached(&pass2Outputs, x, mask) { try base.noteRefinerPass2(x: x, mask: mask) }
    }
}

// MARK: - Engine

/// A transcription scored with the user's corrections, ready to show and share.
struct ScoredSheet: Sendable {
    /// Identifies this scoring (its renditions are cached by it).
    let id = UUID()
    var result: ScoreResult
    /// The MusicXML document (byte-identical to the uncorrected writer output without corrections).
    var document: String
    var corrections: ScoreCorrections
    var sections: [ScoreSection]
    /// The estimated clefs before any pinned clef.
    var autoClefs: [Int: [MusicXMLWriter.ClefSegment]]
    var evidence: ScoreEvidence
    /// Wall-clock time of this scoring.
    var seconds: Double
    /// The result as the document draws it: rolled chords snapped to one onset (where a tap on a
    /// note lands). Its notes keep their recorded onset times.
    var drawn: ScoreResult

    init(result: ScoreResult, document: String, corrections: ScoreCorrections, sections: [ScoreSection],
         autoClefs: [Int: [MusicXMLWriter.ClefSegment]], evidence: ScoreEvidence, seconds: Double, drawn: ScoreResult? = nil) {
        self.result = result
        self.document = document
        self.corrections = corrections
        self.sections = sections
        self.autoClefs = autoClefs
        self.evidence = evidence
        self.seconds = seconds
        self.drawn = drawn ?? MusicXMLWriter.applyArpeggioDetection(result).result
    }
}

/// Runs the scorer off the main thread; loads the models once and falls back to the CPU if
/// another compute unit fails or returns non-finite values. Keeps the beat tracker's output for
/// the transcription it last scored, and the other networks' outputs by input, so re-scoring after
/// a correction only re-runs what the correction changes.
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
        /// True when the beat tracker's output was reused.
        var reusedBeats: Bool
    }

    private let computeUnits: MLComputeUnits
    private var models: MemoizingScoreModelRunner?
    private var modelUnits: MLComputeUnits?
    private var calibration: ScorerCalibration?
    /// Model 1 output for the transcription scored last (by `Transcription.id` and the offset
    /// semantics it was scored with, which the frame features carry).
    var beats: (transcription: UUID, offsets: NoteOffsets, beats: SheetMusicPipeline.FoundBeats)?
    private(set) var lastTimings: Timings?

    init(computeUnits: MLComputeUnits = SheetMusicEngine.defaultComputeUnits) {
        self.computeUnits = computeUnits
    }

    /// At least four beats, at no less than 20 beats per minute (the slowest tempo the writer marks).
    static func isUsable(_ grid: BeatGrid) -> Bool {
        let beats = grid.beatsSec
        guard beats.count >= 4 else { return false }
        let intervals = zip(beats.dropFirst(), beats).map { $0 - $1 }.sorted()
        return intervals[intervals.count / 2] <= 3.0
    }

    static func loadCalibration(bundle: Bundle = .main) throws -> ScorerCalibration {
        guard let url = bundle.url(forResource: "MidiToScoreRuntimeConfig", withExtension: "json") else {
            throw SheetMusicError.configurationMissing
        }
        return try ScorerCalibration.load(from: url)
    }

    /// Scores `transcription` and writes the MusicXML document, all off the main actor.
    func musicXML(for transcription: Transcription, noteOffsets: NoteOffsets, title: String,
                  progress: @escaping @Sendable (SheetMusicProgress) -> Void) async throws -> String {
        try await sheet(for: transcription, noteOffsets: noteOffsets, title: title, progress: progress).document
    }

    /// Scores `transcription`, whose note offsets mean `noteOffsets`
    /// (`SheetMusicPipeline.noteOffsets(for:)`), with `corrections` applied and writes the document.
    func sheet(for transcription: Transcription, noteOffsets: NoteOffsets, title: String,
               corrections: ScoreCorrections = ScoreCorrections(),
               progress: @escaping @Sendable (SheetMusicProgress) -> Void) async throws -> ScoredSheet {
        // A request cancelled while queued behind another should not load models or encode features.
        try Task.checkCancellation()
        let input = SheetMusicPipeline.input(from: transcription, offsets: noteOffsets)
        let notes = input.notes
        try SheetMusicPipeline.validate(notes: notes, pedals: input.pedals)
        let calibration = try calibration ?? Self.loadCalibration()
        self.calibration = calibration
        let started = ContinuousClock.now
        // After a CPU fallback the cached models are CPU-only; report and retry by what actually runs.
        var units = modelUnits ?? computeUnits
        var usedFallback = false
        func isCached(_ cached: (transcription: UUID, offsets: NoteOffsets, beats: SheetMusicPipeline.FoundBeats)?) -> Bool {
            cached?.transcription == transcription.id && cached?.offsets == noteOffsets
        }
        let reusedBeats = isCached(beats)
        let locks = corrections.locks()
        let keyOverrides = corrections.keyOverrides()

        func run(_ models: MemoizingScoreModelRunner) throws -> (SheetMusicPipeline.FoundBeats, ScoreResult) {
            let found: SheetMusicPipeline.FoundBeats
            if let cached = beats, isCached(cached) {
                found = cached.beats
            } else {
                found = try SheetMusicPipeline.findBeats(input, calibration: calibration, runner: models, progress: progress)
                beats = (transcription.id, noteOffsets, found)
            }
            let result = try SheetMusicPipeline.score(found, title: title, calibration: calibration, runner: models,
                                                      locks: locks, keyOverrides: keyOverrides,
                                                      sectionMetre: corrections.sectionMetre, progress: progress)
            return (found, result)
        }

        var output: (SheetMusicPipeline.FoundBeats, ScoreResult)
        do {
            let models = try models ?? MemoizingScoreModelRunner(CoreMLScoreModels(computeUnits: units))
            self.models = models
            modelUnits = units
            try Task.checkCancellation()
            output = try run(models)
        } catch let error as SheetMusicError where units != .cpuOnly && error.isModelFailure {
            Self.logger.warning("Sheet music failed on \(TranscriptionEngine.describe(units), privacy: .public) (\(error.localizedDescription, privacy: .public)); retrying on cpuOnly")
            try Task.checkCancellation()
            units = .cpuOnly
            usedFallback = true
            let models = MemoizingScoreModelRunner(try CoreMLScoreModels(computeUnits: .cpuOnly))
            self.models = models
            modelUnits = .cpuOnly
            beats = nil
            output = try run(models)
        }
        let (found, result) = output
        try Task.checkCancellation()
        // Locks can leave the reconciler a grid with almost no beats (a beat scale the tempo
        // range can't take): that doesn't fit the beats either.
        if !locks.isEmpty && !Self.isUsable(result.grid) {
            throw ReconcilerError.infeasibleLocks
        }
        // Rolled chords are found and the printed records built once: for the automatic clefs, the
        // bars the sections cover (as drawn) and the document.
        let printed = MusicXMLWriter.printedRecords(result)
        let autoClefs = MusicXMLWriter.estimateClefSegments(layout: printed.layout, records: printed.records)
        let drawn = printed.result
        let sections = ScoreSection.derive(result: result, corrections: corrections, autoClefs: autoClefs, drawn: drawn)
        let document = try MusicXMLWriter.document(printed: printed,
                                                   clefSegments: corrections.clefSegments(sections: sections, autoClefs: autoClefs))
        let evidence = ScoreEvidence(
            writtenTSProbs: BeatMetre.softmax(found.emissions.writtenTSLogits, cols: ScorerVocab.numWrittenTS),
            tokens: found.emissions.tokens, trimOffsetSec: found.trimOffsetSec, notes: notes)

        let elapsed = ContinuousClock.now - started
        let seconds = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18
        lastTimings = Timings(computeUnits: units, seconds: seconds, usedCPUFallback: usedFallback, reusedBeats: reusedBeats)
        Self.logger.notice("Scored: notes=\(notes.count) computeUnits=\(TranscriptionEngine.describe(units), privacy: .public) seconds=\(seconds, format: .fixed(precision: 3)) cpuFallback=\(usedFallback) reusedBeats=\(reusedBeats) locks=\(locks.count) keys=\(keyOverrides.count) memoHits=\(self.models?.hits ?? 0) memoMisses=\(self.models?.misses ?? 0)")
        return ScoredSheet(result: result, document: document, corrections: corrections, sections: sections,
                           autoClefs: autoClefs, evidence: evidence, seconds: seconds, drawn: drawn)
    }
}
