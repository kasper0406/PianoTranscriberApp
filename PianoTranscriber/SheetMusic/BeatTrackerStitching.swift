//
//  BeatTrackerStitching.swift
//  PianoTranscriber
//
//  Hann-window stitching of Model 1 window outputs onto the piece timeline and calibration,
//  ported from midi-to-score v0.4.1 `predict_piece_model1` (`scorer/m2/train_model1.py`; unchanged
//  since v0.1.0), and the scorer's runtime configuration (`runtime_config.json`).
//

import Foundation

/// Raw outputs of one Model 1 window (the Core ML model's output heads, batch dimension dropped).
struct BeatTrackerWindowOutputs: Sendable {
    /// `[1536, 3]` no-event / beat / downbeat logits.
    var eventLogits: [Float]
    /// `[768, 10]` pulse-grouping logits (25 Hz tokens).
    var groupingLogits: [Float]
    /// `[1536, 49]` incoming inter-beat-interval logits.
    var ibiLogits: [Float]
    /// `[1536, 2]` beat phase (sin, cos).
    var phaseSC: [Float]
    /// `[1536]` sub-beat onset logits.
    var subbeatLogits: [Float]
    /// `[1536]` sub-frame beat offset.
    var subframe: [Float]
    /// `[768]` metre-change logits.
    var tsChangeLogits: [Float]
    /// `[768, 18]` written time-signature logits.
    var writtenTSLogits: [Float]
}

/// Model 1 emissions over the whole piece (50 Hz frames, 25 Hz tokens), input to the reconciler.
struct BeatEmissions: Sendable {
    var frames: Int
    var tokens: Int
    var eventLogits: [Float]      // frames × 3 (calibrated)
    var eventProbs: [Float]       // frames × 3
    var ibiProbs: [Float]         // frames × 49
    var phaseSC: [Float]          // frames × 2
    var subframe: [Float]         // frames
    var subbeatProbs: [Float]     // frames
    var groupingLogits: [Float]   // tokens × 10
    var writtenTSLogits: [Float]  // tokens × 18
    var tsChangeProbs: [Float]    // tokens
}

/// The scorer's runtime configuration: upstream's `stablehlo/runtime_config.json` (schema 1.0, written by
/// `export_nnx.build_runtime_config`), bundled verbatim. Holds the Model 1 event calibration, the
/// calibrated `ReconcilerConfig` and the BeatMetre refiner tunables. Every key the app reads is
/// required (a bundled resource with a missing key is a packaging error, not something to default),
/// and the file must be for midi-to-score v0.4.0 (the weights v0.4.1 ships) with network shapes matching `ScorerVocab`.
struct ScorerCalibration: Sendable, Decodable {
    /// `ReconcilerConfig` (`model1.reconciler_config`), all 25 fields.
    struct Reconciler: Sendable, Decodable, Equatable {
        var max_candidates_per_5min: Int
        var candidate_block_size: Int
        var beam_width: Int
        var ibi_weight: Double
        var grouping_weight: Double
        var huber_weight: Double
        var huber_delta_bins: Double
        var fermata_cost: Double
        var metre_change_cost: Double
        var written_ts_change_cost: Double
        var event_logodds_scale: Double
        var downbeat_bonus: Double
        var phase_weight: Double
        var phase_resync_cost: Double
        var tempo_band_min_bin: Int
        var tempo_band_max_bin: Int
        var global_phase_align: Bool
        var max_ibi_delta_bins: Int
        var rubato_extra_cost: Double
        var subbeat_weight: Double
        var duration_normalize: Bool
        var missed_beat_weight: Double
        var anchor_tempo: Bool
        var anchor_max_drift_bins: Int
        var anchor_barline_drift_bins: Int
    }

    static let schemaVersion = "1.0"
    static let modelVersion = "v0.4.0"

    /// `event_calib.event_temp`: Model 1 event logits are divided by it (when not 1).
    var event_temp: Double
    /// `event_calib.event_bias`: added to the (no-event, beat, downbeat) logits; empty means none.
    var event_bias: [Double]
    var reconciler: Reconciler
    var beatMetreRefiner: BeatMetreRefinerConfig

    init(event_temp: Double, event_bias: [Double], reconciler: Reconciler, beatMetreRefiner: BeatMetreRefinerConfig) {
        self.event_temp = event_temp
        self.event_bias = event_bias
        self.reconciler = reconciler
        self.beatMetreRefiner = beatMetreRefiner
    }

    static func load(from url: URL) throws -> ScorerCalibration {
        try JSONDecoder().decode(ScorerCalibration.self, from: Data(contentsOf: url))
    }

    private enum CodingKeys: String, CodingKey {
        case schema_version, model_version, model1, beat_metre_refiner, models
    }
    private enum Model1Keys: String, CodingKey {
        case event_calib, prior_logit_offsets, reconciler_config
    }
    private struct EventCalib: Decodable {
        var event_temp: Double
        var event_bias: [Double]
    }
    private struct AnyKey: CodingKey {
        var stringValue: String
        var intValue: Int? { nil }
        init(stringValue: String) { self.stringValue = stringValue }
        init?(intValue: Int) { nil }
    }
    /// The `models` entries whose shapes the app's Core ML models and feature encoders assume.
    private struct Models: Decodable {
        struct Model1: Decodable {
            var x_shape: [Int]
            var mask_shape: [Int]
            var x_global_shape: [Int]?
            var global_mask_shape: [Int]?
            var frame_rate_hz: Double
            var frame_hop_sec: Double
            var stride: Int
        }
        struct Pass1: Decodable {
            var x_shape: [Int]
            var mask_shape: [Int]
            var returns_hidden: Bool
        }
        struct Pass2: Decodable {
            var x_shape: [Int]
            var mask_shape: [Int]
            var shared_encoder: Bool
            var full_window_voice_pointer: Bool
            var voice_logits_dim: Int
        }
        struct BeatMetre: Decodable {
            var x_shape: [Int]
            var mask_shape: [Int]
        }
        var model1_beat_tracker: Model1
        var model2_pass1: Pass1
        var model2_pass2: Pass2
        var beat_metre_transformer: BeatMetre
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let schema = try c.decode(String.self, forKey: .schema_version)
        guard schema == Self.schemaVersion else { throw ScorerConfigurationError.unsupportedSchema(schema) }
        let version = try c.decode(String.self, forKey: .model_version)
        guard version == Self.modelVersion else { throw ScorerConfigurationError.unsupportedModelVersion(version) }

        let m1 = try c.nestedContainer(keyedBy: Model1Keys.self, forKey: .model1)
        let calib = try m1.decode(EventCalib.self, forKey: .event_calib)
        guard calib.event_bias.isEmpty || calib.event_bias.count == ScorerVocab.numEventClasses else {
            throw ScorerConfigurationError.invalidEventBias(count: calib.event_bias.count)
        }
        // `predict_piece_model1` (and so `score_piece_m2`) never applies prior logit offsets, and
        // neither does `BeatTrackerStitching`: refuse a configuration that expects them.
        let priors = try m1.nestedContainer(keyedBy: AnyKey.self, forKey: .prior_logit_offsets).allKeys
        guard priors.isEmpty else {
            throw ScorerConfigurationError.priorLogitOffsetsUnsupported(priors.map(\.stringValue).sorted())
        }
        event_temp = calib.event_temp
        event_bias = calib.event_bias
        reconciler = try m1.decode(Reconciler.self, forKey: .reconciler_config)
        beatMetreRefiner = try c.decode(BeatMetreRefinerConfig.self, forKey: .beat_metre_refiner)

        let models = try c.decode(Models.self, forKey: .models)
        func expect<T: Equatable>(_ found: T, _ expected: T, _ field: String) throws {
            guard found == expected else {
                throw ScorerConfigurationError.modelMismatch(field: field, found: "\(found)", expected: "\(expected)")
            }
        }
        let v = ScorerVocab.self
        let mb = models.model1_beat_tracker
        try expect(mb.x_shape, [1, v.m1WindowFrames, v.m1InputDim], "model1_beat_tracker.x_shape")
        try expect(mb.mask_shape, [1, v.m1WindowFrames], "model1_beat_tracker.mask_shape")
        try expect(mb.x_global_shape, [1, v.m1GlobalTokens, v.m1GlobalDim], "model1_beat_tracker.x_global_shape")
        try expect(mb.global_mask_shape, [1, v.m1GlobalTokens], "model1_beat_tracker.global_mask_shape")
        try expect(mb.frame_rate_hz, v.frameRateHz, "model1_beat_tracker.frame_rate_hz")
        try expect(mb.frame_hop_sec, v.frameHopSec, "model1_beat_tracker.frame_hop_sec")
        try expect(mb.stride, v.m1Stride, "model1_beat_tracker.stride")
        let p1 = models.model2_pass1
        try expect(p1.x_shape, [1, v.m2WindowNotes, v.m2Pass1Dim], "model2_pass1.x_shape")
        try expect(p1.mask_shape, [1, v.m2WindowNotes], "model2_pass1.mask_shape")
        try expect(p1.returns_hidden, false, "model2_pass1.returns_hidden")
        let p2 = models.model2_pass2
        try expect(p2.x_shape, [1, v.m2WindowNotes, v.m2Pass2Dim], "model2_pass2.x_shape")
        try expect(p2.mask_shape, [1, v.m2WindowNotes], "model2_pass2.mask_shape")
        try expect(p2.shared_encoder, false, "model2_pass2.shared_encoder")
        try expect(p2.full_window_voice_pointer, true, "model2_pass2.full_window_voice_pointer")
        try expect(p2.voice_logits_dim, v.m2VoiceLogits, "model2_pass2.voice_logits_dim")
        let bm = models.beat_metre_transformer
        try expect(bm.x_shape, [1, v.bmMaxBeats, v.bmFeatureDim], "beat_metre_transformer.x_shape")
        try expect(bm.mask_shape, [1, v.bmMaxBeats], "beat_metre_transformer.mask_shape")
    }
}

enum ScorerConfigurationError: LocalizedError, Equatable {
    case unsupportedSchema(String)
    case unsupportedModelVersion(String)
    case invalidEventBias(count: Int)
    case priorLogitOffsetsUnsupported([String])
    case modelMismatch(field: String, found: String, expected: String)

    var errorDescription: String? {
        switch self {
        case .unsupportedSchema(let s):
            "The scorer configuration has schema version \(s), but \(ScorerCalibration.schemaVersion) is required."
        case .unsupportedModelVersion(let s):
            "The scorer configuration is for midi-to-score \(s), but \(ScorerCalibration.modelVersion) is required."
        case .invalidEventBias(let n):
            "The scorer configuration's event_bias has \(n) values; 3 (or none) are required."
        case .priorLogitOffsetsUnsupported(let keys):
            "The scorer configuration sets prior_logit_offsets (\(keys.joined(separator: ", "))), which the app does not apply."
        case .modelMismatch(let field, let found, let expected):
            "The scorer configuration's \(field) is \(found), but the app expects \(expected)."
        }
    }
}

enum BeatTrackerStitching {
    /// numpy float32 softmax over one row: `exp(x - max) / max(1e-12, sum)` (pairwise sum).
    static func softmax(_ logits: UnsafeBufferPointer<Float>, row: Int, width: Int, into out: inout [Float]) {
        let base = row * width
        var m = logits[base]
        for k in 1..<width where logits[base + k] > m { m = logits[base + k] }
        for k in 0..<width { out[k] = exp(logits[base + k] - m) }
        let sum = numpyPairwiseSum(out)
        let den = Float(1e-12) >= sum ? Float(1e-12) : sum
        for k in 0..<width { out[k] = out[k] / den }
    }

    /// `1 / (1 + exp(-clip(x, -30, 30)))` in float32.
    static func sigmoid(_ x: Float) -> Float { Float(1.0) / (Float(1.0) + exp(-min(30, max(-30, x)))) }

    /// `predict_piece_model1` after the network: stitches window outputs (in `windowStarts` order) onto
    /// `totalFrames` frames with Hann weights, then applies the event temperature and bias.
    static func stitch(_ windows: [(start: Int, outputs: BeatTrackerWindowOutputs)], totalFrames: Int,
                       calibration: ScorerCalibration) -> BeatEmissions {
        let w = ScorerVocab.m1WindowFrames, s2 = ScorerVocab.m1Stride
        let tw = w / s2
        let nIBI = ScorerVocab.numIBIBins, nG = ScorerVocab.numPulseGroupings, nW = ScorerVocab.numWrittenTS
        let totalTok = (totalFrames + s2 - 1) / s2
        let hannF = numpyHanning(w).map { max(Float(0.05), $0) }
        let hannT = numpyHanning(tw).map { max(Float(0.05), $0) }

        var accEv = [Double](repeating: 0, count: totalFrames * 3)
        var accIBI = [Double](repeating: 0, count: totalFrames * nIBI)
        var accPh = [Double](repeating: 0, count: totalFrames * 2)
        var accSf = [Double](repeating: 0, count: totalFrames)
        var accSb = [Double](repeating: 0, count: totalFrames)
        var wF = [Double](repeating: 0, count: totalFrames)
        var accGrp = [Double](repeating: 0, count: totalTok * nG)
        var accWts = [Double](repeating: 0, count: totalTok * nW)
        var accChg = [Double](repeating: 0, count: totalTok)
        var wT = [Double](repeating: 0, count: totalTok)

        var ibiRow = [Float](repeating: 0, count: nIBI)
        for (start, out) in windows {
            let flen = min(w, totalFrames - start)
            guard flen > 0 else { continue }
            var wf = Array(hannF[0..<flen])
            if start == 0 { wf = wf.map { max($0, Float(0.5)) } }
            if start + flen >= totalFrames { wf = wf.map { max($0, Float(0.5)) } }
            out.ibiLogits.withUnsafeBufferPointer { ibiLogits in
                for i in 0..<flen {
                    let f = start + i
                    let wi = wf[i]
                    for c in 0..<3 { accEv[f * 3 + c] += Double(out.eventLogits[i * 3 + c] * wi) }
                    softmax(ibiLogits, row: i, width: nIBI, into: &ibiRow)
                    for k in 0..<nIBI { accIBI[f * nIBI + k] += Double(ibiRow[k] * wi) }
                    for c in 0..<2 { accPh[f * 2 + c] += Double(out.phaseSC[i * 2 + c] * wi) }
                    accSf[f] += Double(out.subframe[i] * wi)
                    accSb[f] += Double(sigmoid(out.subbeatLogits[i]) * wi)
                    wF[f] += Double(wi)
                }
            }
            let ts = start / s2
            let tlen = min(tw, totalTok - ts)
            if tlen > 0 {
                for i in 0..<tlen {
                    let t = ts + i
                    let wt = hannT[i]
                    for c in 0..<nG { accGrp[t * nG + c] += Double(out.groupingLogits[i * nG + c] * wt) }
                    for c in 0..<nW { accWts[t * nW + c] += Double(out.writtenTSLogits[i * nW + c] * wt) }
                    accChg[t] += Double(sigmoid(out.tsChangeLogits[i]) * wt)
                    wT[t] += Double(wt)
                }
            }
        }
        for i in 0..<totalFrames { wF[i] = max(wF[i], 1e-6) }
        for i in 0..<totalTok { wT[i] = max(wT[i], 1e-6) }

        let temp = Float(calibration.event_temp)
        let bias = calibration.event_bias.map { Float($0) }
        var eventLogits = [Float](repeating: 0, count: totalFrames * 3)
        var eventProbs = [Float](repeating: 0, count: totalFrames * 3)
        var ibiProbs = [Float](repeating: 0, count: totalFrames * nIBI)
        var phase = [Float](repeating: 0, count: totalFrames * 2)
        var subframe = [Float](repeating: 0, count: totalFrames)
        var subbeat = [Float](repeating: 0, count: totalFrames)
        var row = [Float](repeating: 0, count: nIBI)
        for f in 0..<totalFrames {
            for c in 0..<3 {
                var l = Float(accEv[f * 3 + c] / wF[f])
                if calibration.event_temp != 1.0 { l = l / temp }
                if !bias.isEmpty { l = l + bias[c] }
                eventLogits[f * 3 + c] = l
            }
            let l0 = eventLogits[f * 3], l1 = eventLogits[f * 3 + 1], l2 = eventLogits[f * 3 + 2]
            var m = l0
            if l1 > m { m = l1 }
            if l2 > m { m = l2 }
            let e0 = exp(l0 - m), e1 = exp(l1 - m), e2 = exp(l2 - m)
            let sum = ((-0.0 + e0) + e1) + e2
            eventProbs[f * 3] = e0 / sum
            eventProbs[f * 3 + 1] = e1 / sum
            eventProbs[f * 3 + 2] = e2 / sum

            for k in 0..<nIBI { row[k] = Float(accIBI[f * nIBI + k] / wF[f]) }
            let rowSum = numpyPairwiseSum(row)
            let den = Float(1e-8) >= rowSum ? Float(1e-8) : rowSum
            for k in 0..<nIBI { ibiProbs[f * nIBI + k] = row[k] / den }
            for c in 0..<2 { phase[f * 2 + c] = Float(accPh[f * 2 + c] / wF[f]) }
            subframe[f] = Float(accSf[f] / wF[f])
            subbeat[f] = Float(accSb[f] / wF[f])
        }
        var grouping = [Float](repeating: 0, count: totalTok * nG)
        var written = [Float](repeating: 0, count: totalTok * nW)
        var change = [Float](repeating: 0, count: totalTok)
        for t in 0..<totalTok {
            for c in 0..<nG { grouping[t * nG + c] = Float(accGrp[t * nG + c] / wT[t]) }
            for c in 0..<nW { written[t * nW + c] = Float(accWts[t * nW + c] / wT[t]) }
            change[t] = Float(accChg[t] / wT[t])
        }
        return BeatEmissions(frames: totalFrames, tokens: totalTok, eventLogits: eventLogits, eventProbs: eventProbs,
                             ibiProbs: ibiProbs, phaseSC: phase, subframe: subframe, subbeatProbs: subbeat,
                             groupingLogits: grouping, writtenTSLogits: written, tsChangeProbs: change)
    }
}
