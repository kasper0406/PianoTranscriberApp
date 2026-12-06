//
//  BeatTrackerStitching.swift
//  PianoTranscriber
//
//  Hann-window stitching of Model 1 window outputs onto the piece timeline and calibration,
//  ported from midi-to-score v0.1.0 `predict_piece_model1` (`scorer/m2/train_model1.py`).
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

/// Calibration stored with the Model 1 checkpoint and the reconciler's configuration
/// (`MidiToScoreConfig.json`). Missing reconciler keys take the `ReconcilerConfig` defaults.
struct ScorerCalibration: Sendable, Decodable {
    struct Reconciler: Sendable, Decodable {
        var max_candidates_per_5min = 2500
        var candidate_block_size = 4
        var beam_width = 32
        var ibi_weight = 0.65
        var grouping_weight = 0.80
        var huber_weight = 0.50
        var huber_delta_bins = 1.5
        var fermata_cost = 4.5
        var metre_change_cost = 60.0
        var written_ts_change_cost = 18.0
        var event_logodds_scale = 1.0
        var downbeat_bonus = 0.0
        var phase_weight = 1.0
        var phase_resync_cost = 9.0
        var tempo_band_min_bin = 0
        var tempo_band_max_bin = ScorerVocab.numIBIBins - 1
        var global_phase_align = true

        init() {}

        private enum CodingKeys: String, CodingKey {
            case max_candidates_per_5min, candidate_block_size, beam_width, ibi_weight, grouping_weight
            case huber_weight, huber_delta_bins, fermata_cost, metre_change_cost, written_ts_change_cost
            case event_logodds_scale, downbeat_bonus, phase_weight, phase_resync_cost
            case tempo_band_min_bin, tempo_band_max_bin, global_phase_align
        }

        init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            func value<T: Decodable>(_ key: CodingKeys, _ fallback: T) throws -> T {
                try c.decodeIfPresent(T.self, forKey: key) ?? fallback
            }
            max_candidates_per_5min = try value(.max_candidates_per_5min, max_candidates_per_5min)
            candidate_block_size = try value(.candidate_block_size, candidate_block_size)
            beam_width = try value(.beam_width, beam_width)
            ibi_weight = try value(.ibi_weight, ibi_weight)
            grouping_weight = try value(.grouping_weight, grouping_weight)
            huber_weight = try value(.huber_weight, huber_weight)
            huber_delta_bins = try value(.huber_delta_bins, huber_delta_bins)
            fermata_cost = try value(.fermata_cost, fermata_cost)
            metre_change_cost = try value(.metre_change_cost, metre_change_cost)
            written_ts_change_cost = try value(.written_ts_change_cost, written_ts_change_cost)
            event_logodds_scale = try value(.event_logodds_scale, event_logodds_scale)
            downbeat_bonus = try value(.downbeat_bonus, downbeat_bonus)
            phase_weight = try value(.phase_weight, phase_weight)
            phase_resync_cost = try value(.phase_resync_cost, phase_resync_cost)
            tempo_band_min_bin = try value(.tempo_band_min_bin, tempo_band_min_bin)
            tempo_band_max_bin = try value(.tempo_band_max_bin, tempo_band_max_bin)
            global_phase_align = try value(.global_phase_align, global_phase_align)
        }
    }

    var event_temp: Double
    var event_bias: [Double]
    var reconciler: Reconciler

    static func load(from url: URL) throws -> ScorerCalibration {
        try JSONDecoder().decode(ScorerCalibration.self, from: Data(contentsOf: url))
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
