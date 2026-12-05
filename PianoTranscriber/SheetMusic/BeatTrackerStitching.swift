//
//  BeatTrackerStitching.swift
//  PianoTranscriber
//
//  Hann-window stitching of Model 1 window outputs onto the piece timeline and calibration,
//  ported from midi-to-score `predict_piece_model1` (`scorer/m2/train_model1.py`).
//

import Foundation

/// Raw outputs of one Model 1 window (the Core ML model's output heads, batch dimension dropped).
struct BeatTrackerWindowOutputs: Sendable {
    /// `[1536, 3]` no-event / beat / downbeat logits.
    var eventLogits: [Float]
    /// `[384, 10]` pulse-grouping logits.
    var groupingLogits: [Float]
    /// `[1536, 49]` incoming inter-beat-interval logits.
    var ibiLogits: [Float]
    /// `[1536, 2]` beat phase (sin, cos).
    var phaseSC: [Float]
    /// `[1536]` sub-frame beat offset.
    var subframe: [Float]
    /// `[384]` metre-change logits.
    var tsChangeLogits: [Float]
    /// `[384, 15]` written time-signature logits.
    var writtenTSLogits: [Float]
}

/// Model 1 emissions over the whole piece (50 Hz frames, 12.5 Hz tokens), input to the reconciler.
struct BeatEmissions: Sendable {
    var frames: Int
    var tokens: Int
    var eventProbs: [Float]       // frames × 3
    var ibiProbs: [Float]         // frames × 49
    var phaseSC: [Float]          // frames × 2
    var subframe: [Float]         // frames
    var groupingLogits: [Float]   // tokens × 10
    var writtenTSLogits: [Float]  // tokens × 15
    var tsChangeProbs: [Float]    // tokens
}

/// Calibration stored with the Model 1 checkpoint and the reconciler's configuration.
struct ScorerCalibration: Sendable, Decodable {
    struct Reconciler: Sendable, Decodable {
        var max_candidates_per_5min: Int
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
    }

    var event_temp: Double
    var event_bias: [Double]
    var reconciler: Reconciler

    static func load(from url: URL) throws -> ScorerCalibration {
        try JSONDecoder().decode(ScorerCalibration.self, from: Data(contentsOf: url))
    }
}

enum BeatTrackerStitching {
    /// JAX `softmax` over the last axis in float32.
    static func softmax(_ logits: UnsafeBufferPointer<Float>, row: Int, width: Int, into out: inout [Float]) {
        let base = row * width
        var m = -Float.infinity
        for k in 0..<width { m = max(m, logits[base + k]) }
        var sum: Float = 0
        for k in 0..<width {
            let e = exp(logits[base + k] - m)
            out[k] = e
            sum += e
        }
        for k in 0..<width { out[k] = out[k] / sum }
    }

    static func sigmoid(_ x: Float) -> Float { 1 / (1 + exp(-x)) }

    /// Stitches window outputs (in `starts` order) onto `totalFrames` frames.
    static func stitch(_ windows: [(start: Int, outputs: BeatTrackerWindowOutputs)], totalFrames: Int,
                       calibration: ScorerCalibration) -> BeatEmissions {
        let w = ScorerVocab.m1WindowFrames, s4 = ScorerVocab.m1Stride
        let tw = w / s4
        let nIBI = ScorerVocab.numIBIBins
        let totalTok = (totalFrames + s4 - 1) / s4
        let hannF = numpyHanning(w).map { max(Float(0.05), $0) }
        let hannT = numpyHanning(tw).map { max(Float(0.05), $0) }

        var accEv = [Double](repeating: 0, count: totalFrames * 3)
        var accIBI = [Double](repeating: 0, count: totalFrames * nIBI)
        var accPh = [Double](repeating: 0, count: totalFrames * 2)
        var accSf = [Double](repeating: 0, count: totalFrames)
        var wF = [Double](repeating: 0, count: totalFrames)
        var accGrp = [Double](repeating: 0, count: totalTok * 10)
        var accWts = [Double](repeating: 0, count: totalTok * 15)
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
                    wF[f] += Double(wi)
                }
            }
            let ts = start / s4
            let tlen = min(tw, totalTok - ts)
            if tlen > 0 {
                for i in 0..<tlen {
                    let t = ts + i
                    let wt = hannT[i]
                    for c in 0..<10 { accGrp[t * 10 + c] += Double(out.groupingLogits[i * 10 + c] * wt) }
                    for c in 0..<15 { accWts[t * 15 + c] += Double(out.writtenTSLogits[i * 15 + c] * wt) }
                    accChg[t] += Double(sigmoid(out.tsChangeLogits[i]) * wt)
                    wT[t] += Double(wt)
                }
            }
        }
        for i in 0..<totalFrames { wF[i] = max(wF[i], 1e-6) }
        for i in 0..<totalTok { wT[i] = max(wT[i], 1e-6) }

        let temp = Float(calibration.event_temp)
        let bias = calibration.event_bias.map { Float($0) }
        var eventProbs = [Float](repeating: 0, count: totalFrames * 3)
        var ibiProbs = [Float](repeating: 0, count: totalFrames * nIBI)
        var phase = [Float](repeating: 0, count: totalFrames * 2)
        var subframe = [Float](repeating: 0, count: totalFrames)
        var logits = [Float](repeating: 0, count: 3)
        var row = [Float](repeating: 0, count: nIBI)
        for f in 0..<totalFrames {
            for c in 0..<3 {
                var l = Float(accEv[f * 3 + c] / wF[f])
                if calibration.event_temp != 1.0 { l = l / temp }
                if bias.count == 3 { l = l + bias[c] }
                logits[c] = l
            }
            let m = max(logits[0], max(logits[1], logits[2]))
            let e0 = exp(logits[0] - m), e1 = exp(logits[1] - m), e2 = exp(logits[2] - m)
            let sum = ((-0.0 + e0) + e1) + e2
            eventProbs[f * 3] = e0 / sum
            eventProbs[f * 3 + 1] = e1 / sum
            eventProbs[f * 3 + 2] = e2 / sum

            for k in 0..<nIBI { row[k] = Float(accIBI[f * nIBI + k] / wF[f]) }
            let rowSum = max(Float(1e-8), numpyPairwiseSum(row))
            for k in 0..<nIBI { ibiProbs[f * nIBI + k] = row[k] / rowSum }
            for c in 0..<2 { phase[f * 2 + c] = Float(accPh[f * 2 + c] / wF[f]) }
            subframe[f] = Float(accSf[f] / wF[f])
        }
        var grouping = [Float](repeating: 0, count: totalTok * 10)
        var written = [Float](repeating: 0, count: totalTok * 15)
        var change = [Float](repeating: 0, count: totalTok)
        for t in 0..<totalTok {
            for c in 0..<10 { grouping[t * 10 + c] = Float(accGrp[t * 10 + c] / wT[t]) }
            for c in 0..<15 { written[t * 15 + c] = Float(accWts[t * 15 + c] / wT[t]) }
            change[t] = Float(accChg[t] / wT[t])
        }
        return BeatEmissions(frames: totalFrames, tokens: totalTok, eventProbs: eventProbs, ibiProbs: ibiProbs,
                             phaseSC: phase, subframe: subframe, groupingLogits: grouping,
                             writtenTSLogits: written, tsChangeProbs: change)
    }
}
