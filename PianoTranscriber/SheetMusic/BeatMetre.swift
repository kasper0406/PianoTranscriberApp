//
//  BeatMetre.swift
//  PianoTranscriber
//
//  BeatMetreTransformer glue, ported from midi-to-score v0.4.3 `scorer/m2/beat_metre_nnx.py`
//  (`extract_beat_sync_features` with the 96 v4 features, `_bidirectional_lag_cosine`,
//  `predict_beat_metre`, `_extract_beat_ts_change_peaks`, `refine_grid_with_beat_metre`). The network itself runs in Core ML; the caller passes a closure
//  that runs one 1024-beat window. Arithmetic follows numpy's dtypes and summation order so the
//  results are bit-identical to the Python reference.
//

import Foundation

/// The stitched Model 1 emissions BeatMetre reads (`predict_piece_model1` output, all float32).
struct BeatMetreM1Inputs: Sendable {
    /// 50 Hz frame count `T`.
    var frameCount: Int
    /// `event_probs` `[T, 3]` row-major (no event, beat, downbeat).
    var eventProbs: [Float]
    /// 25 Hz token count `T_tok`.
    var tokenCount: Int
    /// `grouping_logits` `[T_tok, 10]` row-major.
    var groupingLogits: [Float]
    /// `written_ts_logits` `[T_tok, 18]` row-major.
    var writtenTSLogits: [Float]
    /// `ts_change_probs` `[T_tok]`.
    var tsChangeProbs: [Float]
    /// `subbeat_probs` `[T]` (v4 features 90...92).
    var subbeatProbs: [Float]
    /// `ibi_probs` `[T, 49]` row-major (v4 features 93...95).
    var ibiProbs: [Float]
}

/// Tunables of `refine_grid_with_beat_metre` (`runtime_config.json` key `beat_metre_refiner`).
struct BeatMetreRefinerConfig: Sendable, Decodable, Equatable {
    var metreChangeCost: Double
    var writtenTSChangeCost: Double
    var minDwellBars: Int
    var boundaryBonus: Double
    var strongBoundaryThresh: Double
    var writtenTSMinDwellBars: Int
    var groupingWeight: Double
    var downbeatWeight: Double
    var bmWTSWeight: Double

    enum CodingKeys: String, CodingKey {
        case metreChangeCost = "metre_change_cost"
        case writtenTSChangeCost = "written_ts_change_cost"
        case minDwellBars = "min_dwell_bars"
        case boundaryBonus = "boundary_bonus"
        case strongBoundaryThresh = "strong_boundary_thresh"
        case writtenTSMinDwellBars = "written_ts_min_dwell_bars"
        case groupingWeight = "grouping_weight"
        case downbeatWeight = "downbeat_weight"
        case bmWTSWeight = "bm_wts_weight"
    }
}

/// Raw outputs of one BeatMetre network window (`[1024]`, `[1024, 10]`, `[1024, 18]`, `[1024, 3]`, row-major).
struct BeatMetreWindowOutputs: Sendable {
    var downbeatLogits: [Float]
    var groupingLogits: [Float]
    var writtenTSLogits: [Float]
    var octaveLogits: [Float]
}

/// Stitched per-beat predictions (`predict_beat_metre` output), row-major float32.
struct BeatMetrePredictions: Sendable {
    var beatCount: Int
    var downbeatLogits: [Float]
    var downbeatProbs: [Float]
    /// `[N, 10]`
    var groupingLogits: [Float]
    var groupingProbs: [Float]
    /// `[N, 18]`
    var writtenTSLogits: [Float]
    var writtenTSProbs: [Float]
    /// `[N, 3]` (0.5x, 1x, 2x)
    var octaveLogits: [Float]
    var octaveProbs: [Float]
}

enum BeatMetre {
    static let maxBeats = ScorerVocab.bmMaxBeats
    static let featureDim = ScorerVocab.bmFeatureDim
    static let numGroupings = ScorerVocab.numPulseGroupings
    static let numWrittenTS = ScorerVocab.numWrittenTS

    /// `BM_DP_GROUPINGS`: pulse groupings explored by the bar-phase Viterbi.
    static let dpGroupings = [0, 1, 2, 3, 4, 5, 7]

    /// `_WTS_DENOM_BUCKETS`: written-TS ids with denominator 2, 4 and 8/16.
    static let writtenTSDenomBuckets: [[Int]] = {
        let names = ScorerVocab.writtenTSNames
        return [
            names.indices.filter { names[$0].hasSuffix("/2") },
            names.indices.filter { names[$0].hasSuffix("/4") },
            names.indices.filter { names[$0].hasSuffix("/8") || names[$0].hasSuffix("/16") },
        ]
    }()

    // MARK: - Helpers

    @inline(__always) private static func clip(_ v: Double, _ lo: Double, _ hi: Double) -> Double { numpyClip(v, lo, hi) }
    /// Python's built-in `min(a, b)`.
    @inline(__always) private static func pyMin(_ a: Double, _ b: Double) -> Double { b < a ? b : a }

    /// Frames per Model 1 token: `max(1, int(round(n_f / n_t))) if n_f > 0 else M1_STRIDE`.
    private static func tokenStride(frames nF: Int, tokens nT: Int) -> Int {
        guard nF > 0, nT > 0 else { return ScorerVocab.m1Stride }
        return max(1, Int(roundHalfEven(Double(nF) / Double(nT))))
    }

    /// `np.searchsorted(sorted, v, side="left")`.
    private static func searchSortedLeft(_ sorted: [Double], _ v: Double) -> Int {
        var lo = 0, hi = sorted.count
        while lo < hi {
            let mid = (lo + hi) / 2
            if sorted[mid] < v { lo = mid + 1 } else { hi = mid }
        }
        return lo
    }

    /// `_softmax_np`: row-wise float64 softmax of a float32 `[rows, cols]` array, returned as float32.
    static func softmax(_ logits: [Float], cols: Int) -> [Float] {
        let rows = cols > 0 ? logits.count / cols : 0
        var out = [Float](repeating: 0, count: logits.count)
        var e = [Double](repeating: 0, count: cols)
        for r in 0..<rows {
            var m = Double(logits[r * cols])
            for c in 1..<cols where Double(logits[r * cols + c]) > m { m = Double(logits[r * cols + c]) }
            for c in 0..<cols { e[c] = exp(Double(logits[r * cols + c]) - m) }
            let s = max(1e-12, numpyPairwiseSum(e))
            for c in 0..<cols { out[r * cols + c] = Float(e[c] / s) }
        }
        return out
    }

    /// Row-wise float64 log-softmax (`lg - max; lg - log(sum(exp(lg)))`).
    private static func logSoftmax(_ logits: [Float], cols: Int) -> [Double] {
        let rows = logits.count / cols
        var out = [Double](repeating: 0, count: logits.count)
        var e = [Double](repeating: 0, count: cols)
        for r in 0..<rows {
            var m = Double(logits[r * cols])
            for c in 1..<cols where Double(logits[r * cols + c]) > m { m = Double(logits[r * cols + c]) }
            for c in 0..<cols {
                out[r * cols + c] = Double(logits[r * cols + c]) - m
                e[c] = exp(out[r * cols + c])
            }
            let lse = log(numpyPairwiseSum(e))
            for c in 0..<cols { out[r * cols + c] -= lse }
        }
        return out
    }

    /// `np.mean(a[lo:hi], axis=0)` of a float64 `[rows, cols]` array (sequential over rows).
    private static func meanRows(_ a: [Double], cols: Int, _ lo: Int, _ hi: Int) -> [Double] {
        var acc = [Double](repeating: 0, count: cols)
        for r in lo..<hi { for c in 0..<cols { acc[c] += a[r * cols + c] } }
        let n = Double(hi - lo)
        return acc.map { $0 / n }
    }

    /// `np.mean(a[lo:hi], axis=0)` of a float32 `[rows, cols]` array (float32, sequential over rows).
    private static func meanRows(_ a: [Float], cols: Int, _ lo: Int, _ hi: Int) -> [Float] {
        var acc = [Float](repeating: 0, count: cols)
        for r in lo..<hi { for c in 0..<cols { acc[c] += a[r * cols + c] } }
        let n = Float(hi - lo)
        return acc.map { $0 / n }
    }

    /// First-max `np.argmax`.
    private static func argmax(_ v: ArraySlice<Double>) -> Int {
        var best = v.startIndex
        for i in v.indices where v[i] > v[best] { best = i }
        return best - v.startIndex
    }

    /// `np.hanning(m)` in float64.
    private static func hanning(_ m: Int) -> [Double] {
        if m < 1 { return [] }
        if m == 1 { return [1] }
        return (0..<m).map { k in 0.5 + 0.5 * cos(Double.pi * Double(1 - m + 2 * k) / Double(m - 1)) }
    }

    // MARK: - Features

    /// `extract_beat_sync_features(notes, pedals, beats_sec, m1_preds, feature_dim=96)`: `[N_beats, 96]`
    /// per-beat features (the 48 base features and the v4 accompaniment / rhythm / chroma lag similarities,
    /// functional bass arrivals, pre-beat gaps and pickups, IOI entropy, neighbour contrasts, novelty and
    /// the Model 1 sub-beat and IBI support). `notes`/`pedals` are the trimmed, sanitized, sorted work
    /// notes; `m1` the stitched Model 1 emissions. `start_beat_index` is 0 at inference.
    static func extractBeatSyncFeatures(notes: [ScorerNote], pedals: [ScorerPedal], beatsSec: [Double],
                                        m1: BeatMetreM1Inputs?) -> FloatMatrix {
        let nB = beatsSec.count
        let d = featureDim
        var feats = FloatMatrix(rows: nB, cols: d)
        if nB == 0 { return feats }

        let b = beatsSec
        var ibis: [Double], prevIbis: [Double], nextIbis: [Double]
        if nB >= 2 {
            let raw = (0..<(nB - 1)).map { max(0.08, b[$0 + 1] - b[$0]) }
            ibis = raw + [raw[raw.count - 1]]
            prevIbis = [raw[0]] + raw
            nextIbis = Array(ibis[1...]) + [ibis[ibis.count - 1]]
        } else {
            ibis = [0.5]
            prevIbis = ibis
            nextIbis = ibis
        }
        let medIbi = pyMax(0.08, numpyMedian(ibis))
        for i in 0..<nB {
            feats[i, 0] = Float(clip(log2(ibis[i] / 0.625) / 2.5, -1.2, 1.2))
            feats[i, 1] = Float(clip(log2(ibis[i] / prevIbis[i]) / 1.5, -1.2, 1.2))
            feats[i, 2] = Float(clip(log2(nextIbis[i] / ibis[i]) / 1.5, -1.2, 1.2))
            feats[i, 3] = Float(clip(log2(ibis[i] / medIbi) / 1.5, -1.2, 1.2))
        }

        let validNotes = notes.filter { $0.onset.isFinite }
        var chroma = [Double](repeating: 0, count: nB * 12)
        var bassRootPC = [Int](repeating: -1, count: nB)
        var bassMinPitch = [Int](repeating: -1, count: nB)
        var trebMaxPitch = [Int](repeating: -1, count: nB)
        var accompVec = [Double](repeating: 0, count: nB * 8)
        var rhythmVec = [Double](repeating: 0, count: nB * 8)
        var ioiHist = [Double](repeating: 0, count: nB * 8)
        var distinctOnCnt = [Double](repeating: 0, count: nB)
        var preGapSec = [Double](repeating: 0, count: nB)
        var offbeatFrac = [Double](repeating: 0, count: nB)

        if !validNotes.isEmpty {
            // Stable argsort by onset (mergesort).
            let order = validNotes.indices.sorted { x, y in
                validNotes[x].onset < validNotes[y].onset || (validNotes[x].onset == validNotes[y].onset && x < y)
            }
            let onS = order.map { validNotes[$0].onset }
            let offS = order.map { i -> Double in
                let n = validNotes[i]
                return n.offset.isFinite ? n.offset : n.onset + 0.1
            }
            let durS = (0..<onS.count).map { max(0.02, offS[$0] - onS[$0]) }
            // `np.maximum.accumulate(off_s)`
            var maxOffPrefix = offS
            for k in 1..<max(1, maxOffPrefix.count) where maxOffPrefix[k - 1] > maxOffPrefix[k] { maxOffPrefix[k] = maxOffPrefix[k - 1] }
            // 8 quantised log2(IOI/IBI) bins (1/8, 1/6, 1/4, 1/3, 1/2, 2/3, 1, >= 2 beats).
            let ioiBinEdges = [-2.8, -2.3, -1.8, -1.3, -0.8, -0.35, 0.35]
            let pitS = order.map { validNotes[$0].pitch }
            let velS = order.map { Double(min(127, max(1, validNotes[$0].velocity))) / 127.0 }

            let binCenters = [0.0, 0.25, 0.5, 0.75]
            let terCenters = [0.0, 1.0 / 3.0, 2.0 / 3.0]

            for i in 0..<nB {
                let ibiI = ibis[i], btI = b[i]
                let lo = searchSortedLeft(onS, btI - 0.08 * ibiI)
                let hi = searchSortedLeft(onS, btI + 0.92 * ibiI)
                // Gap since the latest onset or note end strictly before this beat window.
                let prevIdx = searchSortedLeft(onS, btI - 0.05 * ibiI) - 1
                if prevIdx >= 0 {
                    preGapSec[i] = pyMax(0.0, btI - pyMax(onS[prevIdx], maxOffPrefix[prevIdx]))
                } else {
                    preGapSec[i] = 2.0 * ibiI
                }
                if hi <= lo {
                    feats[i, 31] = 0.5
                    continue
                }
                let cnt = hi - lo
                let seg = lo..<hi

                var nBass = 0, nMid = 0, nTreb = 0
                for k in seg {
                    let p = pitS[k]
                    if p < 55 { nBass += 1 } else if p < 72 { nMid += 1 } else { nTreb += 1 }
                }
                feats[i, 4] = Float(log1p(Double(cnt)) / 3.0)
                feats[i, 5] = Float(log1p(Double(nBass)) / 2.5)
                feats[i, 6] = Float(log1p(Double(nMid)) / 2.5)
                feats[i, 7] = Float(log1p(Double(nTreb)) / 2.5)

                let nearTol = pyMax(0.04, 0.15 * ibiI)
                var nearMax: Double? = nil, nearBassMax: Double? = nil
                var chordCount = 0, nearCount = 0
                for k in seg {
                    let dist = abs(onS[k] - btI)
                    if dist <= nearTol {
                        nearCount += 1
                        nearMax = max(nearMax ?? velS[k], velS[k])
                        if pitS[k] < 55 { nearBassMax = max(nearBassMax ?? velS[k], velS[k]) }
                    }
                    if dist <= 0.045 { chordCount += 1 }
                }
                if let v = nearMax {
                    feats[i, 9] = Float(v)
                    if let vb = nearBassMax { feats[i, 8] = Float(vb) }
                }
                feats[i, 10] = Float(log1p(Double(chordCount)) / 2.5)

                // Distinct onset IOIs inside the beat.
                var distinct: [Double] = []
                if cnt >= 2 {
                    for k in lo..<(hi - 1) {
                        let df = onS[k + 1] - onS[k]
                        if df > 0.032 { distinct.append(df) }
                    }
                }
                if !distinct.isEmpty {
                    let minIoi = distinct.min()!
                    let medIoi = numpyMedian(distinct)
                    feats[i, 11] = Float(clip(log2(pyMax(0.04, minIoi / ibiI)) / 3.0, -1.5, 0.5))
                    feats[i, 12] = Float(clip(log2(pyMax(0.04, medIoi / ibiI)) / 3.0, -1.5, 0.5))
                } else {
                    feats[i, 11] = 0
                    feats[i, 12] = 0
                }
                let maxDur = durS[seg].max()!
                feats[i, 13] = Float(clip(log2(pyMax(0.08, maxDur / ibiI)) / 3.0, -1.0, 1.5))

                // Sub-beat phase histograms over onset groups (chords deduplicated).
                var grpStarts = [lo]
                for k in lo..<(hi - 1) where onS[k + 1] - onS[k] > 0.030 { grpStarts.append(k + 1) }
                let nG = grpStarts.count
                var gFrac = [Double](repeating: 0, count: nG)
                var gW = [Double](repeating: 0, count: nG)
                for g in 0..<nG {
                    let s = grpStarts[g], e = g + 1 < nG ? grpStarts[g + 1] : hi
                    gFrac[g] = pythonModulo((onS[s] - btI) / ibiI, 1.0)
                    var w = velS[s]
                    for k in (s + 1)..<max(s + 1, e) { w = max(w, velS[k]) }
                    gW[g] = w
                }
                let wTot = pyMax(1e-4, numpyPairwiseSum(gW))
                func histogram(_ centers: [Double]) -> [Double] {
                    var h = [Double](repeating: 0, count: centers.count)
                    for g in 0..<nG {
                        for (c, center) in centers.enumerated() {
                            var dc = abs(gFrac[g] - center)
                            dc = min(dc, 1.0 - dc)
                            let t = dc / 0.065
                            h[c] += exp(-0.5 * (t * t)) * gW[g]
                        }
                    }
                    return h.map { $0 / wTot }
                }
                let hBin = histogram(binCenters)
                let hTer = histogram(terCenters)
                for c in 0..<4 { feats[i, 14 + c] = Float(clip(hBin[c], 0, 1)) }
                for c in 0..<3 { feats[i, 18 + c] = Float(clip(hTer[c], 0, 1)) }
                feats[i, 21] = Float(clip((hBin[1] + hBin[2] + hBin[3]) - (hTer[1] + hTer[2]), -1, 1))

                // Chroma weighted by velocity * sqrt(duration / ibi); lowest pitch and bass root.
                var minP = Int.max, minBass = Int.max, maxTreb = -1
                var bassSum = 0, midSum = 0
                for k in seg {
                    let cw = velS[k] * clip((durS[k] / ibiI).squareRoot(), 0.3, 2.0)
                    chroma[i * 12 + pitS[k] % 12] += cw
                    minP = min(minP, pitS[k])
                    if pitS[k] < 55 { minBass = min(minBass, pitS[k]); bassSum += pitS[k] }
                    else if pitS[k] < 72 { midSum += pitS[k] }
                    else { maxTreb = max(maxTreb, pitS[k]) }
                }
                feats[i, 31] = Float(clip((Double(minP) - 21.0) / 87.0, 0, 1))
                if minBass != Int.max {
                    bassRootPC[i] = minBass % 12
                    bassMinPitch[i] = minBass
                }
                trebMaxPitch[i] = maxTreb

                // v4: accompaniment contour, rhythm histogram, quantised IOIs, off-beat fraction.
                distinctOnCnt[i] = Double(nG)
                offbeatFrac[i] = 1.0 - Double(nearCount) / Double(max(1, cnt))
                // `np.mean` of integer pitches: an exact integer sum over the count.
                let bMean = nBass > 0 ? (Double(bassSum) / Double(nBass) - 21.0) / 87.0 : 0.0
                let bMinN = bassMinPitch[i] >= 0 ? (Double(bassMinPitch[i]) - 21.0) / 87.0 : 0.0
                let mMean = nMid > 0 ? (Double(midSum) / Double(nMid) - 21.0) / 87.0 : 0.0
                let acc: [Double] = [bMean, bMinN, mMean, Double(feats[i, 5]), Double(feats[i, 6]), Double(feats[i, 7]),
                                     Double(feats[i, 10]), Double(feats[i, 9])]
                for c in 0..<8 { accompVec[i * 8 + c] = acc[c] }
                for c in 0..<4 { rhythmVec[i * 8 + c] = clip(hBin[c], 0, 1) }
                for c in 0..<3 { rhythmVec[i * 8 + 4 + c] = clip(hTer[c], 0, 1) }
                rhythmVec[i * 8 + 7] = log1p(Double(nG)) / 2.5
                if !distinct.isEmpty {
                    for ioi in distinct {
                        let lr = log2(pyMax(0.03, ioi / ibiI))
                        ioiHist[i * 8 + searchSortedLeft(ioiBinEdges, lr)] += 1
                    }
                } else {
                    ioiHist[i * 8 + 6] += 1
                }
            }
        }

        // Sustain pedal resets and held fraction (channels 22, 23).
        if !pedals.isEmpty {
            let valid = pedals.filter { $0.onset.isFinite && $0.offset.isFinite && $0.offset > $0.onset }
            if !valid.isEmpty {
                var ov = [Double](repeating: 0, count: valid.count)
                for i in 0..<nB {
                    let btI = b[i], ibiI = ibis[i]
                    let tol = pyMax(0.05, 0.20 * ibiI)
                    var resets = 0
                    for p in valid where abs(p.onset - btI) <= tol { resets += 1 }
                    for p in valid where abs(p.offset - btI) <= tol { resets += 1 }
                    feats[i, 22] = Float(pyMin(1.0, Double(resets) / 2.0))
                    let end = btI + ibiI
                    for (k, p) in valid.enumerated() { ov[k] = max(0.0, min(end, p.offset) - max(btI, p.onset)) }
                    feats[i, 23] = Float(pyMin(1.0, numpyPairwiseSum(ov) / pyMax(1e-4, ibiI)))
                }
            }
        }

        // Beat-to-beat chroma cosine similarity at lags 1, 2, 3, 4, 6, 8 (channels 24...29).
        var chromaU = [Double](repeating: 0, count: nB * 12)
        var sq = [Double](repeating: 0, count: 12)
        for i in 0..<nB {
            for c in 0..<12 { sq[c] = chroma[i * 12 + c] * chroma[i * 12 + c] }
            let norm = numpyPairwiseSum(sq).squareRoot()
            if norm > 1e-4 {
                for c in 0..<12 { chromaU[i * 12 + c] = chroma[i * 12 + c] / max(1e-4, norm) }
            }
        }
        for (chOff, lag) in [1, 2, 3, 4, 6, 8].enumerated() where lag < nB {
            var simSum = [Double](repeating: 0, count: nB)
            var simCnt = [Double](repeating: 0, count: nB)
            var dot = [Double](repeating: 0, count: nB - lag)
            for j in 0..<(nB - lag) {
                for c in 0..<12 { sq[c] = chromaU[(j + lag) * 12 + c] * chromaU[j * 12 + c] }
                dot[j] = numpyPairwiseSum(sq)
            }
            for j in 0..<(nB - lag) { simSum[j + lag] += dot[j]; simCnt[j + lag] += 1 }
            for j in 0..<(nB - lag) { simSum[j] += dot[j]; simCnt[j] += 1 }
            for i in 0..<nB {
                feats[i, 24 + chOff] = Float(simCnt[i] > 0 ? simSum[i] / max(1.0, simCnt[i]) : 0.0)
            }
        }

        // Bass root-class change flag (channel 30) and the functional bass arrivals (66...69).
        var lastRoot = -1, lastBassP = -1
        for i in 0..<nB where bassRootPC[i] >= 0 {
            if lastRoot < 0 || bassRootPC[i] != lastRoot { feats[i, 30] = 1 }
            if lastRoot >= 0 {
                let diffPC = ((lastRoot - bassRootPC[i]) % 12 + 12) % 12
                if diffPC == 7 { feats[i, 66] = 1 } else if diffPC == 5 { feats[i, 67] = 1 }
                if lastBassP >= 0 && bassMinPitch[i] >= 0 {
                    if lastBassP - bassMinPitch[i] >= 5 { feats[i, 68] = 1 }
                    feats[i, 69] = Float(clip(Double(bassMinPitch[i] - lastBassP) / 24.0, -1, 1))
                }
            }
            lastRoot = bassRootPC[i]
            if bassMinPitch[i] >= 0 { lastBassP = bassMinPitch[i] }
        }

        expandedFeatures(&feats, ibis: ibis, medIbi: medIbi, chroma: chroma, chromaU: chromaU, accompVec: accompVec,
                         rhythmVec: rhythmVec, ioiHist: ioiHist, distinctOnCnt: distinctOnCnt, preGapSec: preGapSec,
                         offbeatFrac: offbeatFrac, trebMaxPitch: trebMaxPitch)

        // Model 1 pooled summaries (channels 32...47, `_fill_m1_summary_features`).
        if let m1 {
            for i in 0..<nB { feats[i, 32] = 1 }
            let nF = m1.frameCount
            if nF > 0 {
                let ev = m1.eventProbs
                for i in 0..<nB {
                    let c = min(nF - 1, max(0, Int(Int32(roundHalfEven(b[i] * ScorerVocab.frameRateHz)))))
                    let lo = max(0, c - 2), hi = min(nF, c + 3)
                    var mDb = ev[lo * 3 + 2], mBeat = ev[lo * 3 + 1] + ev[lo * 3 + 2]
                    for f in lo..<hi {
                        mDb = max(mDb, ev[f * 3 + 2])
                        mBeat = max(mBeat, ev[f * 3 + 1] + ev[f * 3 + 2])
                    }
                    feats[i, 33] = mDb
                    feats[i, 34] = mBeat
                }
            }
            let nT = m1.tokenCount
            let stride = Double(tokenStride(frames: nF, tokens: nT))
            func tokenRange(_ i: Int) -> (Int, Int) {
                let tLo = max(0, min(nT - 1, Int((b[i] * ScorerVocab.frameRateHz / stride).rounded(.down))))
                let tHi = max(tLo + 1, min(nT, Int(((b[i] + ibis[i]) * ScorerVocab.frameRateHz / stride).rounded(.up))))
                return (tLo, tHi)
            }
            if nT > 0 {
                let gCols = numGroupings
                let grpP = softmax(m1.groupingLogits, cols: gCols)
                for i in 0..<nB {
                    let (tLo, tHi) = tokenRange(i)
                    let mp = meanRows(grpP, cols: gCols, tLo, tHi)
                    for c in 0..<gCols { feats[i, 35 + c] = mp[c] }
                }
                let wCols = numWrittenTS
                let wtsP = softmax(m1.writtenTSLogits, cols: wCols)
                for i in 0..<nB {
                    let (tLo, tHi) = tokenRange(i)
                    let mp = meanRows(wtsP, cols: wCols, tLo, tHi)
                    for (bi, bucket) in writtenTSDenomBuckets.enumerated() {
                        let ids = bucket.filter { $0 < wCols }
                        feats[i, 45 + bi] = ids.isEmpty ? 0 : numpyPairwiseSum(ids.map { mp[$0] })
                    }
                }
            }
            m1SubbeatAndIBIFeatures(&feats, beatsSec: b, ibis: ibis, m1: m1)
        }
        feats.canonicalizeZeros()
        return feats
    }

    /// `_bidirectional_lag_cosine(vecs, lags)`: per row, the mean cosine similarity with the rows `lag`
    /// before and after (row vectors of width `cols`, normalised; zero rows stay zero).
    static func bidirectionalLagCosine(_ vecs: [Double], cols: Int, lags: [Int]) -> [[Float]] {
        let n = cols > 0 ? vecs.count / cols : 0
        var out = [[Float]](repeating: [Float](repeating: 0, count: n), count: lags.count)
        guard n >= 2 else { return out }
        var u = [Double](repeating: 0, count: vecs.count)
        var sq = [Double](repeating: 0, count: cols)
        for r in 0..<n {
            for c in 0..<cols { sq[c] = vecs[r * cols + c] * vecs[r * cols + c] }
            let norm = numpyPairwiseSum(sq).squareRoot()
            if norm > 1e-4 { for c in 0..<cols { u[r * cols + c] = vecs[r * cols + c] / pyMax(1e-4, norm) } }
        }
        for (col, lag) in lags.enumerated() where lag < n {
            var simSum = [Double](repeating: 0, count: n), simCnt = [Double](repeating: 0, count: n)
            var dot = [Double](repeating: 0, count: n - lag)
            for j in 0..<(n - lag) {
                for c in 0..<cols { sq[c] = u[(j + lag) * cols + c] * u[j * cols + c] }
                dot[j] = numpyPairwiseSum(sq)
            }
            for j in 0..<(n - lag) { simSum[j + lag] += dot[j]; simCnt[j + lag] += 1 }
            for j in 0..<(n - lag) { simSum[j] += dot[j]; simCnt[j] += 1 }
            out[col] = (0..<n).map { Float(simCnt[$0] > 0 ? simSum[$0] / pyMax(1.0, simCnt[$0]) : 0.0) }
        }
        return out
    }

    /// `np.percentile(v, q)` with the default linear method (numpy's `_lerp`).
    static func percentile(_ v: [Double], _ q: Double) -> Double {
        let sorted = v.sorted()
        let n = sorted.count
        let virtual = Double(n - 1) * (q / 100.0)
        if virtual >= Double(n - 1) { return sorted[n - 1] }
        if virtual < 0 { return sorted[0] }
        let prev = virtual.rounded(.down)
        let gamma = virtual - prev
        let a = sorted[Int(prev)], b = sorted[Int(prev) + 1]
        let diff = b - a
        return gamma >= 0.5 ? b - diff * (1 - gamma) : a + diff * gamma
    }

    /// The v4 symbolic features 48...65 and 70...89 (`feature_dim >= 96`, `start_beat_index = 0`).
    private static func expandedFeatures(_ feats: inout FloatMatrix, ibis: [Double], medIbi: Double, chroma: [Double],
                                         chromaU: [Double], accompVec: [Double], rhythmVec: [Double], ioiHist: [Double],
                                         distinctOnCnt: [Double], preGapSec: [Double], offbeatFrac: [Double],
                                         trebMaxPitch: [Int]) {
        let nB = feats.rows
        let lags = [1, 2, 3, 4, 6, 8, 12, 16]
        // 48...55: accompaniment contour (centred per piece; `np.mean(axis=0)` sums rows in order).
        var colMean = [Double](repeating: 0, count: 8)
        for r in 0..<nB { for c in 0..<8 { colMean[c] += accompVec[r * 8 + c] } }
        for c in 0..<8 { colMean[c] /= Double(nB) }
        let accC = (0..<(nB * 8)).map { accompVec[$0] - colMean[$0 % 8] }
        for (k, col) in bidirectionalLagCosine(accC, cols: 8, lags: lags).enumerated() {
            for i in 0..<nB { feats[i, 48 + k] = col[i] }
        }
        // 56...63: rhythm histogram; 64...65: chroma at lags 12 and 16.
        for (k, col) in bidirectionalLagCosine(rhythmVec, cols: 8, lags: lags).enumerated() {
            for i in 0..<nB { feats[i, 56 + k] = col[i] }
        }
        for (k, col) in bidirectionalLagCosine(chroma, cols: 12, lags: [12, 16]).enumerated() {
            for i in 0..<nB { feats[i, 64 + k] = col[i] }
        }

        // 70...73: pre-beat rest, gap ratio, opening pickup candidates, opening decay.
        for i in 0..<nB {
            let gapRatio = preGapSec[i] / pyMax(0.08, ibis[i])
            feats[i, 70] = gapRatio >= 0.45 ? 1 : 0
            feats[i, 71] = Float(clip(gapRatio / 2.0, 0, 1))
        }
        for i in 0..<min(4, nB - 1) {
            // float32 arithmetic and comparisons (the Python literals are weak scalars).
            if feats[i, 9] < feats[i + 1, 9] - Float(0.08) || (feats[i, 5] < Float(0.05) && feats[i + 1, 5] > Float(0.20)) {
                feats[i, 72] = 1
            }
        }
        for i in 0..<nB { feats[i, 73] = Float(exp(-(Double(i) + 0.0) / 4.0)) }

        // 74...81: quantised IOI entropy (local ±2 beats and whole piece) times the IBI percentiles.
        let logIbiAbs = ibis.map { clip(log2($0 / 0.625) / 2.5, -1.2, 1.2) }
        let p10 = percentile(logIbiAbs, 10), p50 = percentile(logIbiAbs, 50), p90 = percentile(logIbiAbs, 90)
        let invLog8 = 1.0 / log(8.0)
        func entropy(_ p: [Double]) -> Double {
            numpyPairwiseSum(p.map { $0 > 1e-9 ? $0 * log(pyMax(1e-9, $0)) : 0.0 })
        }
        var cs = [Double](repeating: 0, count: (nB + 1) * 8)
        for r in 0..<nB { for c in 0..<8 { cs[(r + 1) * 8 + c] = cs[r * 8 + c] + ioiHist[r * 8 + c] } }
        var pieceH = [Double](repeating: 0, count: 8)
        for r in 0..<nB { for c in 0..<8 { pieceH[c] += ioiHist[r * 8 + c] } }
        let pieceTot = pyMax(1.0, numpyPairwiseSum(pieceH))
        // v0.4.2 clips the entropies before they are multiplied by the median IBI.
        let pieceEnt = clip(-entropy(pieceH.map { $0 / pieceTot }) * invLog8, 0, 1)
        let meanDOn = numpyPairwiseSum(distinctOnCnt) / Double(nB)
        for i in 0..<nB {
            let lo = max(0, i - 2), hi = min(nB, i + 3)
            let winH = (0..<8).map { cs[hi * 8 + $0] - cs[lo * 8 + $0] }
            let winTot = pyMax(1.0, numpyPairwiseSum(winH))
            let locEnt = clip(-entropy(winH.map { $0 / winTot }) * invLog8, 0, 1)
            feats[i, 74] = Float(locEnt)
            feats[i, 75] = Float(pieceEnt)
            feats[i, 76] = Float(p10)
            feats[i, 77] = Float(p50)
            feats[i, 78] = Float(p90)
            feats[i, 79] = Float(clip(locEnt * p50, -1.5, 1.5))
            feats[i, 80] = Float(clip(pieceEnt * p50, -1.5, 1.5))
            feats[i, 81] = Float(clip(log2(medIbi / 0.625) * (meanDOn - 2.0) / 4.0, -1.5, 1.5))
        }

        // 82...85: neighbour contrasts of note count, bass velocity, chord size and agogic length.
        if nB >= 2 {
            for (dst, src) in [(82, 4), (83, 8), (84, 10), (85, 13)] {
                let v = (0..<nB).map { Double(feats[$0, src]) }
                for i in 0..<nB {
                    let left = v[max(0, i - 1)], right = v[min(nB - 1, i + 1)]
                    feats[i, dst] = Float(clip(v[i] - 0.5 * (left + right), -1.5, 1.5))
                }
            }
        }
        // 86...87: chroma novelty against the previous beat and across two-beat halves.
        var sq = [Double](repeating: 0, count: 12)
        if nB >= 2 {
            for i in 1..<nB {
                for c in 0..<12 { sq[c] = chromaU[i * 12 + c] * chromaU[(i - 1) * 12 + c] }
                feats[i, 86] = Float(clip(1.0 - numpyPairwiseSum(sq), 0, 1))
            }
        }
        if nB >= 4 {
            for j in 0..<(nB - 3) {
                let prev2 = (0..<12).map { chroma[j * 12 + $0] + chroma[(j + 1) * 12 + $0] }
                let next2 = (0..<12).map { chroma[(j + 2) * 12 + $0] + chroma[(j + 3) * 12 + $0] }
                let pn = numpyPairwiseSum(prev2.map { $0 * $0 }).squareRoot()
                let nn = numpyPairwiseSum(next2.map { $0 * $0 }).squareRoot()
                var c2 = 1.0
                if pn > 1e-4 && nn > 1e-4 {
                    for c in 0..<12 { sq[c] = prev2[c] * next2[c] }
                    c2 = numpyPairwiseSum(sq) / (pn * nn)
                }
                feats[j + 2, 87] = Float(clip(1.0 - c2, 0, 1))
            }
        }
        // 88: off-beat onset fraction; 89: melody (top treble pitch) step.
        var lastTP = -1
        for i in 0..<nB {
            feats[i, 88] = Float(clip(offbeatFrac[i], 0, 1))
            if trebMaxPitch[i] >= 0 {
                if lastTP >= 0 { feats[i, 89] = Float(clip(Double(trebMaxPitch[i] - lastTP) / 12.0, -1, 1)) }
                lastTP = trebMaxPitch[i]
            }
        }
    }

    /// `ibi_sec_to_bin`: the nearest of the 49 log-spaced IBI bins (float32 centres) to an IBI.
    static func ibiSecToBin(_ ibiSec: Double) -> Int {
        let first = Double(Float(0.625 * pow(2.0, -24.0 / 12.0))), last = Double(Float(0.625 * pow(2.0, 24.0 / 12.0)))
        let val = pyMax(first, pyMin(last, ibiSec))
        let idx = Int(roundHalfEven(24.0 + 12.0 * log2(val / 0.625)))
        return max(0, min(ScorerVocab.numIBIBins - 1, idx))
    }

    /// The v4 Model 1 summaries 90...95: sub-beat probabilities at the half, thirds and on the beat,
    /// and the incoming-IBI support at 1x, 0.5x and 2x the beat's incoming interval.
    private static func m1SubbeatAndIBIFeatures(_ feats: inout FloatMatrix, beatsSec b: [Double], ibis: [Double],
                                                m1: BeatMetreM1Inputs) {
        let nB = b.count, fps = ScorerVocab.frameRateHz
        @inline(__always) func clip01(_ v: Float) -> Float { numpyClip(v, 0, 1) }
        let sb = m1.subbeatProbs
        let nSB = sb.count
        if nSB > 0 {
            func frame(_ t: Double) -> Int { max(0, min(nSB - 1, Int(roundHalfEven(t * fps)))) }
            for i in 0..<nB {
                let bt = b[i], dS = ibis[i]
                let fOn = frame(bt), fMid = frame(bt + 0.5 * dS), f13 = frame(bt + dS / 3.0), f23 = frame(bt + 2.0 * dS / 3.0)
                feats[i, 90] = clip01(sb[fMid])
                feats[i, 91] = Float(0.5) * (clip01(sb[f13]) + clip01(sb[f23]))
                feats[i, 92] = clip01(sb[fOn])
            }
        }
        let nBins = ScorerVocab.numIBIBins
        let nIB = m1.ibiProbs.count / nBins
        if nIB > 0 && nB >= 2 {
            for i in 1..<nB {
                let fC = max(0, min(nIB - 1, Int(roundHalfEven(b[i] * fps))))
                let k1x = ibiSecToBin(pyMax(0.08, b[i] - b[i - 1]))
                for (col, k) in [(93, k1x), (94, max(0, k1x - 12)), (95, min(nBins - 1, k1x + 12))] {
                    var s: Float = -0.0
                    for kk in max(0, k - 1)..<min(nBins, k + 2) { s += m1.ibiProbs[fC * nBins + kk] }
                    feats[i, col] = clip01(s)
                }
            }
        }
    }

    // MARK: - Prediction

    /// Window start beats (`predict_beat_metre`): one window up to 1024 beats, else hop 512.
    static func windowStarts(beatCount nB: Int) -> [Int] {
        if nB <= maxBeats { return [0] }
        var starts = Array(Swift.stride(from: 0, to: max(1, nB - maxBeats + 1), by: max(1, maxBeats / 2)))
        if starts[starts.count - 1] + maxBeats < nB { starts.append(max(0, nB - maxBeats)) }
        return starts
    }

    /// The `[1024, 48]` network input and `[1024]` valid mask of the window starting at beat `start`.
    static func window(_ feats: FloatMatrix, start: Int) -> (x: [Float], mask: [Float]) {
        let d = featureDim
        let ln = min(feats.rows, start + maxBeats) - start
        var x = [Float](repeating: 0, count: maxBeats * d)
        var mask = [Float](repeating: 0, count: maxBeats)
        x.replaceSubrange(0..<(ln * d), with: feats.values[(start * d)..<((start + ln) * d)])
        for k in 0..<ln { mask[k] = 1 }
        return (x, mask)
    }

    /// `predict_beat_metre(model, notes, pedals, beats_sec, m1_preds)`: features, windows of 1024 beats
    /// (Hann-stitched when longer), and sigmoid/softmax post-processing. `runWindow` runs the network on
    /// one window (`x_beats` `[1024, 48]`, `valid_mask` `[1024]`) and returns its raw outputs.
    static func predict(notes: [ScorerNote], pedals: [ScorerPedal], beatsSec: [Double], m1: BeatMetreM1Inputs?,
                        runWindow: (_ x: [Float], _ mask: [Float]) throws -> BeatMetreWindowOutputs) rethrows -> BeatMetrePredictions {
        let feats = extractBeatSyncFeatures(notes: notes, pedals: pedals, beatsSec: beatsSec, m1: m1)
        return try predict(features: feats, runWindow: runWindow)
    }

    /// `predict_beat_metre` from precomputed features.
    static func predict(features feats: FloatMatrix,
                        runWindow: (_ x: [Float], _ mask: [Float]) throws -> BeatMetreWindowOutputs) rethrows -> BeatMetrePredictions {
        let nB = feats.rows
        let nG = numGroupings, nW = numWrittenTS
        guard nB > 0 else {
            return BeatMetrePredictions(beatCount: 0, downbeatLogits: [], downbeatProbs: [], groupingLogits: [],
                                        groupingProbs: [], writtenTSLogits: [], writtenTSProbs: [], octaveLogits: [], octaveProbs: [])
        }
        let starts = windowStarts(beatCount: nB)
        let hann = hanning(maxBeats).map { max(0.05, $0) }
        var accDb = [Double](repeating: 0, count: nB)
        var accGrp = [Double](repeating: 0, count: nB * nG)
        var accWts = [Double](repeating: 0, count: nB * nW)
        var accOct = [Double](repeating: 0, count: nB * 3)
        var accW = [Double](repeating: 0, count: nB)

        for s in starts {
            let (x, mask) = window(feats, start: s)
            let out = try runWindow(x, mask)
            let ln = min(maxBeats, nB - s)
            for k in 0..<ln {
                var w = starts.count == 1 ? 1.0 : hann[k]
                if s == 0 { w = max(w, 0.5) }
                if s + ln >= nB { w = max(w, 0.5) }
                let i = s + k
                accDb[i] += Double(out.downbeatLogits[k]) * w
                for c in 0..<nG { accGrp[i * nG + c] += Double(out.groupingLogits[k * nG + c]) * w }
                for c in 0..<nW { accWts[i * nW + c] += Double(out.writtenTSLogits[k * nW + c]) * w }
                for c in 0..<3 { accOct[i * 3 + c] += Double(out.octaveLogits[k * 3 + c]) * w }
                accW[i] += w
            }
        }

        var dbLg = [Float](repeating: 0, count: nB)
        var grpLg = [Float](repeating: 0, count: nB * nG)
        var wtsLg = [Float](repeating: 0, count: nB * nW)
        var octLg = [Float](repeating: 0, count: nB * 3)
        var dbP = [Float](repeating: 0, count: nB)
        for i in 0..<nB {
            let ws = max(accW[i], 1e-6)
            dbLg[i] = Float(accDb[i] / ws)
            for c in 0..<nG { grpLg[i * nG + c] = Float(accGrp[i * nG + c] / ws) }
            for c in 0..<nW { wtsLg[i * nW + c] = Float(accWts[i * nW + c] / ws) }
            for c in 0..<3 { octLg[i * 3 + c] = Float(accOct[i * 3 + c] / ws) }
            dbP[i] = Float(1.0 / (1.0 + exp(-clip(Double(dbLg[i]), -30.0, 30.0))))
        }
        return BeatMetrePredictions(
            beatCount: nB,
            downbeatLogits: dbLg, downbeatProbs: dbP,
            groupingLogits: grpLg, groupingProbs: softmax(grpLg, cols: nG),
            writtenTSLogits: wtsLg, writtenTSProbs: softmax(wtsLg, cols: nW),
            octaveLogits: octLg, octaveProbs: softmax(octLg, cols: 3))
    }

    // MARK: - Refinement

    /// `_extract_beat_ts_change_peaks(beats_sec, m1_preds)`: per-beat max of Model 1 `ts_change_probs`
    /// within ±0.20 s (0.02 everywhere without them).
    static func beatTSChangePeaks(beatsSec: [Double], m1: BeatMetreM1Inputs?) -> [Double] {
        let nB = beatsSec.count
        guard let m1, !m1.tsChangeProbs.isEmpty else { return [Double](repeating: 0.02, count: nB) }
        let chg = m1.tsChangeProbs
        let nTok = chg.count
        let tokHop = Double(tokenStride(frames: m1.frameCount, tokens: nTok)) / ScorerVocab.frameRateHz
        let rad = max(2, Int(roundHalfEven(0.20 / pyMax(1e-4, tokHop))))
        return beatsSec.map { bt in
            let c = Int(roundHalfEven(bt / tokHop))
            let lo = max(0, c - rad), hi = min(nTok, c + rad + 1)
            guard hi > lo else { return 0.01 }
            var m = Double(chg[lo])
            for k in lo..<hi where Double(chg[k]) > m { m = Double(chg[k]) }
            return clip(m, 0.0, 1.0)
        }
    }

    /// `refine_grid_with_beat_metre(grid, bm_preds, m1_preds=m1, **config)`: the best of three bar/metre
    /// hypotheses under one objective (constant metre, the incoming grid, a dwell- and
    /// `ts_change`-boundary-gated bar-phase Viterbi), then a dwell-gated bar-level written-TS Viterbi
    /// per grouping run.
    static func refineGrid(_ grid: BeatGrid, predictions bm: BeatMetrePredictions, m1: BeatMetreM1Inputs?,
                           config cfg: BeatMetreRefinerConfig) -> BeatGrid {
        let beats = grid.beatsSec
        let nB = beats.count
        if nB < 2 || bm.downbeatLogits.count != nB { return grid }
        let nGrp = numGroupings, nW = numWrittenTS
        let bpbOf = ScorerVocab.pulseGroupingBeatsPerBar

        var logDb = [Double](repeating: 0, count: nB), logNotDb = [Double](repeating: 0, count: nB)
        for i in 0..<nB {
            let p = clip(Double(bm.downbeatProbs[i]), 1e-5, 1.0 - 1e-5)
            logDb[i] = log(p)
            logNotDb[i] = log(1.0 - p)
        }
        let grpLp = logSoftmax(bm.groupingLogits, cols: nGrp)

        // Per-beat Model 1 ts_change peak and the boundary-gated metre switch cost.
        let tsChg = beatTSChangePeaks(beatsSec: beats, m1: m1)
        let effSwitchCost = tsChg.map { max(6.0, cfg.metreChangeCost - cfg.boundaryBonus * log(max($0, 0.01) / 0.05)) }

        // Flat (grouping, phase) state table.
        var states: [(g: Int, ph: Int)] = []
        var stateIndex: [Int: [Int]] = [:]
        var dbState: [Int: Int] = [:], eobState: [Int: Int] = [:]
        for g in dpGroupings {
            let bpb = bpbOf[g]
            var idx: [Int] = []
            for ph in 0..<bpb {
                if ph == 0 { dbState[g] = states.count }
                if ph == bpb - 1 { eobState[g] = states.count }
                idx.append(states.count)
                states.append((g, ph))
            }
            stateIndex[g] = idx
        }
        let nS = states.count
        var em = [Double](repeating: 0, count: nB * nS)
        for (si, s) in states.enumerated() {
            for i in 0..<nB {
                em[i * nS + si] = cfg.groupingWeight * grpLp[i * nGrp + s.g]
                    + cfg.downbeatWeight * (s.ph == 0 ? logDb[i] : logNotDb[i])
            }
        }

        // 1. Best constant metre (grouping, phase of beat 0) over the whole piece.
        var constSc = -1e18, constG = dpGroupings[0], constPh0 = 0
        var tmp = [Double](repeating: 0, count: nB)
        for g in dpGroupings {
            let bpb = bpbOf[g]
            for i in 0..<nB { tmp[i] = cfg.groupingWeight * grpLp[i * nGrp + g] }
            let gSum = numpyPairwiseSum(tmp)
            for ph0 in 0..<bpb {
                for i in 0..<nB { tmp[i] = cfg.downbeatWeight * ((i + ph0) % bpb == 0 ? logDb[i] : logNotDb[i]) }
                let sc = gSum + numpyPairwiseSum(tmp)
                if sc > constSc {
                    constSc = sc
                    constG = g
                    constPh0 = ph0
                }
            }
        }
        let constBpb = bpbOf[constG]
        var constDbs = (0..<nB).filter { ($0 + constPh0) % constBpb == 0 }
        if constDbs.isEmpty { constDbs = [0] }
        let constBarGroupings = [Int](repeating: constG, count: constDbs.count)

        // 2. The incoming grid under the same objective.
        var incValid = false, incSc = -1e18
        var incDbs: [Int] = [], incBarGroupings: [Int] = []
        if !grid.downbeatIndices.isEmpty && !grid.metreSegments.isEmpty {
            let raw = Set(grid.downbeatIndices.filter { 0 <= $0 && $0 < nB }).sorted()
            if !raw.isEmpty {
                incValid = true
                incDbs = raw
                let dbSet = Set(raw)
                let incG = (0..<nB).map { max(0, min(nGrp - 1, grid.segment(atBeat: $0).pulseGroupingID)) }
                incSc = 0.0
                var prevDb = -1
                for i in 0..<nB {
                    let isDb = dbSet.contains(i)
                    incSc += cfg.groupingWeight * grpLp[i * nGrp + incG[i]] + cfg.downbeatWeight * (isDb ? logDb[i] : logNotDb[i])
                    if i > 0 && incG[i] != incG[i - 1] { incSc -= effSwitchCost[i] }
                    if isDb {
                        if prevDb >= 0 && i - prevDb != bpbOf[incG[prevDb]] { incSc -= 9.0 }
                        prevDb = i
                    }
                }
                incBarGroupings = incDbs.map { incG[$0] }
            }
        }

        // 3. Dwell- and boundary-gated bar-phase Viterbi over (state, dwell bars 0...dwellCap).
        // Dwell 0: pickup before the first bar; 1...dwellCap: bars completed in the current grouping.
        let dwellCap = max(1, cfg.minDwellBars)
        let nD = dwellCap + 1
        var dpPrev = [Double](repeating: -1e18, count: nS * nD)
        var dpCur = dpPrev
        var bp = [Int32](repeating: 0, count: nB * nS * nD)
        for (si, s) in states.enumerated() { dpPrev[si * nD + (s.ph == 0 ? 1 : 0)] = em[si] }
        let nonDbPairs: [(s: Int, prev: Int)] = states.indices.compactMap { si in
            states[si].ph > 0 ? (si, stateIndex[states[si].g]![states[si].ph - 1]) : nil
        }
        for i in 1..<nB {
            for k in dpCur.indices { dpCur[k] = -1e18 }
            let row = i * nS * nD
            // (a) Within-bar continuation keeps the dwell count.
            for (si, ps) in nonDbPairs {
                let e = em[i * nS + si]
                for d in 0..<nD {
                    dpCur[si * nD + d] = dpPrev[ps * nD + d] + e
                    bp[row + si * nD + d] = Int32(ps * nD + d)
                }
            }
            // (b) Next bar in the same grouping: dwell + 1, saturating at dwellCap.
            for g in dpGroupings {
                let dbS = dbState[g]!, eobS = eobState[g]!
                let e = em[i * nS + dbS]
                if dwellCap >= 2 {
                    for d in 1..<dwellCap {
                        dpCur[dbS * nD + d] = dpPrev[eobS * nD + d - 1] + e
                        bp[row + dbS * nD + d] = Int32(eobS * nD + d - 1)
                    }
                }
                let sDm1 = dpPrev[eobS * nD + dwellCap - 1], sD = dpPrev[eobS * nD + dwellCap]
                if sD >= sDm1 {
                    dpCur[dbS * nD + dwellCap] = sD + e
                    bp[row + dbS * nD + dwellCap] = Int32(eobS * nD + dwellCap)
                } else {
                    dpCur[dbS * nD + dwellCap] = sDm1 + e
                    bp[row + dbS * nD + dwellCap] = Int32(eobS * nD + dwellCap - 1)
                }
            }
            // (c) Grouping switch at a bar line into dwell 1 (any dwell on a strong ts_change peak,
            // else only after a full dwell and with room for another one).
            let strong = tsChg[i] >= cfg.strongBoundaryThresh
            let sw = effSwitchCost[i]
            let remBeats = nB - i
            for gNew in dpGroupings {
                if !strong && remBeats < dwellCap * bpbOf[gNew] { continue }
                let dbS = dbState[gNew]!
                let e = em[i * nS + dbS]
                var bestSw = -1e18, bestSwFlat = 0
                for gPrev in dpGroupings where gPrev != gNew {
                    let eob = eobState[gPrev]!
                    var dPrev = dwellCap
                    if strong {
                        dPrev = 1
                        for d in 2..<nD where dpPrev[eob * nD + d] > dpPrev[eob * nD + dPrev] { dPrev = d }
                    }
                    let cand = dpPrev[eob * nD + dPrev] - sw
                    if cand > bestSw {
                        bestSw = cand
                        bestSwFlat = eob * nD + dPrev
                    }
                }
                let total = bestSw + e
                if total > dpCur[dbS * nD + 1] {
                    dpCur[dbS * nD + 1] = total
                    bp[row + dbS * nD + 1] = Int32(bestSwFlat)
                }
            }
            swap(&dpPrev, &dpCur)
        }
        var bestFlat = 0
        for k in 1..<(nS * nD) where dpPrev[k] > dpPrev[bestFlat] { bestFlat = k }
        let dpSc = dpPrev[bestFlat]
        var dpPath = [Int](repeating: 0, count: nB)
        var cur = bestFlat
        for i in stride(from: nB - 1, through: 0, by: -1) {
            let s = cur / nD
            dpPath[i] = s
            if i > 0 { cur = Int(bp[i * nS * nD + s * nD + cur % nD]) }
        }
        var dpDbs: [Int] = [], dpBarGroupings: [Int] = []
        for (i, si) in dpPath.enumerated() where states[si].ph == 0 {
            dpDbs.append(i)
            dpBarGroupings.append(states[si].g)
        }
        if dpDbs.isEmpty {
            dpDbs = [0]
            dpBarGroupings = [states[dpPath[0]].g]
        }

        // Winner among constant metre, incoming grid and the gated Viterbi.
        var bestSc = constSc
        var downbeats = constDbs, barGroupings = constBarGroupings
        if incValid && incSc > bestSc + 1e-6 {
            bestSc = incSc
            downbeats = incDbs
            barGroupings = incBarGroupings
        }
        if dpSc > bestSc + 1e-6 {
            bestSc = dpSc
            downbeats = dpDbs
            barGroupings = dpBarGroupings
        }

        // Bar-level written-TS Viterbi over compatible signatures per contiguous grouping run, with a
        // minimum dwell, ts_change boundary gating and a constant-TS alternative.
        let bmWtsLp = logSoftmax(bm.writtenTSLogits, cols: nW)
        var m1WtsLp: [Double]? = nil
        var m1TokStride = ScorerVocab.m1Stride
        if let m1, !m1.writtenTSLogits.isEmpty {
            m1WtsLp = logSoftmax(m1.writtenTSLogits, cols: nW)
            m1TokStride = tokenStride(frames: m1.frameCount, tokens: m1.writtenTSLogits.count / nW)
        }

        let numBars = downbeats.count
        var runs: [(s: Int, e: Int, g: Int)] = []
        var curG = barGroupings[0], curS = 0
        for bar in 1..<max(1, numBars) where barGroupings[bar] != curG {
            runs.append((curS, bar, curG))
            curS = bar
            curG = barGroupings[bar]
        }
        runs.append((curS, numBars, curG))

        let wCap = max(1, cfg.writtenTSMinDwellBars)
        var segments: [MetreSegment] = []
        for run in runs {
            let compat = ScorerVocab.compatibleWrittenTSIDs(run.g)
            if compat.count == 1 {
                segments.append(MetreSegment(startBar: run.s, endBar: run.e, pulseGroupingID: run.g, writtenTSID: compat[0],
                                             quartersPerBeat: ScorerVocab.writtenTSQuartersPerBeat(compat[0], grouping: run.g),
                                             runnerUpTSID: nil, tsMargin: 10.0))
                continue
            }
            let nRun = run.e - run.s, nC = compat.count
            var barLp = [Double](repeating: 0, count: nRun * nC)
            var barChg = [Double](repeating: 0, count: nRun)
            for bi in 0..<nRun {
                let bAbs = run.s + bi
                let iLo = downbeats[bAbs]
                let iHi = bAbs + 1 < numBars ? downbeats[bAbs + 1] : nB
                barChg[bi] = tsChg[iLo]
                var mlp = meanRows(bmWtsLp, cols: nW, iLo, max(iLo + 1, iHi))
                if let m1Lp = m1WtsLp {
                    let nTok = m1Lp.count / nW
                    let tbS = beats[iLo]
                    let tbE = iHi < nB ? beats[iHi] : beats[nB - 1] + 0.5
                    let tLo = max(0, min(nTok - 1, Int(roundHalfEven(tbS * ScorerVocab.frameRateHz / Double(m1TokStride)))))
                    let tHi = max(tLo + 1, min(nTok, Int(roundHalfEven(tbE * ScorerVocab.frameRateHz / Double(m1TokStride)))))
                    let m1Bar = meanRows(m1Lp, cols: nW, tLo, tHi)
                    for c in 0..<nW { mlp[c] = cfg.bmWTSWeight * mlp[c] + (1.0 - cfg.bmWTSWeight) * m1Bar[c] }
                }
                for (ci, w) in compat.enumerated() { barLp[bi * nC + ci] = mlp[w] }
            }

            // Constant written TS over the run (`np.sum(bar_lp, axis=0)`, sequential over bars).
            var constW = [Double](repeating: 0, count: nC)
            for bi in 0..<nRun { for ci in 0..<nC { constW[ci] += barLp[bi * nC + ci] } }
            var bestConstCi = 0
            for ci in 1..<nC where constW[ci] > constW[bestConstCi] { bestConstCi = ci }
            let bestConstWSc = constW[bestConstCi]

            // Dwell-gated Viterbi over (written TS, dwell index 0...wCap-1).
            let effWCost = barChg.map { max(4.0, cfg.writtenTSChangeCost - 0.5 * cfg.boundaryBonus * log(max($0, 0.01) / 0.05)) }
            var wPrev = [Double](repeating: -1e18, count: nC * wCap)
            var wCur = wPrev
            var bpW = [Int32](repeating: 0, count: nRun * nC * wCap)
            for ci in 0..<nC { wPrev[ci * wCap] = barLp[ci] }
            for bi in Swift.stride(from: 1, to: nRun, by: 1) {
                for k in wCur.indices { wCur[k] = -1e18 }
                let row = bi * nC * wCap
                let strongW = barChg[bi] >= cfg.strongBoundaryThresh
                let wPen = effWCost[bi]
                let remBars = nRun - bi
                // Continue the same written TS.
                for ci in 0..<nC {
                    let e = barLp[bi * nC + ci]
                    if wCap >= 2 {
                        for d in Swift.stride(from: 1, to: wCap - 1, by: 1) {
                            wCur[ci * wCap + d] = wPrev[ci * wCap + d - 1] + e
                            bpW[row + ci * wCap + d] = Int32(ci * wCap + d - 1)
                        }
                        let sDm1 = wPrev[ci * wCap + wCap - 2], sD = wPrev[ci * wCap + wCap - 1]
                        if sD >= sDm1 {
                            wCur[ci * wCap + wCap - 1] = sD + e
                            bpW[row + ci * wCap + wCap - 1] = Int32(ci * wCap + wCap - 1)
                        } else {
                            wCur[ci * wCap + wCap - 1] = sDm1 + e
                            bpW[row + ci * wCap + wCap - 1] = Int32(ci * wCap + wCap - 2)
                        }
                    } else {
                        wCur[ci] = wPrev[ci] + e
                        bpW[row + ci] = Int32(ci)
                    }
                }
                // Switch written TS into dwell index 0.
                if strongW || remBars >= wCap {
                    for ci in 0..<nC {
                        let e = barLp[bi * nC + ci]
                        var bestSw = -1e18, bestSwFlat = 0
                        for pi in 0..<nC where pi != ci {
                            var pDi = wCap - 1
                            if strongW {
                                pDi = 0
                                for d in 1..<wCap where wPrev[pi * wCap + d] > wPrev[pi * wCap + pDi] { pDi = d }
                            }
                            let cand = wPrev[pi * wCap + pDi] - wPen
                            if cand > bestSw {
                                bestSw = cand
                                bestSwFlat = pi * wCap + pDi
                            }
                        }
                        let total = bestSw + e
                        if total > wCur[ci * wCap] {
                            wCur[ci * wCap] = total
                            bpW[row + ci * wCap] = Int32(bestSwFlat)
                        }
                    }
                }
                swap(&wPrev, &wCur)
            }
            var bestWFlat = 0
            for k in 1..<(nC * wCap) where wPrev[k] > wPrev[bestWFlat] { bestWFlat = k }
            var dec = [Int](repeating: bestConstCi, count: nRun)
            if wPrev[bestWFlat] > bestConstWSc + 1e-6 {
                var cw = bestWFlat
                for bi in stride(from: nRun - 1, through: 0, by: -1) {
                    let ci = cw / wCap
                    dec[bi] = ci
                    if bi > 0 { cw = Int(bpW[bi * nC * wCap + ci * wCap + cw % wCap]) }
                }
            }

            var subS = 0
            for bi in 1...nRun where bi == nRun || dec[bi] != dec[subS] {
                let wIdx = dec[subS]
                let bestW = compat[wIdx]
                let subMeans = meanRows(barLp, cols: nC, subS, bi)
                let bestScW = subMeans[wIdx]
                // Python: sorted(((score, ts_id) ...), reverse=True)[0] = max by (score, ts_id).
                var runnerSc = 0.0, runnerW = -1
                for j in 0..<nC where j != wIdx {
                    if runnerW < 0 || subMeans[j] > runnerSc || (subMeans[j] == runnerSc && compat[j] > runnerW) {
                        runnerSc = subMeans[j]
                        runnerW = compat[j]
                    }
                }
                segments.append(MetreSegment(startBar: run.s + subS, endBar: run.s + bi, pulseGroupingID: run.g,
                                             writtenTSID: bestW,
                                             quartersPerBeat: ScorerVocab.writtenTSQuartersPerBeat(bestW, grouping: run.g),
                                             runnerUpTSID: runnerW, tsMargin: bestScW - runnerSc))
                subS = bi
            }
        }

        // Whole-piece octave diagnostic.
        let octP = bm.octaveProbs.map { Double($0) }
        let means: [Double] = octP.withUnsafeBufferPointer { buf in
            (0..<3).map { c in numpyPairwiseSum(buf, c, nB, stride: 3) / Double(nB) }
        }
        let pHalf = means[0], pOne = means[1], pDbl = means[2]
        var recScale = 1.0
        if pHalf > 0.65 && pHalf > pOne + 0.25 {
            recScale = 2.0
        } else if pDbl > 0.65 && pDbl > pOne + 0.25 {
            recScale = 0.5
        }
        var debug = grid.debug
        debug["bm_octave_p_half"] = pHalf
        debug["bm_octave_p_1x"] = pOne
        debug["bm_octave_p_double"] = pDbl
        debug["bm_recommended_octave_scale"] = recScale
        debug["bm_const_score"] = constSc
        debug["bm_incoming_score"] = incValid ? incSc : .nan
        debug["bm_dp_score"] = dpSc
        debug["bm_num_segments"] = Double(segments.count)

        let ibis = (0..<(nB - 1)).map { beats[$0 + 1] - beats[$0] }
        let bpm = 60.0 / pyMax(numpyMedian(ibis), 1e-3)
        var refined = BeatGrid(beatsSec: beats, downbeatIndices: downbeats, metreSegments: segments,
                               pickupBeats: downbeats[0], tempoBPMMedian: bpm, beatConfidences: grid.beatConfidences,
                               dpScore: grid.dpScore, numCandidates: grid.numCandidates)
        refined.debug = debug
        return refined
    }
}
