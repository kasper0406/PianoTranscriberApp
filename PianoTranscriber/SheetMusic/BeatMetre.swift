//
//  BeatMetre.swift
//  PianoTranscriber
//
//  BeatMetreTransformer glue, ported from midi-to-score v0.1.0 `scorer/m2/beat_metre_nnx.py`
//  (`extract_beat_sync_features`, `predict_beat_metre`, `refine_grid_with_beat_metre`) and
//  `scorer/m2/eval_m2.py` (`_compute_bm_candidate_score`). The network itself runs in Core ML;
//  the caller passes a closure that runs one 1024-beat window. Arithmetic follows numpy's dtypes
//  and summation order so the results are bit-identical to the Python reference.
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

    @inline(__always) private static func clip(_ v: Double, _ lo: Double, _ hi: Double) -> Double { min(max(v, lo), hi) }
    /// Python's built-in `min(a, b)`.
    @inline(__always) private static func pyMin(_ a: Double, _ b: Double) -> Double { b < a ? b : a }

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

    /// `extract_beat_sync_features(notes, pedals, beats_sec, m1_preds)`: `[N_beats, 48]` per-beat features.
    /// `notes`/`pedals` are the trimmed, sanitized, sorted work notes; `m1` the stitched Model 1 emissions.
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

        if !validNotes.isEmpty {
            // Stable argsort by onset (mergesort).
            let order = validNotes.indices.sorted { x, y in
                validNotes[x].onset < validNotes[y].onset || (validNotes[x].onset == validNotes[y].onset && x < y)
            }
            let onS = order.map { validNotes[$0].onset }
            let durS = order.map { i -> Double in
                let n = validNotes[i]
                let off = n.offset.isFinite ? n.offset : n.onset + 0.1
                return max(0.02, off - n.onset)
            }
            let pitS = order.map { validNotes[$0].pitch }
            let velS = order.map { Double(min(127, max(1, validNotes[$0].velocity))) / 127.0 }

            let binCenters = [0.0, 0.25, 0.5, 0.75]
            let terCenters = [0.0, 1.0 / 3.0, 2.0 / 3.0]

            for i in 0..<nB {
                let ibiI = ibis[i], btI = b[i]
                let lo = searchSortedLeft(onS, btI - 0.08 * ibiI)
                let hi = searchSortedLeft(onS, btI + 0.92 * ibiI)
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
                var chordCount = 0
                for k in seg {
                    let dist = abs(onS[k] - btI)
                    if dist <= nearTol {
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
                var minP = Int.max, minBass = Int.max
                for k in seg {
                    let cw = velS[k] * clip((durS[k] / ibiI).squareRoot(), 0.3, 2.0)
                    chroma[i * 12 + pitS[k] % 12] += cw
                    minP = min(minP, pitS[k])
                    if pitS[k] < 55 { minBass = min(minBass, pitS[k]) }
                }
                feats[i, 31] = Float(clip((Double(minP) - 21.0) / 87.0, 0, 1))
                if minBass != Int.max { bassRootPC[i] = minBass % 12 }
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

        // Bass root-class change flag (channel 30).
        var lastRoot = -1
        for i in 0..<nB where bassRootPC[i] >= 0 {
            if lastRoot < 0 || bassRootPC[i] != lastRoot { feats[i, 30] = 1 }
            lastRoot = bassRootPC[i]
        }

        // Model 1 pooled summaries (channels 32...47).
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
            let stride = Double(ScorerVocab.m1Stride)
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
        }
        return feats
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

    /// `refine_grid_with_beat_metre(grid, bm_preds, m1_preds=m1)` with its default weights: exact bar-phase
    /// Viterbi over pulse groupings, then a bar-level written-TS Viterbi per grouping run.
    static func refineGrid(_ grid: BeatGrid, predictions bm: BeatMetrePredictions, m1: BeatMetreM1Inputs?,
                           metreChangeCost: Double = 35.0, writtenTSChangeCost: Double = 18.0,
                           groupingWeight: Double = 1.0, downbeatWeight: Double = 1.2,
                           bmWTSWeight: Double = 0.75) -> BeatGrid {
        let beats = grid.beatsSec
        let nB = beats.count
        if nB < 2 || bm.downbeatLogits.count != nB { return grid }
        let nGrp = numGroupings, nW = numWrittenTS

        var logDb = [Double](repeating: 0, count: nB), logNotDb = [Double](repeating: 0, count: nB)
        for i in 0..<nB {
            let p = clip(Double(bm.downbeatProbs[i]), 1e-5, 1.0 - 1e-5)
            logDb[i] = log(p)
            logNotDb[i] = log(1.0 - p)
        }
        let grpLp = logSoftmax(bm.groupingLogits, cols: nGrp)

        // Flat state list (grouping, phase).
        var states: [(g: Int, ph: Int)] = []
        var stateIndex: [Int: [Int]] = [:]
        var endOfBar: [Int] = []
        for g in dpGroupings {
            let bpb = ScorerVocab.pulseGroupingBeatsPerBar[g]
            var idx: [Int] = []
            for ph in 0..<bpb {
                idx.append(states.count)
                if ph == bpb - 1 { endOfBar.append(states.count) }
                states.append((g, ph))
            }
            stateIndex[g] = idx
        }
        let nS = states.count
        var dp = [Double](repeating: -1e18, count: nB * nS)
        var bp = [Int](repeating: 0, count: nB * nS)

        func emission(_ i: Int, _ s: (g: Int, ph: Int)) -> Double {
            groupingWeight * grpLp[i * nGrp + s.g] + downbeatWeight * (s.ph == 0 ? logDb[i] : logNotDb[i])
        }
        for (si, s) in states.enumerated() { dp[si] = emission(0, s) }
        for i in 1..<nB {
            let prev = (i - 1) * nS
            var bestEobSc = -1e18, bestEobS = 0
            for ps in endOfBar where dp[prev + ps] > bestEobSc {
                bestEobSc = dp[prev + ps]
                bestEobS = ps
            }
            for (si, s) in states.enumerated() {
                let bpb = ScorerVocab.pulseGroupingBeatsPerBar[s.g]
                let em = emission(i, s)
                let prevSame = stateIndex[s.g]![(s.ph - 1 + bpb) % bpb]
                var bestPrevSc = dp[prev + prevSame], bestPrev = prevSame
                if s.ph == 0 {
                    let cand = bestEobSc - metreChangeCost
                    if cand > bestPrevSc {
                        bestPrevSc = cand
                        bestPrev = bestEobS
                    }
                }
                dp[i * nS + si] = bestPrevSc + em
                bp[i * nS + si] = bestPrev
            }
        }
        var path = [Int](repeating: 0, count: nB)
        path[nB - 1] = argmax(dp[((nB - 1) * nS)..<(nB * nS)])
        for i in stride(from: nB - 2, through: 0, by: -1) { path[i] = bp[(i + 1) * nS + path[i + 1]] }

        var downbeats: [Int] = [], barGroupings: [Int] = []
        for (i, si) in path.enumerated() where states[si].ph == 0 {
            downbeats.append(i)
            barGroupings.append(states[si].g)
        }
        if downbeats.isEmpty {
            downbeats = [0]
            barGroupings = [states[path[0]].g]
        }

        // Bar-level written-TS Viterbi over compatible signatures per contiguous grouping run.
        let bmWtsLp = logSoftmax(bm.writtenTSLogits, cols: nW)
        var m1WtsLp: [Double]? = nil
        if let m1, m1.tokenCount > 0 { m1WtsLp = logSoftmax(m1.writtenTSLogits, cols: nW) }

        let numBars = downbeats.count
        var runs: [(s: Int, e: Int, g: Int)] = []
        var curG = barGroupings[0], curS = 0
        for bar in 1..<max(1, numBars) where barGroupings[bar] != curG {
            runs.append((curS, bar, curG))
            curS = bar
            curG = barGroupings[bar]
        }
        runs.append((curS, numBars, curG))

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
            for bi in 0..<nRun {
                let bAbs = run.s + bi
                let iLo = downbeats[bAbs]
                let iHi = bAbs + 1 < numBars ? downbeats[bAbs + 1] : nB
                var mlp = meanRows(bmWtsLp, cols: nW, iLo, max(iLo + 1, iHi))
                if let m1Lp = m1WtsLp {
                    let nTok = m1Lp.count / nW
                    let tbS = beats[iLo]
                    let tbE = iHi < nB ? beats[iHi] : beats[nB - 1] + 0.5
                    let tLo = max(0, min(nTok - 1, Int(roundHalfEven(tbS * ScorerVocab.frameRateHz / Double(ScorerVocab.m1Stride)))))
                    let tHi = max(tLo + 1, min(nTok, Int(roundHalfEven(tbE * ScorerVocab.frameRateHz / Double(ScorerVocab.m1Stride)))))
                    let m1Bar = meanRows(m1Lp, cols: nW, tLo, tHi)
                    for c in 0..<nW { mlp[c] = bmWTSWeight * mlp[c] + (1.0 - bmWTSWeight) * m1Bar[c] }
                }
                for (ci, w) in compat.enumerated() { barLp[bi * nC + ci] = mlp[w] }
            }

            var dpW = [Double](repeating: -1e18, count: nRun * nC)
            var bpW = [Int](repeating: 0, count: nRun * nC)
            for ci in 0..<nC { dpW[ci] = barLp[ci] }
            for bi in 1..<max(1, nRun) {
                for ci in 0..<nC {
                    var bestSc = -1e18, bestP = 0
                    for pi in 0..<nC {
                        let pen = pi == ci ? 0.0 : writtenTSChangeCost
                        let cand = dpW[(bi - 1) * nC + pi] + barLp[bi * nC + ci] - pen
                        if cand > bestSc {
                            bestSc = cand
                            bestP = pi
                        }
                    }
                    dpW[bi * nC + ci] = bestSc
                    bpW[bi * nC + ci] = bestP
                }
            }
            var dec = [Int](repeating: 0, count: nRun)
            dec[nRun - 1] = argmax(dpW[((nRun - 1) * nC)..<(nRun * nC)])
            for bi in stride(from: nRun - 2, through: 0, by: -1) { dec[bi] = bpW[(bi + 1) * nC + dec[bi + 1]] }

            var subS = 0
            for bi in 1...nRun where bi == nRun || dec[bi] != dec[subS] {
                let wIdx = dec[subS]
                let bestW = compat[wIdx]
                let subMeans = meanRows(barLp, cols: nC, subS, bi)
                let bestSc = subMeans[wIdx]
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
                                             runnerUpTSID: runnerW, tsMargin: bestSc - runnerSc))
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

        let ibis = (0..<(nB - 1)).map { beats[$0 + 1] - beats[$0] }
        let bpm = 60.0 / pyMax(numpyMedian(ibis), 1e-3)
        var refined = BeatGrid(beatsSec: beats, downbeatIndices: downbeats, metreSegments: segments,
                               pickupBeats: downbeats[0], tempoBPMMedian: bpm, beatConfidences: grid.beatConfidences,
                               dpScore: grid.dpScore, numCandidates: grid.numCandidates)
        refined.debug = debug
        return refined
    }

    // MARK: - Candidate score

    /// `_compute_bm_candidate_score` (eval_m2.py): mean log P(1x octave) + 0.25 * mean log max grouping prob.
    static func candidateScore(_ bm: BeatMetrePredictions) -> Double {
        let n = bm.beatCount
        var score = 0.0
        if n > 0 {
            let lp1 = (0..<n).map { log(clip(Double(bm.octaveProbs[$0 * 3 + 1]), 1e-4, 1.0)) }
            score += numpyMean(lp1)
            let nG = numGroupings
            let lpMax = (0..<n).map { i -> Double in
                var m = Double(bm.groupingProbs[i * nG])
                for c in 1..<nG where Double(bm.groupingProbs[i * nG + c]) > m { m = Double(bm.groupingProbs[i * nG + c]) }
                return log(clip(m, 1e-4, 1.0))
            }
            score += 0.25 * numpyMean(lpMax)
        }
        return score
    }
}
