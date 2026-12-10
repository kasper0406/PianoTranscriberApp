//
//  BeatTrackerFeatures.swift
//  PianoTranscriber
//
//  Model 1 (beat tracker) input encoding, ported from midi-to-score v0.4.3 `scorer/m2/features.py`
//  (`encode_piece_frames` with v0.4.0's 12 onset-cluster periodicity channels, `_compute_stream_ioi_and_bt`,
//  `_compute_cluster_index_periodicity`, `extract_global_context_frames`, `slice_model1_window`,
//  `slice_model1_global_window`). Arithmetic follows numpy's dtypes (float32 vs float64) and summation
//  order so the features are bit-identical to the reference.
//

import Foundation

enum BeatTrackerFeatures {
    static let inputDim = ScorerVocab.m1InputDim

    /// `_IBI_LAGS_50HZ`: the IBI bin centres (float32) in 50 Hz frames.
    static let ibiLags: [Int] = (0..<ScorerVocab.numIBIBins).map { k in
        let center = Float(0.625 * pow(2.0, Double(k - 24) / 12.0))
        return max(1, Int(roundHalfEven(Double(center) * ScorerVocab.frameRateHz)))
    }

    @inline(__always) private static func clip(_ v: Double, _ lo: Double, _ hi: Double) -> Double { numpyClip(v, lo, hi) }
    @inline(__always) private static func clip(_ v: Float, _ lo: Float, _ hi: Float) -> Float { numpyClip(v, lo, hi) }
    /// `np.maximum(a, b)` (no NaNs here): `a` unless `b` is larger.
    @inline(__always) private static func npMax(_ a: Float, _ b: Float) -> Float { a >= b ? a : b }

    /// `encode_piece_frames(notes, pedals, offset_semantics=...)`: the 50 Hz piano-roll, rhythm,
    /// periodicity and self-similarity features `[T, 284]`. `notes` and `pedals` must be the trimmed,
    /// reference-ordered lists from `SilenceTrimming.prepare`.
    static func encodePieceFrames(notes: [ScorerNote], pedals: [ScorerPedal], offsetSemantics: Double) -> FloatMatrix {
        let fps = ScorerVocab.frameRateHz
        let valid = notes.filter { $0.onset.isFinite }
        let rawOn = valid.map(\.onset)
        let rawPit = valid.map(\.pitch)
        let rawVel = valid.map { Float($0.velocity) }
        let safeOff = valid.map { $0.offset.isFinite ? $0.offset : $0.onset + 0.1 }

        var maxT = 0.0
        if let m = rawOn.max() { maxT = pyMax(maxT, m) }
        if let m = valid.lazy.map(\.offset).filter(\.isFinite).max() { maxT = pyMax(maxT, m) }
        for p in pedals where p.offset.isFinite && p.offset > maxT { maxT = p.offset }

        let nf = max(16, Int(((maxT + 0.5) * fps).rounded(.up)))
        let d = inputDim
        var x = [Float](repeating: 0, count: nf * d)

        x.withUnsafeMutableBufferPointer { x in
            for f in 0..<nf {
                x[f * d + 176] = 1
                x[f * d + 178] = 1
                x[f * d + 179] = Float(offsetSemantics)
            }
            pianoRoll(rawOn: rawOn, safeOff: safeOff, rawPit: rawPit, rawVel: rawVel, x: x, nf: nf)
            pedalChannels(pedals, x: x, nf: nf)
            if !rawOn.isEmpty {
                preGridFeatures(rawOn: rawOn, safeOff: safeOff, rawPit: rawPit, rawVel: rawVel, x: x, nf: nf)
            }
        }
        var out = FloatMatrix(rows: nf, cols: d, values: x)
        out.canonicalizeZeros()
        return out
    }

    /// Channels 0...191: onset velocities, fractional occupancy, per-frame onset statistics.
    private static func pianoRoll(rawOn: [Double], safeOff: [Double], rawPit: [Int], rawVel: [Float],
                                  x: UnsafeMutableBufferPointer<Float>, nf: Int) {
        let d = inputDim, fps = ScorerVocab.frameRateHz
        var onsetCount = [Int](repeating: 0, count: nf)
        var velSum = [Double](repeating: 0, count: nf)   // np.bincount(weights=...) accumulates in float64
        var subSum = [Double](repeating: 0, count: nf)
        var loPitch = [Int](repeating: 128, count: nf)
        var hiPitch = [Int](repeating: -1, count: nf)
        var regCounts = [Float](repeating: 0, count: nf * 4)
        var anyInFrame = false

        for i in rawOn.indices {
            let key = rawPit[i] - 21
            guard key >= 0 && key < 88 else { continue }
            let vel = clip(rawVel[i], 1, 127) / Float(127)
            let fOnExact = rawOn[i] * fps
            let fOn = Int(fOnExact.rounded(.down))
            if fOn >= 0 && fOn < nf {
                anyInFrame = true
                let row = fOn * d
                x[row + key] = npMax(x[row + key], vel)
                onsetCount[fOn] += 1
                velSum[fOn] += Double(vel)
                subSum[fOn] += Double(Float(fOnExact - Double(fOn)) - Float(0.5))
                x[row + 189] = npMax(x[row + 189], vel)
                loPitch[fOn] = min(loPitch[fOn], rawPit[i])
                hiPitch[fOn] = max(hiPitch[fOn], rawPit[i])
                let p = rawPit[i]
                regCounts[fOn * 4 + (p < 48 ? 0 : (p < 60 ? 1 : (p < 72 ? 2 : 3)))] += 1
            }

            // Fractional active occupancy across [onset, offset]; every write is a max with values
            // in [0, 1] (or 1), so the per-note order is equivalent to numpy's grouped updates.
            let fStart = max(0, fOn)
            let fOnClamped = max(0.0, fOnExact)
            let fEndExact = max(fOnExact + 0.25, safeOff[i] * fps)
            let fEnd = min(nf - 1, Int(fEndExact.rounded(.down)))
            guard fStart <= fEnd && fEndExact > 0 else { continue }
            let col = 88 + key
            if fStart == fEnd {
                let occ = Float(clip(fEndExact - fOnClamped, 0.1, 1.0))
                x[fStart * d + col] = npMax(x[fStart * d + col], occ)
            } else {
                let firstOcc = Float(clip(Double(fStart + 1) - fOnClamped, 0.0, 1.0))
                let lastOcc = Float(clip(fEndExact - Double(fEnd), 0.0, 1.0))
                x[fStart * d + col] = npMax(x[fStart * d + col], firstOcc)
                x[fEnd * d + col] = npMax(x[fEnd * d + col], lastOcc)
                if fEnd > fStart + 1 {
                    for f in (fStart + 1)..<fEnd { x[f * d + col] = 1 }
                }
            }
        }

        guard anyInFrame else { return }
        for f in 0..<nf {
            let row = f * d
            for r in 0..<4 { x[row + 182 + r] = log1p(regCounts[f * 4 + r]) / Float(3.0) }
            let count = onsetCount[f]
            if count > 0 {
                x[row + 186] = Float((Double(loPitch[f]) - 21.0) / 87.0)
                x[row + 187] = Float((Double(hiPitch[f]) - 21.0) / 87.0)
                x[row + 188] = Float(Double(hiPitch[f] - loPitch[f]) / 87.0)
                x[row + 190] = Float(Double(Float(velSum[f])) / Double(count))
                x[row + 191] = Float(Double(Float(subSum[f])) / Double(count))
            }
        }
    }

    /// Channels 177, 180, 181: sustain pedal value, pedal-down and release impulses.
    private static func pedalChannels(_ pedals: [ScorerPedal], x: UnsafeMutableBufferPointer<Float>, nf: Int) {
        let d = inputDim, fps = ScorerVocab.frameRateHz
        for p in pedals {
            guard p.onset.isFinite && p.offset.isFinite && p.offset > p.onset else { continue }
            let val = Float(pyMax(0.0, min(1.0, p.value)))
            let rawS = Int((p.onset * fps).rounded(.down))
            let rawE = Int((p.offset * fps).rounded(.down))
            let s = max(0, rawS)
            let e = min(nf - 1, rawE)
            if s <= e {
                for f in s...e { x[f * d + 177] = npMax(x[f * d + 177], val) }
                if rawS >= 0 && rawS < nf { x[rawS * d + 180] = 1 }
                if rawE >= 0 && rawE < nf { x[rawE * d + 181] = 1 }
            }
        }
    }

    /// Prefix sum with a leading zero (`np.cumsum` into `cs[1:]`), float64.
    private static func cumsum(_ v: [Double]) -> [Double] {
        var out = [Double](repeating: 0, count: v.count + 1)
        for i in 0..<v.count { out[i + 1] = out[i] + v[i] }
        return out
    }

    /// Prefix sum with a leading zero, float32.
    private static func cumsum(_ v: [Float]) -> [Float] {
        var out = [Float](repeating: 0, count: v.count + 1)
        for i in 0..<v.count { out[i + 1] = out[i] + v[i] }
        return out
    }

    /// Indices where `diff(t) > gap`, prefixed by 0 (onset cluster starts).
    private static func groupStarts(_ t: [Double], gap: Double) -> [Int] {
        var starts = [0]
        if t.count > 1 { for i in 1..<t.count where t[i] - t[i - 1] > gap { starts.append(i) } }
        return starts
    }

    /// `np.maximum.reduceat(v, starts)`.
    private static func maxReduceAt<T: Comparable>(_ v: [T], _ starts: [Int]) -> [T] {
        starts.indices.map { g in
            let hi = g + 1 < starts.count ? starts[g + 1] : v.count
            var m = v[starts[g]]
            for i in (starts[g] + 1)..<max(starts[g] + 1, hi) where v[i] > m { m = v[i] }
            return m
        }
    }

    /// `_compute_stream_ioi_and_bt`: sliding-window mean log-IOI and binary-vs-ternary salience of one
    /// onset stream (`onS` sorted).
    private static func streamIOIAndBT(onS: [Double], velS: [Float], nf: Int, loW: [Int], hiW: [Int],
                                       clusterGapSec: Double) -> (ioi: [Float], bt: [Float]) {
        let zeros = [Float](repeating: 0, count: nf)
        guard onS.count >= 2 else { return (zeros, zeros) }
        let starts = groupStarts(onS, gap: clusterGapSec)
        let gT = starts.map { onS[$0] }
        let nG = gT.count
        guard nG >= 2 else { return (zeros, zeros) }

        let gF = gT.map { min(nf - 1, max(0, Int(($0 * ScorerVocab.frameRateHz).rounded(.down)))) }
        let gVel = maxReduceAt(velS, starts)
        let gCnt = starts.indices.map { g in Float((g + 1 < nG ? starts[g + 1] : onS.count) - starts[g]) }
        let gIOI = (1..<nG).map { gT[$0] - gT[$0 - 1] }
        let nextIOI = gIOI + [gIOI[gIOI.count - 1]]

        var onImp = [Double](repeating: 0, count: nf)
        for f in gF { onImp[f] += 1.0 }
        let csOn = cumsum(onImp)
        let cntW = (0..<nf).map { pyMax(1.0, csOn[hiW[$0]] - csOn[loW[$0]]) }

        var lioiImp = [Double](repeating: 0, count: nf)
        for g in 0..<nG { lioiImp[gF[g]] += clip(log2(max(0.03, nextIOI[g]) / 0.35) / 3.0, -1, 1) }
        let csL = cumsum(lioiImp)
        let locIOI = (0..<nf).map { Float(clip((csL[hiW[$0]] - csL[loW[$0]]) / cntW[$0], -1, 1)) }

        var btGroup = [Double](repeating: 0, count: nG)
        if nG >= 3 {
            for g in 1..<(nG - 1) {
                let ar = abs(log2(max(0.03, gIOI[g]) / max(0.03, gIOI[g - 1])))
                let isBin: Double = (abs(ar - 1.0) < 0.22 || abs(ar - 2.0) < 0.22) ? 1 : 0
                let isTer: Double = (abs(ar - 1.585) < 0.22 || abs(ar - 0.585) < 0.18) ? 1 : 0
                btGroup[g] += 0.65 * (isBin - isTer)
            }
        }
        if nG >= 7 {
            let acc = (0..<nG).map { g -> Double in
                (Double(gVel[g]) + Double(Float(0.25) * log1p(gCnt[g])))
                    + 0.35 * clip(log2(max(0.03, nextIOI[g]) / 0.25), -1.0, 1.5)
            }
            let csA = cumsum(acc)
            let accC = (0..<nG).map { g -> Double in
                let lo = max(0, g - 2), hi = min(nG, g + 3)
                return acc[g] - (csA[hi] - csA[lo]) / Double(hi - lo)
            }
            let rms = (numpyPairwiseSum(accC.map { $0 * $0 }) / Double(nG)).squareRoot()
            if rms > 1e-4 {
                let an = accC.map { $0 / rms }
                for g in 0..<nG {
                    let sim2 = g >= 2 && g < nG - 2 ? 0.5 * (an[g] * an[g - 2] + an[g] * an[g + 2]) : 0.0
                    let sim3 = g >= 3 && g < nG - 3 ? 0.5 * (an[g] * an[g - 3] + an[g] * an[g + 3]) : 0.0
                    btGroup[g] += 0.35 * clip(sim2 - sim3, -1, 1)
                }
            }
        }
        var btImp = [Double](repeating: 0, count: nf)
        for g in 0..<nG { btImp[gF[g]] += btGroup[g] }
        let csBT = cumsum(btImp)
        let locBT = (0..<nf).map { Float(clip((csBT[hiW[$0]] - csBT[loW[$0]]) / cntW[$0], -1, 1)) }
        return (locIOI, locBT)
    }

    /// `scipy.ndimage.median_filter(v, size, mode="nearest")` in 1-D (rank `size // 2`).
    private static func medianFilterNearest(_ v: [Double], size: Int) -> [Double] {
        let n = v.count
        return (0..<n).map { i in
            let window = (0..<size).map { v[min(n - 1, max(0, i - size / 2 + $0))] }.sorted()
            return window[size / 2]
        }
    }

    /// `np.interp(x, xp, fp)` for increasing `xp` (numpy's compiled loop, whose interpolation
    /// `slope * (x - xp[j]) + fp[j]` is contracted into a fused multiply-add on arm64).
    private static func interp(_ xv: Double, _ xp: [Double], _ fp: [Double], _ slopes: [Double]) -> Double {
        let n = xp.count
        if xv < xp[0] { return fp[0] }
        if xv > xp[n - 1] { return fp[n - 1] }
        var lo = 0, hi = n - 1   // xp[lo] <= xv, last index with xp[j] <= xv
        while lo < hi {
            let mid = (lo + hi + 1) / 2
            if xp[mid] <= xv { lo = mid } else { hi = mid - 1 }
        }
        let j = lo
        if j == n - 1 || xp[j] == xv { return fp[j] }
        var r = fp[j].addingProduct(slopes[j], xv - xp[j])
        if r.isNaN {
            r = fp[j + 1].addingProduct(slopes[j], xv - xp[j + 1])
            if r.isNaN && fp[j] == fp[j + 1] { r = fp[j] }
        }
        return r
    }

    /// `_compute_cluster_index_periodicity` into channels 272...283: per-lag (1...12 onset clusters)
    /// similarity of locally centred and normalised `[velocity, bass pitch step, relative log next-IOI]`
    /// cluster descriptors, smoothed over ±6 clusters and interpolated onto the frames that lie within
    /// 1 s of a cluster (and 0.5 s of the first and last).
    private static func clusterIndexPeriodicity(gT: [Double], gMaxVel: [Float], gLoPit: [Double], nextIOI: [Double],
                                                medGIOI: [Double], x: UnsafeMutableBufferPointer<Float>, nf: Int) {
        let d = inputDim, base = ScorerVocab.m1BaseInputDim, numLags = ScorerVocab.m1ClusterPeriodicityLags
        let nG = gT.count
        guard nG >= 4, nf > 0 else { return }
        // [n_g, 3] descriptor, column-wise.
        var sig = [[Double]](repeating: [Double](repeating: 0, count: nG), count: 3)
        for g in 0..<nG {
            sig[0][g] = Double(gMaxVel[g])
            if g > 0 {
                let rawDP = clip((gLoPit[g] - gLoPit[g - 1]) / 12.0, -2.0, 2.0)
                sig[1][g] = rawDP * (gLoPit[g] < 55.0 ? 1.4 : 0.7)
            }
            sig[2][g] = clip(log2(pyMax(0.03, nextIOI[g]) / pyMax(0.03, medGIOI[g])), -2.0, 2.0)
        }
        // ±12-cluster centring and RMS normalisation.
        let lo12 = (0..<nG).map { max(0, $0 - 12) }, hi12 = (0..<nG).map { min(nG, $0 + 13) }
        let cnt12 = (0..<nG).map { pyMax(1.0, Double(hi12[$0] - lo12[$0])) }
        var sigN = [[Double]](repeating: [], count: 3)
        for c in 0..<3 {
            let cs = cumsum(sig[c])
            let centred = (0..<nG).map { sig[c][$0] - (cs[hi12[$0]] - cs[lo12[$0]]) / cnt12[$0] }
            let cs2 = cumsum(centred.map { $0 * $0 })
            sigN[c] = (0..<nG).map { g in
                let rms = pyMax(1e-6, (cs2[hi12[g]] - cs2[lo12[g]]) / cnt12[g]).squareRoot()
                return (rms > 1e-3 ? centred[g] / pyMax(1e-3, rms) : 0.0) / 3.0.squareRoot()
            }
        }
        // Frames near the clusters (no smearing across leading/trailing silence or rests > 2 s).
        let hop = ScorerVocab.frameHopSec
        var active = [Bool](repeating: false, count: nf)
        var ins = 0
        for f in 0..<nf {
            let t = Double(f) * hop
            while ins < nG && gT[ins] < t { ins += 1 }   // np.searchsorted(g_t, t) (side="left")
            let dLeft = ins > 0 ? abs(t - gT[ins - 1]) : 1e9
            let dRight = ins < nG ? abs(gT[min(nG - 1, ins)] - t) : 1e9
            active[f] = t >= gT[0] - 0.5 && t <= gT[nG - 1] + 0.5 && min(dLeft, dRight) <= 1.0
        }
        let lo6 = (0..<nG).map { max(0, $0 - 6) }, hi6 = (0..<nG).map { min(nG, $0 + 7) }
        let cnt6 = (0..<nG).map { pyMax(1.0, Double(hi6[$0] - lo6[$0])) }
        for lag in 1...numLags where lag < nG {
            var simSum = [Double](repeating: 0, count: nG), simCnt = [Double](repeating: 0, count: nG)
            let dot = (0..<(nG - lag)).map { j in sigN[0][j + lag] * sigN[0][j] + sigN[1][j + lag] * sigN[1][j] + sigN[2][j + lag] * sigN[2][j] }
            for j in 0..<(nG - lag) { simSum[j + lag] += dot[j]; simCnt[j + lag] += 1 }
            for j in 0..<(nG - lag) { simSum[j] += dot[j]; simCnt[j] += 1 }
            let raw = (0..<nG).map { simCnt[$0] > 0 ? simSum[$0] / pyMax(1.0, simCnt[$0]) : 0.0 }
            let cs = cumsum(raw)
            let sm = (0..<nG).map { clip((cs[hi6[$0]] - cs[lo6[$0]]) / cnt6[$0], -1.0, 1.0) }
            let slopes = (0..<(nG - 1)).map { (sm[$0 + 1] - sm[$0]) / (gT[$0 + 1] - gT[$0]) }
            for f in 0..<nf where active[f] {
                x[f * d + base + lag - 1] = Float(interp(Double(f) * hop, gT, sm, slopes))
            }
        }
    }

    /// Channels 192...271 (the `raw_on.size > 0` block of `encode_piece_frames`).
    private static func preGridFeatures(rawOn: [Double], safeOff: [Double], rawPit: [Int], rawVel: [Float],
                                        x: UnsafeMutableBufferPointer<Float>, nf: Int) {
        let d = inputDim, fps = ScorerVocab.frameRateHz, hop = ScorerVocab.frameHopSec
        let winHalf = 75
        let loW = (0..<nf).map { max(0, $0 - winHalf) }
        let hiW = (0..<nf).map { min(nf, $0 + winHalf + 1) }
        let maxInSec = Double(nf) * hop
        let inSpan = rawOn.indices.filter { rawOn[$0] >= 0 && rawOn[$0] < maxInSec }
        var locIOISec = [Float](repeating: 0.40, count: nf)

        if !inSpan.isEmpty {
            // 1. Distinct-onset group IOIs (stable argsort by onset).
            let order = stableSorted(inSpan) { rawOn[$0] < rawOn[$1] }
            let onS = order.map { rawOn[$0] }
            let durS = order.map { max(0.03, safeOff[$0] - rawOn[$0]) }
            let pitS = order.map { rawPit[$0] }
            let velS = order.map { clip(rawVel[$0], 0, 127) / Float(127) }

            let starts = groupStarts(onS, gap: 0.035)
            let gT = starts.map { onS[$0] }
            let nG = gT.count
            let gF = gT.map { min(nf - 1, max(0, Int(($0 * fps).rounded(.down)))) }
            let gMaxDur = maxReduceAt(durS, starts)
            let gMaxVel = maxReduceAt(velS, starts)
            for g in 0..<nG {
                x[gF[g] * d + 195] = Float(clip(log2(max(0.03, gMaxDur[g]) / 0.5) / 3.0, -1, 1))
            }

            var onImp = [Double](repeating: 0, count: nf)
            for f in gF { onImp[f] += 1.0 }
            let csOn = cumsum(onImp)
            for i in 0..<nf {
                let rate = (csOn[hiW[i]] - csOn[loW[i]]) / max(0.2, Double(hiW[i] - loW[i]) * hop)
                x[i * d + 203] = Float(clip(log1p(rate) / 3.0, 0, 1))
            }

            if nG >= 2 {
                let gIOI = (1..<nG).map { gT[$0] - gT[$0 - 1] }
                let prevIOI = [gIOI[0]] + gIOI
                let nextIOI = gIOI + [gIOI[gIOI.count - 1]]
                for g in 0..<nG {
                    let row = gF[g] * d
                    x[row + 192] = Float(clip(log2(max(0.03, prevIOI[g]) / 0.5) / 3.0, -1, 1))
                    x[row + 193] = Float(clip(log2(max(0.03, nextIOI[g]) / 0.5) / 3.0, -1, 1))
                    x[row + 194] = Float(clip(log2(max(0.03, nextIOI[g]) / max(0.03, prevIOI[g])) / 2.0, -1, 1))
                }
                let sal = (0..<nG).map { Double(gMaxVel[$0]) + 0.5 * clip(log2(max(0.03, nextIOI[$0]) / 0.25), -1, 2) }
                var isPeak = [Bool](repeating: true, count: nG)
                if nG >= 3 {
                    for g in 1..<(nG - 1) { isPeak[g] = sal[g] >= sal[g - 1] && sal[g] >= sal[g + 1] }
                }
                for g in 0..<nG where isPeak[g] { x[gF[g] * d + 205] = 1 }

                let medIOI = numpyMedian(gIOI)
                let span = pyMax(1.0, gT[nG - 1] - gT[0])
                let c206 = Float(clip(log2(pyMax(0.03, medIOI) / 0.25) / 3.0, -1, 1))
                let c207 = Float(clip(log1p(Double(nG) / span) / 3.0, 0, 1))
                for f in 0..<nf {
                    x[f * d + 206] = c206
                    x[f * d + 207] = c207
                }

                let all = streamIOIAndBT(onS: onS, velS: velS, nf: nf, loW: loW, hiW: hiW, clusterGapSec: 0.035)
                for f in 0..<nf {
                    x[f * d + 202] = all.ioi[f]
                    x[f * d + 204] = all.bt[f]
                }

                // Smoothed local median distinct-onset IOI for the tempo-adaptive self-similarity lags.
                let medG = medianFilterNearest(nextIOI, size: min(9, max(1, nG)))
                let slopes = (0..<(nG - 1)).map { (medG[$0 + 1] - medG[$0]) / (gT[$0 + 1] - gT[$0]) }
                for f in 0..<nf {
                    locIOISec[f] = Float(clip(interp(Double(f) * hop, gT, medG, slopes), 0.12, 1.5))
                }

                // Rubato-invariant onset-cluster-index periodicity (channels 272...283).
                let gLoPit = starts.indices.map { g -> Double in
                    let lo = starts[g], hi = g + 1 < nG ? starts[g + 1] : pitS.count
                    return Double(pitS[lo..<max(lo + 1, hi)].min()!)
                }
                clusterIndexPeriodicity(gT: gT, gMaxVel: gMaxVel, gLoPit: gLoPit, nextIOI: nextIOI, medGIOI: medG, x: x, nf: nf)
            }

            // 2. Bass (pitch < 55) onset groups, their IOIs and root-class changes.
            let bassIdx = (0..<onS.count).filter { pitS[$0] < 55 }
            if !bassIdx.isEmpty {
                let bOn = bassIdx.map { onS[$0] }
                let bPit = bassIdx.map { pitS[$0] }
                let bStarts = groupStarts(bOn, gap: 0.045)
                let bgT = bStarts.map { bOn[$0] }
                let bgLo = bStarts.indices.map { g -> Int in
                    let lo = bStarts[g], hi = g + 1 < bStarts.count ? bStarts[g + 1] : bOn.count
                    return bPit[lo..<max(lo + 1, hi)].min()!
                }
                let bgF = bgT.map { min(nf - 1, max(0, Int(($0 * fps).rounded(.down)))) }
                if bgT.count >= 2 {
                    let bIOI = (1..<bgT.count).map { bgT[$0] - bgT[$0 - 1] }
                    let bPrev = [bIOI[0]] + bIOI
                    let bNext = bIOI + [bIOI[bIOI.count - 1]]
                    for g in 0..<bgT.count {
                        x[bgF[g] * d + 196] = Float(clip(log2(max(0.05, bPrev[g]) / 0.5) / 3.0, -1, 1))
                        x[bgF[g] * d + 197] = Float(clip(log2(max(0.05, bNext[g]) / 0.5) / 3.0, -1, 1))
                    }
                    for g in 0..<bgT.count where g == 0 || bgLo[g] % 12 != bgLo[g - 1] % 12 {
                        x[bgF[g] * d + 198] = 1
                    }
                } else {
                    for f in bgF { x[f * d + 198] = 1 }
                }
            }

            // 3. Register-separated (bass < 55, mid 55..71, treble >= 72) IOI and B/T salience.
            let registers: [(Int, (Int) -> Bool)] = [(263, { $0 < 55 }), (265, { $0 >= 55 && $0 < 72 }), (267, { $0 >= 72 })]
            for (chBase, inRegister) in registers {
                let idx = (0..<onS.count).filter { inRegister(pitS[$0]) }
                guard idx.count >= 2 else { continue }
                let r = streamIOIAndBT(onS: idx.map { onS[$0] }, velS: idx.map { velS[$0] }, nf: nf,
                                       loW: loW, hiW: hiW, clusterGapSec: 0.040)
                for f in 0..<nf {
                    x[f * d + chBase] = r.ioi[f]
                    x[f * d + chBase + 1] = r.bt[f]
                }
            }
        }

        // 4. Onset + active chroma cosine novelty (199, 200) and register texture novelty (201).
        var chromaRaw = [Float](repeating: 0, count: nf * 12)
        for f in 0..<nf {
            let row = f * d
            for o in stride(from: 0, to: 84, by: 12) {
                for c in 0..<12 {
                    chromaRaw[f * 12 + c] += x[row + 88 + o + c]
                    chromaRaw[f * 12 + c] += Float(2.0) * x[row + o + c]
                }
            }
            for c in 0..<4 { chromaRaw[f * 12 + c] += x[row + 172 + c] + Float(2.0) * x[row + 84 + c] }
        }
        // np.roll(chroma_raw, 9, axis=1), then a float32 cumulative sum over time.
        var csC = [Float](repeating: 0, count: (nf + 1) * 12)
        for f in 0..<nf {
            for j in 0..<12 { csC[(f + 1) * 12 + j] = csC[f * 12 + j] + chromaRaw[f * 12 + (j + 3) % 12] }
        }
        var prev = [Float](repeating: 0, count: 12), next = [Float](repeating: 0, count: 12), tmp = [Float](repeating: 0, count: 12)
        for (col, back, fwd) in [(199, 25, 25), (200, 75, 75)] {
            for i in 0..<nf {
                let a = max(0, i - back), b = min(nf, i + fwd)
                for c in 0..<12 {
                    prev[c] = csC[i * 12 + c] - csC[a * 12 + c]
                    next[c] = csC[b * 12 + c] - csC[i * 12 + c]
                }
                for c in 0..<12 { tmp[c] = prev[c] * prev[c] }
                let pn = numpyPairwiseSum(tmp).squareRoot()
                for c in 0..<12 { tmp[c] = next[c] * next[c] }
                let nn = numpyPairwiseSum(tmp).squareRoot()
                var cosSim: Float = 1
                if pn > Float(1e-4) && nn > Float(1e-4) {
                    for c in 0..<12 { tmp[c] = prev[c] * next[c] }
                    cosSim = numpyPairwiseSum(tmp) / (pn * nn)
                }
                x[i * d + col] = clip(Float(1.0) - cosSim, 0, 1)
            }
        }

        // Register texture L1 novelty: mean activity over the previous vs next 10 frames.
        var csR = [Float](repeating: 0, count: (nf + 1) * 4)
        let ranges = [(88, 115), (115, 127), (127, 139), (139, 176)]
        for f in 0..<nf {
            for (r, range) in ranges.enumerated() {
                let count = range.1 - range.0
                let s = numpyPairwiseSum(UnsafeBufferPointer(rebasing: x[(f * d + range.0)..<(f * d + range.1)]), 0, count)
                csR[(f + 1) * 4 + r] = csR[f * 4 + r] + s / Float(count)
            }
        }
        var diff = [Float](repeating: 0, count: 4)
        for i in 0..<nf {
            let p = max(0, i - 10), q = min(nf, i + 10)
            let prevLen = Float(max(1, i - p)), nextLen = Float(max(1, q - i))
            for r in 0..<4 {
                let rPrev = (csR[i * 4 + r] - csR[p * 4 + r]) / prevLen
                let rNext = (csR[q * 4 + r] - csR[i * 4 + r]) / nextLen
                diff[r] = abs(rNext - rPrev)
            }
            x[i * d + 201] = clip(numpyPairwiseSum(diff) * Float(4.0), 0, 1)
        }

        combPeriodicity(x: x, nf: nf)
        chromaSelfSimilarity(csC: csC, locIOISec: locIOISec, x: x, nf: nf)
    }

    /// Channels 208...262: comb-filter periodicity profile at the IBI bin lags and its sub-harmonic
    /// ratio summaries (sections 5 and 6 of `encode_piece_frames`).
    private static func combPeriodicity(x: UnsafeMutableBufferPointer<Float>, nf: Int) {
        let d = inputDim, nIBI = ScorerVocab.numIBIBins
        var env = [Float](repeating: 0, count: nf)
        for f in 0..<nf {
            let all = numpyPairwiseSum(UnsafeBufferPointer(rebasing: x[(f * d)..<(f * d + 88)]), 0, 88)
            let bass = numpyPairwiseSum(UnsafeBufferPointer(rebasing: x[(f * d)..<(f * d + 34)]), 0, 34)
            env[f] = log1p(all + Float(0.8) * bass)
        }
        if nf >= 3 {
            let raw = env
            for i in 1..<(nf - 1) {
                env[i] = Float(0.25) * raw[i - 1] + Float(0.50) * raw[i] + Float(0.25) * raw[i + 1]
            }
        }

        let wComb = 100
        let loC = (0..<nf).map { max(0, $0 - wComb) }
        let hiC = (0..<nf).map { min(nf, $0 + wComb + 1) }
        let csE = cumsum(env)
        let envC = (0..<nf).map { env[$0] - (csE[hiC[$0]] - csE[loC[$0]]) / Float(hiC[$0] - loC[$0]) }
        let csE2 = cumsum(envC.map { $0 * $0 })
        let invNorm = (0..<nf).map { i -> Float in
            let v = csE2[hiC[i]] - csE2[loC[i]]
            let e2 = v > 0 ? v : 0
            return e2 > Float(1e-4) ? Float(1.0) / npMax(Float(1e-4), Float(1.5) * e2) : 0
        }

        var comb = [Float](repeating: 0, count: nf)
        var prod = [Float](repeating: 0, count: nf)
        for (k, lag) in ibiLags.enumerated() {
            let lag2 = 2 * lag
            for i in 0..<nf {
                var c: Float = 0
                if lag < nf {
                    if i >= lag { c += Float(0.5) * envC[i - lag] }
                    if i < nf - lag { c += Float(0.5) * envC[i + lag] }
                }
                if lag2 < nf {
                    if i >= lag2 { c += Float(0.25) * envC[i - lag2] }
                    if i < nf - lag2 { c += Float(0.25) * envC[i + lag2] }
                }
                comb[i] = c
                prod[i] = envC[i] * c
            }
            let cs = cumsum(prod)
            for i in 0..<nf {
                x[i * d + 208 + k] = clip((cs[hiC[i]] - cs[loC[i]]) * invNorm[i], -1, 1)
            }
        }

        // 12 bins per octave: 2x = +12, 3x = +19, 4x = +24, 1/2x = -12, 1/3x = -19, 2/3x = -7.
        var pos = [Float](repeating: 0, count: nIBI)
        for f in 0..<nf {
            let row = f * d
            var kPeak = 0
            for k in 0..<nIBI {
                let v = x[row + 208 + k]
                pos[k] = npMax(0, v)
                if pos[k] > pos[kPeak] { kPeak = k }
            }
            let c1x = pos[kPeak]
            let hasPeak = c1x > Float(0.05)
            let denom = npMax(Float(0.05), c1x)
            for (ch, delta) in [12, 19, 24, -12, -19, -7].enumerated() {
                var best: Float = 0
                for jit in -1...1 {
                    let kt = kPeak + delta + jit
                    best = npMax(best, kt >= 0 && kt < nIBI ? pos[kt] : 0)
                }
                x[row + 257 + ch] = hasPeak ? clip(best / denom, 0, 1) : 0
            }
        }
    }

    /// Channels 269...271: chroma self-similarity at 1x, 2x and 4x the local median onset IOI.
    private static func chromaSelfSimilarity(csC: [Float], locIOISec: [Float], x: UnsafeMutableBufferPointer<Float>, nf: Int) {
        let d = inputDim
        var unit = [Float](repeating: 0, count: nf * 12)
        var sm = [Float](repeating: 0, count: 12), tmp = [Float](repeating: 0, count: 12)
        for i in 0..<nf {
            let lo = max(0, i - 5), hi = min(nf, i + 6)
            for c in 0..<12 { sm[c] = csC[hi * 12 + c] - csC[lo * 12 + c] }
            for c in 0..<12 { tmp[c] = sm[c] * sm[c] }
            let norm = numpyPairwiseSum(tmp).squareRoot()
            if norm > Float(1e-4) {
                let den = npMax(Float(1e-4), norm)
                for c in 0..<12 { unit[i * 12 + c] = sm[c] / den }
            }
        }
        @inline(__always) func dot(_ a: Int, _ b: Int) -> Float {
            for c in 0..<12 { tmp[c] = unit[a * 12 + c] * unit[b * 12 + c] }
            return numpyPairwiseSum(tmp)
        }
        for i in 0..<nf {
            let lag1x = min(75, max(6, Int((locIOISec[i] * Float(50)).rounded(.toNearestOrEven))))
            for (ch, mult) in [1, 2, 4].enumerated() {
                let lag = lag1x * mult
                let hasP = i - lag >= 0, hasN = i + lag < nf
                let simP = dot(i, min(nf - 1, max(0, i - lag))) * (hasP ? 1 : 0)
                let simN = dot(i, min(nf - 1, max(0, i + lag))) * (hasN ? 1 : 0)
                let cnt = (hasP ? 1.0 : 0.0) + (hasN ? 1.0 : 0.0)
                x[i * d + 269 + ch] = cnt > 0 ? Float(clip(Double(simP + simN) / max(1.0, cnt), 0, 1)) : 0
            }
        }
    }

    // MARK: - Global context and windows

    /// `extract_global_context_frames`: 0.64 s max/mean-pooled tokens `[T_g, 64]`.
    static func globalContext(_ x: FloatMatrix) -> FloatMatrix {
        let nf = x.rows, d = x.cols
        let stride = ScorerVocab.m1GlobalStride
        let gd = ScorerVocab.m1GlobalDim
        guard nf > 0 else { return FloatMatrix(rows: 0, cols: gd) }
        let ng = (nf + stride - 1) / stride
        var g = FloatMatrix(rows: ng, cols: gd)
        // Key indices (0...87) per pitch class, where pitch class = (key + 21) % 12.
        let pcKeys: [[Int]] = (0..<12).map { pc in (0..<88).filter { ($0 + 21) % 12 == pc } }
        var col = [Float](repeating: 0, count: stride)
        x.values.withUnsafeBufferPointer { xv in
            for t in 0..<ng {
                let base = t * stride
                let nValid = min(stride, nf - base)
                let validCount = Float(max(1, nValid))
                @inline(__always) func value(_ i: Int, _ c: Int) -> Float { xv[(base + i) * d + c] }
                // `_masked_mean_1d`: the masked product is a contiguous temporary, so the sum over
                // the 32 frames is pairwise (padding frames contribute zeros).
                func mean1D(_ v: (Int) -> Float) -> Float {
                    for i in 0..<stride { col[i] = i < nValid ? v(i) : 0 }
                    return numpyPairwiseSum(col) / validCount
                }
                // `_masked_mean_2d`: a reduction over the middle axis, i.e. sequential over frames.
                func mean2D(_ c: Int) -> Float {
                    var acc: Float = 0
                    for i in 0..<nValid { acc += value(i, c) }
                    return acc / validCount
                }
                // `_masked_max_1d`: max over the valid frames.
                func max1D(_ v: (Int) -> Float) -> Float {
                    var m = v(0)
                    for i in 1..<max(1, nValid) { m = npMax(m, v(i)) }
                    return m
                }
                for pc in 0..<12 {
                    let keys = pcKeys[pc]
                    g[t, pc] = max1D { i in keys.map { value(i, $0) }.max()! }
                    g[t, 12 + pc] = mean1D { i in keys.map { value(i, 88 + $0) }.max()! }
                }
                for c in 0..<4 {
                    g[t, 24 + c] = mean2D(182 + c)
                    g[t, 28 + c] = max1D { value($0, 182 + c) }
                }
                g[t, 32] = mean1D { value($0, 177) }
                g[t, 33] = max1D { value($0, 180) }
                g[t, 34] = max1D { value($0, 181) }
                g[t, 35] = max1D { value($0, 189) }
                g[t, 36] = max1D { value($0, 188) }
                if d >= 208 {
                    for (j, c) in [198, 199, 200, 201, 205, 195, 194].enumerated() { g[t, 37 + j] = max1D { value($0, c) } }
                    g[t, 44] = mean1D { value($0, 196) }
                    g[t, 45] = mean1D { value($0, 203) }
                    g[t, 63] = mean1D { value($0, 204) }
                }
                if d >= 263 {
                    for c in 0..<6 { g[t, 46 + c] = mean2D(257 + c) }
                    var pkVal = [Float](repeating: 0, count: stride), pkBin = [Float](repeating: 0, count: stride)
                    for i in 0..<nValid {
                        var best = 0
                        var bestV = npMax(0, value(i, 208))
                        for k in 1..<ScorerVocab.numIBIBins {
                            let v = npMax(0, value(i, 208 + k))
                            if v > bestV { bestV = v; best = k }
                        }
                        pkVal[i] = bestV
                        pkBin[i] = Float(best) / Float(ScorerVocab.numIBIBins - 1)
                    }
                    g[t, 61] = mean1D { pkVal[$0] }
                    g[t, 62] = mean1D { pkBin[$0] }
                }
                if d >= 269 { for c in 0..<6 { g[t, 52 + c] = mean2D(263 + c) } }
                if d >= 272 { for c in 0..<3 { g[t, 58 + c] = mean2D(269 + c) } }
            }
        }
        return g
    }

    /// Window start frames covering the piece (`predict_piece_model1`).
    static func windowStarts(totalFrames: Int) -> [Int] {
        let w = ScorerVocab.m1WindowFrames, hop = ScorerVocab.m1HopFrames, s = ScorerVocab.m1Stride
        var starts = Array(Swift.stride(from: 0, to: max(1, totalFrames - w + 1), by: hop))
        if starts.isEmpty || starts[starts.count - 1] + w < totalFrames {
            let rawLast = max(0, totalFrames - w)
            let last = ((rawLast + s - 1) / s) * s
            if starts.isEmpty || last != starts[starts.count - 1] { starts.append(last) }
        }
        return starts
    }

    /// `slice_model1_window`: `[1536, 272]` window and its valid mask.
    static func window(_ x: FloatMatrix, start: Int) -> (x: [Float], mask: [Float]) {
        let w = ScorerVocab.m1WindowFrames, d = x.cols
        let s = start - start % ScorerVocab.m1Stride
        var out = [Float](repeating: 0, count: w * d)
        var mask = [Float](repeating: 0, count: w)
        let srcLo = max(0, s), srcHi = min(x.rows, s + w)
        if srcHi > srcLo {
            let dstLo = srcLo - s
            out.replaceSubrange((dstLo * d)..<((dstLo + srcHi - srcLo) * d), with: x.values[(srcLo * d)..<(srcHi * d)])
            for i in dstLo..<(dstLo + srcHi - srcLo) { mask[i] = 1 }
        }
        return (out, mask)
    }

    /// `slice_model1_global_window`: `[192, 64]` global context centred on the local window.
    static func globalWindow(_ g: FloatMatrix, localStart: Int) -> (x: [Float], mask: [Float]) {
        let tokens = ScorerVocab.m1GlobalTokens, gd = ScorerVocab.m1GlobalDim
        let s = localStart - localStart % ScorerVocab.m1Stride
        let center = (s + ScorerVocab.m1WindowFrames / 2) / ScorerVocab.m1GlobalStride
        let gStart = center - tokens / 2
        var out = [Float](repeating: 0, count: tokens * gd)
        var mask = [Float](repeating: 0, count: tokens)
        let srcLo = max(0, gStart), srcHi = min(g.rows, gStart + tokens)
        if srcHi > srcLo {
            let dstLo = srcLo - gStart
            out.replaceSubrange((dstLo * gd)..<((dstLo + srcHi - srcLo) * gd), with: g.values[(srcLo * gd)..<(srcHi * gd)])
            for i in dstLo..<(dstLo + srcHi - srcLo) { mask[i] = 1 }
        }
        return (out, mask)
    }
}
