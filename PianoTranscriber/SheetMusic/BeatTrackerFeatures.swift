//
//  BeatTrackerFeatures.swift
//  PianoTranscriber
//
//  Model 1 (beat tracker) input encoding, ported from midi-to-score `scorer/m2/features.py`
//  (`encode_piece_frames`, `extract_global_context_frames`, `slice_model1_window`,
//  `slice_model1_global_window`). Arithmetic follows numpy's dtypes (float32 vs float64) and
//  summation order so the features are bit-identical to the Python reference.
//

import Foundation

/// A row-major `rows × cols` Float32 matrix.
struct FloatMatrix: Sendable, Equatable {
    let rows: Int
    let cols: Int
    var values: [Float]

    init(rows: Int, cols: Int, repeating value: Float = 0) {
        self.rows = rows
        self.cols = cols
        values = Array(repeating: value, count: rows * cols)
    }

    init(rows: Int, cols: Int, values: [Float]) {
        precondition(values.count == rows * cols)
        self.rows = rows
        self.cols = cols
        self.values = values
    }

    subscript(r: Int, c: Int) -> Float {
        get { values[r * cols + c] }
        set { values[r * cols + c] = newValue }
    }
}

enum BeatTrackerFeatures {
    static let inputDim = ScorerVocab.m1InputDim

    /// `encode_piece_frames(notes, pedals, offset_semantics=...)`: the 50 Hz piano-roll and
    /// rhythm features `[T, 208]`. `notes` and `pedals` must be in reference order.
    static func encodePieceFrames(notes: [ScorerNote], pedals: [ScorerPedal], offsetSemantics: Double) -> FloatMatrix {
        let fps = ScorerVocab.frameRateHz
        let validNotes = notes.filter { $0.onset.isFinite }
        var maxT = 0.0
        for n in validNotes {
            if n.onset > maxT { maxT = n.onset }
            if n.offset.isFinite && n.offset > maxT { maxT = n.offset }
        }
        for p in pedals where p.offset.isFinite && p.offset > maxT { maxT = p.offset }

        let nf = max(16, Int(((maxT + 0.5) * fps).rounded(.up)))
        let d = inputDim
        var x = [Float](repeating: 0, count: nf * d)

        var onsetCount = [Int32](repeating: 0, count: nf)
        var regCounts = [Float](repeating: 0, count: nf * 4)
        var velSum = [Float](repeating: 0, count: nf)
        var subSum = [Float](repeating: 0, count: nf)
        var loPitch = [Int](repeating: 128, count: nf)
        var hiPitch = [Int](repeating: -1, count: nf)

        x.withUnsafeMutableBufferPointer { x in
            for f in 0..<nf {
                x[f * d + 176] = 1
                x[f * d + 178] = 1
                x[f * d + 179] = Float(offsetSemantics)
            }

            for n in validNotes {
                let key = n.pitch - 21
                guard key >= 0 && key < 88 else { continue }
                let vel = Double(max(1, min(127, n.velocity))) / 127.0
                let fOnExact = n.onset * fps
                let fOn = Int(fOnExact.rounded(.down))
                if fOn >= 0 && fOn < nf {
                    let row = fOn * d
                    if vel > Double(x[row + key]) { x[row + key] = Float(vel) }
                    onsetCount[fOn] += 1
                    velSum[fOn] = velSum[fOn] + Float(vel)
                    if vel > Double(x[row + 189]) { x[row + 189] = Float(vel) }
                    subSum[fOn] = subSum[fOn] + Float((fOnExact - Double(fOn)) - 0.5)
                    if n.pitch < loPitch[fOn] { loPitch[fOn] = n.pitch }
                    if n.pitch > hiPitch[fOn] { hiPitch[fOn] = n.pitch }
                    let reg = n.pitch < 48 ? 0 : (n.pitch < 60 ? 1 : (n.pitch < 72 ? 2 : 3))
                    regCounts[fOn * 4 + reg] += 1
                }

                // Fractional active occupancy across [onset, offset].
                let fStart = max(0, fOn)
                let fOnClamped = max(0.0, fOnExact)
                let offT = n.offset.isFinite ? n.offset : n.onset + 0.1
                let fEndExact = max(fOnExact + 0.25, offT * fps)
                let fEnd = min(nf - 1, Int(fEndExact.rounded(.down)))
                if fStart <= fEnd && fEndExact > 0 {
                    let col = 88 + key
                    if fStart == fEnd {
                        let occ = min(1.0, max(0.1, fEndExact - fOnClamped))
                        if occ > Double(x[fStart * d + col]) { x[fStart * d + col] = Float(occ) }
                    } else {
                        let firstOcc = min(1.0, max(0.0, Double(fStart + 1) - fOnClamped))
                        if firstOcc > Double(x[fStart * d + col]) { x[fStart * d + col] = Float(firstOcc) }
                        if fEnd > fStart + 1 {
                            for f in (fStart + 1)..<fEnd { x[f * d + col] = 1 }
                        }
                        let lastOcc = min(1.0, max(0.0, fEndExact - Double(fEnd)))
                        if lastOcc > Double(x[fEnd * d + col]) { x[fEnd * d + col] = Float(lastOcc) }
                    }
                }
            }

            for f in 0..<nf {
                let row = f * d
                for r in 0..<4 { x[row + 182 + r] = log1p(regCounts[f * 4 + r]) / Float(3.0) }
                let count = onsetCount[f]
                if count > 0 {
                    x[row + 186] = Float((Double(loPitch[f]) - 21.0) / 87.0)
                    x[row + 187] = Float((Double(hiPitch[f]) - 21.0) / 87.0)
                    x[row + 188] = Float(Double(hiPitch[f] - loPitch[f]) / 87.0)
                    x[row + 190] = Float(Double(velSum[f]) / Double(count))
                    x[row + 191] = Float(Double(subSum[f]) / Double(count))
                }
            }

            // Sustain pedal channels.
            for p in pedals {
                guard p.onset.isFinite && p.offset.isFinite && p.offset > p.onset else { continue }
                let val = Float(max(0.0, min(1.0, p.value)))
                let rawS = Int((p.onset * fps).rounded(.down))
                let rawE = Int((p.offset * fps).rounded(.down))
                let s = max(0, rawS)
                let e = min(nf - 1, rawE)
                if s <= e {
                    for f in s...e { x[f * d + 177] = max(x[f * d + 177], val) }
                    if rawS >= 0 && rawS < nf { x[rawS * d + 180] = 1 }
                    if rawE >= 0 && rawE < nf { x[rawE * d + 181] = 1 }
                }
            }

            if !validNotes.isEmpty {
                rhythmFeatures(validNotes, x: x, nf: nf)
                chromaAndTexture(x: x, nf: nf)
            }
        }
        return FloatMatrix(rows: nf, cols: d, values: x)
    }

    @inline(__always) private static func clip(_ v: Double, _ lo: Double, _ hi: Double) -> Double { min(hi, max(lo, v)) }

    /// Channels 192...207: onset-group IOIs, bass arrivals, agogic peaks, local density.
    private static func rhythmFeatures(_ validNotes: [ScorerNote], x: UnsafeMutableBufferPointer<Float>, nf: Int) {
        let d = inputDim
        let fps = ScorerVocab.frameRateHz
        let maxInSec = Double(nf) * ScorerVocab.frameHopSec
        let onsetNotes = validNotes.filter { $0.onset >= 0 && $0.onset < maxInSec }
        guard !onsetNotes.isEmpty else { return }

        // Stable argsort by onset (mergesort).
        let order = onsetNotes.indices.sorted { a, b in
            onsetNotes[a].onset < onsetNotes[b].onset || (onsetNotes[a].onset == onsetNotes[b].onset && a < b)
        }
        let onS = order.map { onsetNotes[$0].onset }
        let durS = order.map { i -> Double in
            var raw = onsetNotes[i].offset - onsetNotes[i].onset
            if raw.isNaN { raw = 0.1 } else if raw == .infinity { raw = 4.0 } else if raw == -.infinity { raw = 0.03 }
            return max(0.03, raw)
        }
        let pitS = order.map { onsetNotes[$0].pitch }
        let velS = order.map { Float(Float(onsetNotes[$0].velocity) / Float(127.0)) }

        var groupStarts = [0]
        for i in 1..<max(1, onS.count) where onS[i] - onS[i - 1] > 0.035 { groupStarts.append(i) }
        let nG = groupStarts.count
        let gT = groupStarts.map { onS[$0] }
        let gF = gT.map { min(nf - 1, max(0, Int(Int32(truncatingIfNeeded: Int(($0 * fps).rounded(.down)))))) }
        var gMaxDur = [Double](repeating: 0, count: nG)
        var gMaxVel = [Float](repeating: 0, count: nG)
        for g in 0..<nG {
            let lo = groupStarts[g]
            let hi = g + 1 < nG ? groupStarts[g + 1] : onS.count
            var md = durS[lo], mv = velS[lo]
            for i in (lo + 1)..<max(lo + 1, hi) {
                md = max(md, durS[i])
                mv = max(mv, velS[i])
            }
            gMaxDur[g] = md
            gMaxVel[g] = mv
        }
        for g in 0..<nG {
            x[gF[g] * d + 195] = Float(clip(log2(max(0.03, gMaxDur[g]) / 0.5) / 3.0, -1, 1))
        }

        let winHalf = 75
        var onImp = [Float](repeating: 0, count: nf)
        for f in gF { onImp[f] = 1 }
        let csOn = cumulativeSum(onImp)
        @inline(__always) func lo(_ i: Int) -> Int { max(0, i - winHalf) }
        @inline(__always) func hi(_ i: Int) -> Int { min(nf, i + winHalf + 1) }
        for i in 0..<nf {
            let rate = (csOn[hi(i)] - csOn[lo(i)]) / max(0.2, Double(hi(i) - lo(i)) * ScorerVocab.frameHopSec)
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
            let sal = (0..<nG).map { g in Double(gMaxVel[g]) + 0.5 * clip(log2(max(0.03, nextIOI[g]) / 0.25), -1, 2) }
            var isPeak = [Bool](repeating: true, count: nG)
            if nG >= 3 {
                for g in 1..<(nG - 1) { isPeak[g] = sal[g] >= sal[g - 1] && sal[g] >= sal[g + 1] }
            }
            for g in 0..<nG where isPeak[g] { x[gF[g] * d + 205] = 1 }

            let medIOI = numpyMedian(gIOI)
            let span = max(1.0, gT[nG - 1] - gT[0])
            let c206 = Float(clip(log2(max(0.03, medIOI) / 0.25) / 3.0, -1, 1))
            let c207 = Float(clip(log1p(Double(nG) / span) / 3.0, 0, 1))
            for f in 0..<nf {
                x[f * d + 206] = c206
                x[f * d + 207] = c207
            }

            var logIOIFrames = [Float](repeating: 0, count: nf)
            for g in 0..<nG { logIOIFrames[gF[g]] = Float(clip(log2(max(0.03, nextIOI[g]) / 0.25) / 3.0, -1, 1)) }
            let csLogIOI = cumulativeSum(logIOIFrames)
            var countWindow = [Double](repeating: 0, count: nf)
            for i in 0..<nf {
                countWindow[i] = max(1.0, csOn[hi(i)] - csOn[lo(i)])
                x[i * d + 202] = Float((csLogIOI[hi(i)] - csLogIOI[lo(i)]) / countWindow[i])
            }

            if nG >= 4 {
                var btImp = [Float](repeating: 0, count: nf)
                for k in 0..<(nG - 2) {
                    let r = log2(max(0.03, gIOI[k + 1]) / max(0.03, gIOI[k]))
                    let ar = abs(r)
                    let isBin: Float = (abs(ar - 1.0) < 0.22 || abs(ar - 2.0) < 0.22) ? 1 : 0
                    let isTer: Float = (abs(ar - 1.585) < 0.22 || abs(ar - 0.585) < 0.18) ? 1 : 0
                    btImp[gF[k + 1]] = isBin - isTer
                }
                let csBT = cumulativeSum(btImp)
                for i in 0..<nf {
                    x[i * d + 204] = Float(clip((csBT[hi(i)] - csBT[lo(i)]) / countWindow[i], -1, 1))
                }
            }
        }

        // Bass (pitch < 55) onset groups, their IOIs and root-class changes.
        let bassIdx = (0..<onS.count).filter { pitS[$0] < 55 }
        if !bassIdx.isEmpty {
            let bOn = bassIdx.map { onS[$0] }
            let bPit = bassIdx.map { pitS[$0] }
            var bStarts = [0]
            for i in 1..<max(1, bOn.count) where bOn[i] - bOn[i - 1] > 0.045 { bStarts.append(i) }
            let bgT = bStarts.map { bOn[$0] }
            var bgLo = [Int](repeating: 0, count: bStarts.count)
            for g in 0..<bStarts.count {
                let lo = bStarts[g], hi = g + 1 < bStarts.count ? bStarts[g + 1] : bOn.count
                bgLo[g] = bPit[lo..<max(lo + 1, hi)].min()!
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
    }

    /// Prefix sum with a leading zero: float32 `np.cumsum`, then widened to float64.
    private static func cumulativeSum(_ v: [Float]) -> [Double] {
        var out = [Double](repeating: 0, count: v.count + 1)
        var acc: Float = 0
        for i in 0..<v.count {
            acc += v[i]
            out[i + 1] = Double(acc)
        }
        return out
    }

    /// Channels 199...201: chroma cosine novelty at beat and bar scale, register texture novelty.
    private static func chromaAndTexture(x: UnsafeMutableBufferPointer<Float>, nf: Int) {
        let d = inputDim
        // Active keys grouped by pitch class (key 0 = A0 = pitch class 9).
        let pcKeys: [[Int]] = (0..<12).map { pc in (0..<88).filter { ($0 + 9) % 12 == pc } }
        var chroma = [Float](repeating: 0, count: nf * 12)
        var gather = [Float](repeating: 0, count: 8)
        gather.withUnsafeMutableBufferPointer { g in
            for f in 0..<nf {
                for pc in 0..<12 {
                    let keys = pcKeys[pc]
                    for (j, k) in keys.enumerated() { g[j] = x[f * d + 88 + k] }
                    chroma[f * 12 + pc] = numpyPairwiseSum(UnsafeBufferPointer(g), 0, keys.count)
                }
            }
        }
        // cs_c: float32 cumulative sum along time, with a leading zero row.
        var csC = [Float](repeating: 0, count: (nf + 1) * 12)
        for f in 0..<nf {
            for pc in 0..<12 { csC[(f + 1) * 12 + pc] = csC[f * 12 + pc] + chroma[f * 12 + pc] }
        }
        var prev = [Float](repeating: 0, count: 12), next = [Float](repeating: 0, count: 12), tmp = [Float](repeating: 0, count: 12)
        for (col, back, fwd) in [(199, 30, 20), (200, 80, 60)] {
            for i in 0..<nf {
                let a = max(0, i - back), b = min(nf, i + fwd)
                for pc in 0..<12 {
                    prev[pc] = csC[i * 12 + pc] - csC[a * 12 + pc]
                    next[pc] = csC[b * 12 + pc] - csC[i * 12 + pc]
                }
                for pc in 0..<12 { tmp[pc] = prev[pc] * prev[pc] }
                let pn = numpyPairwiseSum(tmp).squareRoot()
                for pc in 0..<12 { tmp[pc] = next[pc] * next[pc] }
                let nn = numpyPairwiseSum(tmp).squareRoot()
                var cosSim: Float = 1
                if pn > Float(1e-4) && nn > Float(1e-4) {
                    for pc in 0..<12 { tmp[pc] = prev[pc] * next[pc] }
                    cosSim = numpyPairwiseSum(tmp) / (pn * nn)
                }
                x[i * d + col] = min(1, max(0, Float(1.0) - cosSim))
            }
        }

        // Register texture L1 novelty over 10 frames.
        var reg = [Float](repeating: 0, count: nf * 4)
        let ranges = [(88, 115), (115, 127), (127, 139), (139, 176)]
        for f in 0..<nf {
            for (r, range) in ranges.enumerated() {
                let count = range.1 - range.0
                let s = numpyPairwiseSum(UnsafeBufferPointer(rebasing: x[(f * d + range.0)..<(f * d + range.1)]), 0, count)
                reg[f * 4 + r] = s / Float(count)
            }
        }
        var diff = [Float](repeating: 0, count: 4)
        for i in 0..<nf {
            let p = max(0, i - 10)
            for r in 0..<4 { diff[r] = abs(reg[i * 4 + r] - reg[p * 4 + r]) }
            x[i * d + 201] = min(1, max(0, numpyPairwiseSum(diff) * Float(4.0)))
        }
    }

    // MARK: - Global context and windows

    /// `extract_global_context_frames`: 0.64 s pooled tokens `[T_g, 48]`.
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
            func value(_ frame: Int, _ c: Int) -> Float { frame < nf ? xv[frame * d + c] : 0 }
            for t in 0..<ng {
                let base = t * stride
                let validCount = Float(max(1, min(stride, nf - base)))
                @inline(__always) func mask(_ i: Int) -> Float { base + i < nf ? 1 : 0 }
                // Pairwise over the 32 frames (contiguous reduction in numpy).
                func pooledPairwise(_ v: (Int) -> Float) -> Float {
                    for i in 0..<stride { col[i] = v(i) * mask(i) }
                    return numpyPairwiseSum(col) / validCount
                }
                // Sequential over the 32 frames (strided reduction in numpy).
                func pooledSequential(_ c: Int) -> Float {
                    var acc: Float = 0
                    for i in 0..<stride { acc += value(base + i, c) * mask(i) }
                    return acc / validCount
                }
                for pc in 0..<12 {
                    let keys = pcKeys[pc]
                    g[t, pc] = pooledPairwise { i in keys.map { value(base + i, $0) }.max()! }
                    g[t, 12 + pc] = pooledPairwise { i in keys.map { value(base + i, 88 + $0) }.max()! }
                }
                for c in 0..<4 { g[t, 24 + c] = pooledSequential(182 + c) }
                g[t, 28] = pooledPairwise { value(base + $0, 177) }
                g[t, 29] = pooledPairwise { value(base + $0, 180) }
                g[t, 30] = pooledPairwise { value(base + $0, 189) }
                g[t, 31] = pooledPairwise { value(base + $0, 188) }
                let extra = min(16, max(0, d - 192))
                for c in 0..<extra { g[t, 32 + c] = pooledSequential(192 + c) }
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

    /// `slice_model1_window`: `[1536, 208]` window and its valid mask.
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

    /// `slice_model1_global_window`: `[192, 48]` global context centred on the local window.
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
