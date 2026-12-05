//
//  NoteRefinerFeatures.swift
//  PianoTranscriber
//
//  Model 2 (note refiner) inputs, ported from midi-to-score `extract_note_grid_inputs`
//  (`scorer/m2/train_model2.py`) and `encode_note_window_features` (`scorer/m2/features.py`).
//

import Foundation

/// Per-note beat-grid conditioning (`extract_note_grid_inputs`).
struct NoteGridInputs: Sendable {
    var beatPos: [Double]
    var beatInBar: [Double]
    var localIBI: [Double]
    var groupingIDs: [Int]
    var quartersPerBeat: [Double]
    var confidence: [Double]
}

enum NoteRefinerFeatures {
    /// `notes` in reference order.
    static func gridInputs(_ notes: [ScorerNote], grid: BeatGrid) -> NoteGridInputs {
        let n = notes.count
        let onsets = notes.map(\.onset)
        let beats = grid.beatsSec
        let nb = beats.count
        var bPos = [Double](repeating: 0, count: n)
        var ibis = [Double](repeating: 0.5, count: n)
        if nb == 0 {
            bPos = onsets.map { $0 / 0.5 }
        } else if nb == 1 {
            bPos = onsets.map { ($0 - beats[0]) / 0.5 }
        } else {
            let dt0 = max(1e-4, beats[1] - beats[0])
            let dtn = max(1e-4, beats[nb - 1] - beats[nb - 2])
            for i in 0..<n {
                let on = onsets[i]
                // searchsorted(side="right") - 1
                var lo = 0, hi = nb
                while lo < hi {
                    let mid = (lo + hi) / 2
                    if beats[mid] <= on { lo = mid + 1 } else { hi = mid }
                }
                let idx = min(max(lo - 1, 0), nb - 2)
                let d0 = max(1e-4, beats[idx + 1] - beats[idx])
                bPos[i] = Double(idx) + (on - beats[idx]) / d0
                ibis[i] = d0
                if on <= beats[0] {
                    bPos[i] = (on - beats[0]) / dt0
                    ibis[i] = dt0
                }
                if on >= beats[nb - 1] {
                    bPos[i] = Double(nb - 1) + (on - beats[nb - 1]) / dtn
                    ibis[i] = dtn
                }
            }
        }

        let dbArr: [Double] = grid.downbeatIndices.isEmpty ? [0.0] : grid.downbeatIndices.map(Double.init)
        let numBars = dbArr.count
        let seg0 = grid.metreSegments[0]
        var barG = [Int](repeating: seg0.pulseGroupingID, count: max(1, numBars))
        var barQPB = [Double](repeating: seg0.quartersPerBeat, count: max(1, numBars))
        for seg in grid.metreSegments {
            let lo = max(0, seg.startBar), hi = min(numBars, seg.endBar)
            if hi > lo { for b in lo..<hi { barG[b] = seg.pulseGroupingID; barQPB[b] = seg.quartersPerBeat } }
        }
        var bib = [Double](repeating: 0, count: n)
        var gIDs = [Int](repeating: 0, count: n)
        var qpbs = [Double](repeating: 0, count: n)
        for i in 0..<n {
            let key = bPos[i] + 1e-6
            var lo = 0, hi = numBars
            while lo < hi {
                let mid = (lo + hi) / 2
                if dbArr[mid] <= key { lo = mid + 1 } else { hi = mid }
            }
            let barIdx = lo - 1
            if barIdx < 0 {
                let bpb0 = Double(max(1, seg0.beatsPerBar))
                bib[i] = pythonModulo(bPos[i] - dbArr[0], bpb0)
                gIDs[i] = seg0.pulseGroupingID
                qpbs[i] = seg0.quartersPerBeat
            } else {
                let b = min(barIdx, numBars - 1)
                bib[i] = max(0.0, bPos[i] - dbArr[b])
                gIDs[i] = barG[b]
                qpbs[i] = barQPB[b]
            }
        }
        let confs: [Double]
        if !grid.beatConfidences.isEmpty {
            let c = grid.beatConfidences
            confs = bPos.map { b in
                let r = roundHalfEven(b)
                // `np.rint(b).astype(np.int32)` then clip.
                let idx = r.isFinite ? Int(max(Double(Int32.min), min(Double(Int32.max), r))) : 0
                return c[min(max(idx, 0), c.count - 1)]
            }
        } else {
            confs = [Double](repeating: 0.8, count: n)
        }
        return NoteGridInputs(beatPos: bPos, beatInBar: bib, localIBI: ibis, groupingIDs: gIDs, quartersPerBeat: qpbs, confidence: confs)
    }

    /// Window start indices over the notes (stride 384, overlap 128).
    static func windowStarts(noteCount n: Int) -> [Int] {
        let w = ScorerVocab.m2WindowNotes
        var starts = Array(stride(from: 0, to: max(1, n - w + 1), by: ScorerVocab.m2StrideNotes))
        if starts.isEmpty || starts[starts.count - 1] + w < n {
            let last = max(0, n - w)
            if starts.isEmpty || last != starts[starts.count - 1] { starts.append(last) }
        }
        return starts
    }

    /// `encode_note_window_features` for `notes[range]`: `[512, 64]` features and valid mask.
    static func window(notes allNotes: [ScorerNote], range: Range<Int>, pedals: [ScorerPedal], grid g: NoteGridInputs,
                       offsetSemantics: Double) -> (x: [Float], mask: [Float]) {
        let W = ScorerVocab.m2WindowNotes, D = ScorerVocab.m2FeatureDim
        var feats = [Float](repeating: 0, count: W * D)
        var mask = [Float](repeating: 0, count: W)
        let n = min(range.count, W)
        guard n > 0 else { return (feats, mask) }
        let notes = Array(allNotes[range.lowerBound..<(range.lowerBound + n)])
        let base = range.lowerBound
        for i in 0..<n { mask[i] = 1 }

        let pitches = notes.map { Float($0.pitch) }
        let pitchesI = notes.map(\.pitch)
        let onsets = notes.map { Float($0.onset) }
        let offsets = notes.map { Float($0.offset) }
        let durs = (0..<n).map { max(Float(0.01), offsets[$0] - onsets[$0]) }
        let vels = notes.map { min(Float(127), max(Float(1), Float($0.velocity))) / Float(127.0) }
        let velMean = Double(numpyMean(vels))
        let velStd: Double = {
            let mean = numpyPairwiseSum(vels) / Float(n)
            let sq = vels.map { ($0 - mean) * ($0 - mean) }
            return Double((numpyPairwiseSum(sq) / Float(n)).squareRoot()) + 0.05
        }()

        // Chord clusters (<= 35 ms): size and pitch rank.
        var chordSize = [Float](repeating: 1, count: n)
        var chordRank = [Float](repeating: 0.5, count: n)
        var i = 0
        while i < n {
            var j = i + 1
            let onI = Double(onsets[i])
            while j < n && (Double(onsets[j]) - onI) <= 0.035 { j += 1 }
            let cnt = j - i
            if cnt > 1 {
                let order = (i..<j).sorted { a, b in pitches[a] < pitches[b] || (pitches[a] == pitches[b] && a < b) }
                for k in i..<j { chordSize[k] = Float(cnt) }
                for (r, idx) in order.enumerated() { chordRank[idx] = Float(r) / Float(Double(cnt - 1)) }
            }
            i = j
        }

        var nextSamePitch = [Float](repeating: 4, count: n)
        var lastSeen: [Int: Int] = [:]
        for idx in stride(from: n - 1, through: 0, by: -1) {
            if let nxt = lastSeen[pitchesI[idx]] {
                let gap = onsets[nxt] - onsets[idx]
                nextSamePitch[idx] = gap > 0 ? gap : 0
            }
            lastSeen[pitchesI[idx]] = idx
        }

        var onPed = [Float](repeating: 0, count: n)
        var offPed = [Float](repeating: 0, count: n)
        var pedOv = [Float](repeating: 0, count: n)
        var distPed = [Float](repeating: 2, count: n)
        if !pedals.isEmpty {
            let tMin = Double(onsets[0]) - 5.0
            let tMax = Double(offsets.max()!) + 5.0
            let local = pedals.filter { $0.offset >= tMin && $0.onset <= tMax }
            if !local.isEmpty {
                let pOn = local.map { Float($0.onset) }
                let pOff = local.map { Float($0.offset) }
                var ov = [Float](repeating: 0, count: pOn.count)
                for k in 0..<n {
                    var anyOn = false, anyOff = false
                    var dmin = Float.infinity
                    for p in 0..<pOn.count {
                        ov[p] = max(Float(0), min(offsets[k], pOff[p]) - max(onsets[k], pOn[p]))
                        if pOn[p] - Float(0.04) <= onsets[k] && onsets[k] <= pOff[p] + Float(0.04) { anyOn = true }
                        if pOn[p] - Float(0.05) <= offsets[k] && offsets[k] <= pOff[p] + Float(0.06) { anyOff = true }
                        dmin = min(dmin, abs(offsets[k] - pOff[p]))
                    }
                    pedOv[k] = min(Float(1), numpyPairwiseSum(ov) / max(Float(0.02), durs[k]))
                    onPed[k] = anyOn ? 1 : 0
                    offPed[k] = anyOff ? 1 : 0
                    distPed[k] = dmin
                }
            } else {
                distPed = [Float](repeating: 4, count: n)
            }
        }

        var ioiPrev = [Float](repeating: 0.5, count: n)
        var ioiNext = [Float](repeating: 0.5, count: n)
        var dpPrev = [Float](repeating: 0, count: n)
        var dpNext = [Float](repeating: 0, count: n)
        for k in 1..<max(1, n) {
            let ioi = max(Float(0), onsets[k] - onsets[k - 1])
            ioiPrev[k] = ioi
            ioiNext[k - 1] = ioi
            let dp = min(Float(2), max(Float(-2), (pitches[k] - pitches[k - 1]) / Float(24.0)))
            dpPrev[k] = dp
            dpNext[k - 1] = dp
        }

        feats.withUnsafeMutableBufferPointer { f in
            for k in 0..<n {
                let row = k * D
                let gi = base + k
                let bPos = g.beatPos[gi]
                let bFrac = bPos - bPos.rounded(.down)
                let bNear = bPos - roundHalfEven(bPos)
                let dHalf = min(min(abs(bFrac), abs(bFrac - 0.5)), abs(bFrac - 1.0))
                let dThird = min(min(abs(bFrac), abs(bFrac - 1.0 / 3.0)), min(abs(bFrac - 2.0 / 3.0), abs(bFrac - 1.0)))
                let bib = Float(g.beatInBar[gi])
                let ibi = max(Float(0.12), Float(g.localIBI[gi]))
                let qpb = max(Float(0.25), Float(g.quartersPerBeat[gi]))
                let gid = g.groupingIDs[gi]
                let conf = Float(g.confidence[gi])

                f[row + 0] = (pitches[k] - Float(21.0)) / Float(87.0)
                f[row + 1 + pitchesI[k] % 12] = 1
                f[row + 13] = Float(Double(pitchesI[k] / 12 - 1) / 8.0)
                f[row + 14] = vels[k]
                f[row + 15] = min(Float(3), max(Float(-3), (vels[k] - Float(velMean)) / Float(velStd))) / Float(3.0)
                f[row + 16] = log1p(ioiPrev[k])
                f[row + 17] = log1p(ioiNext[k])
                f[row + 18] = log1p(durs[k])
                f[row + 19] = log1p(nextSamePitch[k])
                f[row + 20] = log1p(chordSize[k]) / Float(2.5)
                f[row + 21] = chordRank[k]
                f[row + 22] = dpPrev[k]
                f[row + 23] = dpNext[k]
                f[row + 24] = Float(offsetSemantics)
                f[row + 25] = log1p(durs[k] / ibi)
                f[row + 26] = log1p(ioiNext[k] / ibi)
                f[row + 27] = onPed[k]
                f[row + 28] = offPed[k]
                f[row + 29] = pedOv[k]
                f[row + 30] = log1p(min(Float(4.0), distPed[k]))
                let ang = (2.0 * Double.pi) * bFrac
                f[row + 31] = Float(sin(ang))
                f[row + 32] = Float(cos(ang))
                f[row + 33] = Float(bNear)
                f[row + 34] = Float(dHalf)
                f[row + 35] = Float(dThird)
                f[row + 36] = min(Float(1.0), bib / Float(8.0))
                let bibInt = min(7, max(0, Int((bib + Float(1e-4)).rounded(.down))))
                f[row + 37 + bibInt] = 1
                f[row + 45] = log2(ibi / Float(0.625))
                f[row + 46] = log2(qpb)
                if gid >= 0 && gid < ScorerVocab.numPulseGroupings { f[row + 47 + gid] = 1 }
                f[row + 57] = conf
                f[row + 58] = bib < Float(0.25) ? 1 : 0
                f[row + 59] = Float(k) / Float(Double(W))
                f[row + 60] = log1p(ioiPrev[k] / ibi)
                f[row + 61] = pitches[k] < Float(55.0) ? 1 : 0
                f[row + 62] = pitches[k] >= Float(64.0) ? 1 : 0
                f[row + 63] = (onPed[k] > Float(0.5) && offPed[k] > Float(0.5)) ? 1 : 0
            }
        }
        return (feats, mask)
    }
}
