//
//  NoteRefinerFeatures.swift
//  PianoTranscriber
//
//  Model 2 (two-pass note refiner) inputs, ported from midi-to-score v0.4.1 (unchanged since v0.3.0):
//  `extract_note_grid_inputs` (`scorer/m2/m2_decode.py`), `encode_note_window_features`
//  (`scorer/m2/features.py`, Pass 1) and `build_pass2_extra_features` (`scorer/m2/model2_nnx.py`).
//  There is no shared encoder: the Pass-2 input is the Pass-1 window features plus the extra features.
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
    /// `extract_note_grid_inputs`; `notes` in reference order.
    static func gridInputs(_ notes: [ScorerNote], grid: BeatGrid) -> NoteGridInputs {
        let n = notes.count
        guard n > 0 else {
            return NoteGridInputs(beatPos: [], beatInBar: [], localIBI: [], groupingIDs: [], quartersPerBeat: [], confidence: [])
        }
        let onsets = notes.map(\.onset)
        let beats = grid.beatsSec
        let nb = beats.count
        var bPos = [Double](repeating: 0, count: n)
        var ibis = [Double](repeating: 0, count: n)
        if nb < 2 {
            let ibi0 = 60.0 / pyMax(grid.tempoBPMMedian, 1e-3)
            let origin = nb == 0 ? 0.0 : beats[0]
            for i in 0..<n {
                bPos[i] = nb == 0 ? onsets[i] / ibi0 : (onsets[i] - origin) / ibi0
                ibis[i] = ibi0
            }
        } else {
            let dt0 = pyMax(1e-4, beats[1] - beats[0])
            let dtn = pyMax(1e-4, beats[nb - 1] - beats[nb - 2])
            for i in 0..<n {
                let on = onsets[i]
                let idx = min(max(searchSortedRight(beats, on) - 1, 0), nb - 2)
                let d0 = npMaximum(1e-4, beats[idx + 1] - beats[idx])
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
        let seg0 = grid.segment(atBeat: 0)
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
            let barIdx = searchSortedRight(dbArr, bPos[i] + 1e-6) - 1
            if barIdx < 0 {
                bib[i] = pythonModulo(bPos[i] - dbArr[0], Double(max(1, seg0.beatsPerBar)))
                gIDs[i] = seg0.pulseGroupingID
                qpbs[i] = seg0.quartersPerBeat
            } else {
                let b = min(barIdx, numBars - 1)
                bib[i] = npMaximum(0.0, bPos[i] - dbArr[b])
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

    /// Window start indices over the notes (512 notes, stride 384), as in `predict_piece_model2`.
    static func windowStarts(noteCount n: Int) -> [Int] {
        let w = ScorerVocab.m2WindowNotes
        var starts = Array(stride(from: 0, to: max(1, n - w + 1), by: ScorerVocab.m2StrideNotes))
        if starts.isEmpty || starts[starts.count - 1] + w < n {
            let last = max(0, n - w)
            if starts.isEmpty || last != starts[starts.count - 1] { starts.append(last) }
        }
        return starts
    }

    /// `encode_note_window_features` for `notes[range]`: Pass-1 input `x` `[512, 64]` (row-major) and `valid_mask` `[512]`.
    static func pass1Window(notes allNotes: [ScorerNote], range: Range<Int>, pedals: [ScorerPedal], grid g: NoteGridInputs,
                            offsetSemantics: Double) -> (x: [Float], mask: [Float]) {
        let W = ScorerVocab.m2WindowNotes, D = ScorerVocab.m2Pass1Dim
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
                // `np.argsort(pitches[i:j])` (quicksort: equal pitches in a cluster of more than 16 notes
                // are not kept in input order). Past 32 notes, where numpy's heapsort fallback could
                // take over, input order (no piano chord in 35 ms has that many notes).
                let order = cnt <= 32
                    ? numpyArgsortQuick((i..<j).map { Double(pitches[$0]) }).map { $0 + i }
                    : (i..<j).sorted { a, b in pitches[a] < pitches[b] || (pitches[a] == pitches[b] && a < b) }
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

    /// `build_pass2_extra_features(..., window_size=None)`: whole-piece `[n, 20]` Pass-2 extra features from the
    /// lead-shifted onsets on the effective grid, staves (`decode_staves_viterbi`, 0 = treble) and the global key.
    /// `noteKeys` (one per note, from a correction UI) replaces the global key note by note.
    static func pass2ExtraFeatures(_ notes: [ScorerNote], grid: BeatGrid, onsetBeats ob: [Double], staffIDs: [Int],
                                   keyFifths: Int, keyMode: String, noteKeys: [ScoreKey]? = nil) -> FloatMatrix {
        let n = notes.count
        var extra = FloatMatrix(rows: n, cols: ScorerVocab.m2Pass2ExtraDim)
        guard n > 0 else { return extra }
        let pitches = notes.map(\.pitch)
        let onSec = notes.map(\.onset)
        let durSec = notes.map { npMaximum(0.01, $0.offset - $0.onset) }
        let st = staffIDs.prefix(n).map { min(max($0, 0), 1) }

        // Bar, beat in bar and beats per bar of each quantised onset.
        let dbArr: [Double] = grid.downbeatIndices.isEmpty ? [0.0] : grid.downbeatIndices.map(Double.init)
        let numBars = dbArr.count
        let seg0 = grid.segment(atBeat: 0)
        let bpb0 = Double(max(1, seg0.beatsPerBar))
        var barBPB = [Double](repeating: bpb0, count: max(1, numBars))
        for seg in grid.metreSegments {
            let lo = max(0, seg.startBar), hi = min(numBars, seg.endBar)
            if hi > lo { for b in lo..<hi { barBPB[b] = Double(max(1, seg.beatsPerBar)) } }
        }
        var bib = [Double](repeating: 0, count: n)
        var bpb = [Double](repeating: 0, count: n)
        for i in 0..<n {
            let barIdx = searchSortedRight(dbArr, ob[i] + 1e-4) - 1
            if barIdx < 0 {
                bib[i] = pythonModulo(ob[i] - dbArr[0], bpb0)
                bpb[i] = bpb0
            } else {
                let b = min(barIdx, numBars - 1)
                var rel = npMaximum(0.0, ob[i] - dbArr[b])
                // Wrap trailing notes past the final downbeat bar.
                if b == numBars - 1 { rel = pythonModulo(rel, barBPB[b]) }
                bib[i] = rel
                bpb[i] = barBPB[b]
            }
        }
        let obFrac = ob.prefix(n).map { pythonModulo($0, 1.0) }
        let distInt = obFrac.map { npMinimum($0, 1.0 - $0) }
        let distDB = (0..<n).map { npMinimum(bib[$0], npMaximum(0.0, bpb[$0] - bib[$0])) }

        // Same-pitch next onset and next bass onset in beats, in quantised-onset order.
        let obKey = ob.prefix(n).map { Int(roundHalfEven($0 * 48.0)) }
        let timeOrder = stableSorted(Array(0..<n)) { obKey[$0] < obKey[$1] }
        var samePitchNext = [Double](repeating: 8.0, count: n)
        var lastPitchBeat: [Int: Double] = [:]
        var nextBass = [Double](repeating: 8.0, count: n)
        var nextBassVal: Double? = nil
        var pos = n - 1
        while pos >= 0 {
            var lo = pos
            while lo > 0 && obKey[timeOrder[lo - 1]] == obKey[timeOrder[pos]] { lo -= 1 }
            for p in lo...pos {
                let ni = timeOrder[p]
                if let nxt = lastPitchBeat[pitches[ni]] { samePitchNext[ni] = pyMin(8.0, pyMax(0.0, nxt - ob[ni])) }
            }
            for p in lo...pos { lastPitchBeat[pitches[timeOrder[p]]] = ob[timeOrder[p]] }
            var hasBass = false
            for p in lo...pos {
                let ni = timeOrder[p]
                if let nb = nextBassVal { nextBass[ni] = pyMin(8.0, pyMax(0.0, nb - ob[ni])) }
                if pitches[ni] < 55 { hasBass = true }
            }
            if hasBass { nextBassVal = ob[timeOrder[lo]] }
            pos = lo - 1
        }

        // Per-staff chord and melodic / rhythmic context across simultaneous quantised-onset groups.
        var dpPrev = [Double](repeating: 0, count: n)
        var dpNext = [Double](repeating: 0, count: n)
        var ioiPrevB = [Double](repeating: 1, count: n)
        var ioiNextB = [Double](repeating: 1, count: n)
        var gapNextS = [Double](repeating: 0.5, count: n)
        var durOverIOI = [Double](repeating: 1, count: n)
        var chordSz = [Double](repeating: 1, count: n)
        var chordRk = [Double](repeating: 0.5, count: n)
        var isTop = [Double](repeating: 1, count: n)
        var isBot = [Double](repeating: 1, count: n)
        func clip(_ x: Double, _ lo: Double, _ hi: Double) -> Double { numpyClip(x, lo, hi) }

        for sID in 0...1 {
            // `np.lexsort((pitch, key))` over the staff's notes in index order.
            let sIdx = stableSorted((0..<n).filter { st[$0] == sID }) {
                obKey[$0] != obKey[$1] ? obKey[$0] < obKey[$1] : pitches[$0] < pitches[$1]
            }
            if sIdx.isEmpty { continue }
            let m = sIdx.count
            var starts = [0]
            for k in 1..<max(1, m) where obKey[sIdx[k]] != obKey[sIdx[k - 1]] { starts.append(k) }
            let ends = Array(starts.dropFirst()) + [m]
            let nGrp = starts.count
            let sOb = sIdx.map { ob[$0] }
            let sOnSec = sIdx.map { onSec[$0] }
            let sDur = sIdx.map { durSec[$0] }
            let sPitch = sIdx.map { pitches[$0] }
            var grpID = [Int](repeating: 0, count: m)
            var grpBeats = [Double](repeating: 0, count: nGrp)
            var grpSecs = [Double](repeating: 0, count: nGrp)
            sOb.withUnsafeBufferPointer { buf in
                for g in 0..<nGrp {
                    let a = starts[g], size = ends[g] - starts[g]
                    for k in a..<ends[g] { grpID[k] = g }
                    // `np.add.reduceat`: first element plus the pairwise sum of the rest.
                    grpBeats[g] = (buf[a] + (size > 1 ? numpyPairwiseSum(buf, a + 1, size - 1) : -0.0)) / Double(size)
                    grpSecs[g] = sOnSec[a..<ends[g]].dropFirst().reduce(sOnSec[a]) { npMinimum($0, $1) }
                }
            }
            for k in 0..<m {
                let g = grpID[k], size = ends[g] - starts[g], posIn = k - starts[g]
                let ni = sIdx[k]
                chordSz[ni] = Double(min(size, 6)) / 6.0
                chordRk[ni] = size == 1 ? 0.5 : Double(posIn) / max(1.0, Double(size - 1))
                isBot[ni] = posIn == 0 ? 1 : 0
                isTop[ni] = posIn == size - 1 ? 1 : 0
            }
            guard nGrp > 1 else {
                for k in 0..<m { durOverIOI[sIdx[k]] = clip(sDur[k] / 0.5, 0.0, 4.0) / 4.0 }
                continue
            }
            let gIOI = (0..<(nGrp - 1)).map { npMaximum(0.0, grpBeats[$0 + 1] - grpBeats[$0]) }
            for k in 0..<m {
                let g = grpID[k], ni = sIdx[k]
                if g > 0 { ioiPrevB[ni] = gIOI[g - 1] }
                if g < nGrp - 1 {
                    ioiNextB[ni] = gIOI[g]
                    let gSec = npMaximum(0.0, grpSecs[g + 1] - sOnSec[k])
                    gapNextS[ni] = gSec
                    durOverIOI[ni] = clip(sDur[k] / npMaximum(0.05, gSec), 0.0, 4.0) / 4.0
                } else {
                    durOverIOI[ni] = clip(sDur[k] / 0.5, 0.0, 4.0) / 4.0
                }
            }
            // Voice-leading pitch deltas to the nearest pitch of the previous / next group.
            func nearestDelta(_ k: Int, to g: Int, forward: Bool) -> Double {
                var best = 0, bestAbs = Int.max
                for q in starts[g]..<ends[g] {
                    let d = forward ? sPitch[q] - sPitch[k] : sPitch[k] - sPitch[q]
                    if abs(d) < bestAbs { bestAbs = abs(d); best = d }
                }
                return clip(Double(best) / 24.0, -1.0, 1.0)
            }
            for k in 0..<m {
                let g = grpID[k], ni = sIdx[k]
                if g > 0 { dpPrev[ni] = nearestDelta(k, to: g - 1, forward: false) }
                if g < nGrp - 1 { dpNext[ni] = nearestDelta(k, to: g + 1, forward: true) }
            }
        }

        let kfNorm = clip(Double(keyFifths) / 7.0, -1.0, 1.0)
        let kmVal: Float = keyMode.lowercased() == "minor" ? 1 : 0
        precondition(noteKeys == nil || noteKeys!.count == n)
        for i in 0..<n {
            extra[i, 0] = Float(st[i])
            extra[i, 1] = Float(obFrac[i])
            extra[i, 2] = Float(clip((bpb[i] - bib[i]) / npMaximum(1.0, bpb[i]), 0.0, 1.0))
            extra[i, 3] = Float(dpPrev[i])
            extra[i, 4] = Float(dpNext[i])
            extra[i, 5] = Float(clip(log1p(npMaximum(0.0, ioiPrevB[i])) / 3.0, 0.0, 2.0))
            extra[i, 6] = Float(clip(log1p(npMaximum(0.0, ioiNextB[i])) / 3.0, 0.0, 2.0))
            extra[i, 7] = Float(clip(log1p(npMaximum(0.0, gapNextS[i])) / 2.0, 0.0, 2.0))
            extra[i, 8] = Float(samePitchNext[i] / 8.0)
            extra[i, 9] = Float(nextBass[i] / 8.0)
            extra[i, 10] = Float(chordSz[i])
            extra[i, 11] = Float(chordRk[i])
            extra[i, 12] = Float(isTop[i])
            extra[i, 13] = Float(isBot[i])
            extra[i, 14] = Float(durOverIOI[i])
            extra[i, 15] = Float(clip(bib[i] / npMaximum(1.0, bpb[i]), 0.0, 1.0))
            extra[i, 16] = distDB[i] < 1e-3 ? 1 : 0
            extra[i, 17] = distInt[i] < 1e-3 ? 1 : 0
            if let key = noteKeys?[i] {
                extra[i, 18] = Float(clip(Double(key.fifths) / 7.0, -1.0, 1.0))
                extra[i, 19] = key.mode.lowercased() == "minor" ? 1 : 0
            } else {
                extra[i, 18] = Float(kfNorm)
                extra[i, 19] = kmVal
            }
        }
        return extra
    }

    /// Pass-2 input `x` `[512, 84]`: the Pass-1 window features followed by the window's rows of `extra` (zero-padded).
    static func pass2Window(pass1X: [Float], extra: FloatMatrix, start: Int) -> [Float] {
        let W = ScorerVocab.m2WindowNotes, d1 = ScorerVocab.m2Pass1Dim, dx = extra.cols, d2 = d1 + dx
        let cnt = min(W, extra.rows - start)
        var x = [Float](repeating: 0, count: W * d2)
        for r in 0..<W {
            for c in 0..<d1 { x[r * d2 + c] = pass1X[r * d1 + c] }
            if r < cnt { for c in 0..<dx { x[r * d2 + d1 + c] = extra[start + r, c] } }
        }
        return x
    }

    // MARK: numpy / Python scalar semantics

    /// `np.searchsorted(a, v, side="right")`.
    private static func searchSortedRight(_ a: [Double], _ v: Double) -> Int {
        var lo = 0, hi = a.count
        while lo < hi {
            let mid = (lo + hi) / 2
            if a[mid] <= v { lo = mid + 1 } else { hi = mid }
        }
        return lo
    }

    /// `np.maximum(a, b)` / `np.minimum(a, b)` (first argument wins ties and NaN).
    @inline(__always) private static func npMaximum(_ a: Double, _ b: Double) -> Double { (a >= b || a.isNaN) ? a : b }
    @inline(__always) private static func npMinimum(_ a: Double, _ b: Double) -> Double { (a <= b || a.isNaN) ? a : b }
    /// Python's built-in `min(a, b)`.
    @inline(__always) private static func pyMin(_ a: Double, _ b: Double) -> Double { b < a ? b : a }
}
