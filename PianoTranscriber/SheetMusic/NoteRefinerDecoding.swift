//
//  NoteRefinerDecoding.swift
//  PianoTranscriber
//
//  Model 2 (two-pass note refiner) window stitching and structured decoding, ported from
//  midi-to-score v0.4.3: the stitching (with the full-window voice pointer), lead-shift and quantised-note
//  parts of `predict_piece_model2` (`scorer/m2/train_model2.py`) and `decode_onsets_structured`,
//  `decode_staves_viterbi`, `compute_duration_candidates`, `refine_durations_by_voice_lane` and
//  `decode_durations_and_voices_coupled` (`scorer/m2/m2_decode.py`). The voice beam is in VoiceDecoding.swift;
//  key and spelling are decoded elsewhere.
//

import Foundation

/// Raw Pass-1 outputs of one window (batch dimension dropped, row-major).
struct NoteRefinerPass1Outputs: Sendable {
    /// `[512, 29]` onset-offset class logits.
    var onsetLogits: [Float]
    /// `[3]` beat-scale logits (half, one, double).
    var scaleLogits: [Float]
    /// `[512, 2]` staff logits (treble, bass).
    var staffLogits: [Float]
}

/// Raw Pass-2 outputs of one window (batch dimension dropped, row-major).
struct NoteRefinerPass2Outputs: Sendable {
    /// `[512]` continuous log2 duration in quarters.
    var durationLogQ: [Float]
    /// `[512, 25]` duration class logits.
    var durationLogits: [Float]
    /// `[512, 7]` diatonic step logits.
    var spellingLogits: [Float]
    /// `[512, 514]` voice logits: pointers to the window's notes 0...511 (only earlier notes are legal),
    /// new voice, chord mate.
    var voiceLogits: [Float]
}

/// Stitched Pass-1 outputs (float64, `[n, C]` row-major).
struct NoteRefinerPass1Stitched: Sendable {
    var onsetLogits: [Double]
    var staffLogits: [Double]
    /// Mean beat-scale probabilities (`metadata["scale_probs"]`).
    var scaleProbs: [Float]
}

/// Stitched Pass-2 outputs (`[n, C]` row-major). The spelling logits are not stitched: v0.4.3 spells with ps13.
struct NoteRefinerPass2Stitched: Sendable {
    /// `[n, 25]` float64.
    var durationLogits: [Double]
    /// `[n]` float64.
    var durationLogQ: [Double]
    /// `[n, 2]` voice log-probabilities of (new voice, chord mate) (`stitched_v_spec`, float32 values widened;
    /// the `acc_v_spec` argument of `assign_voices_structured`).
    var voiceSpec: [Double]
    /// `[n, 511]` float32 look-back voice log-probabilities, lag k (1-based) in column k - 1; -1e9 where no window
    /// covered that lag (`stitched_v_lb`, the `voice_lookback_logp` argument of `assign_voices_structured`).
    var voiceLookbackLogp: [Float]
}

/// `decode_onsets_structured` result.
struct NoteRefinerOnsets: Sendable {
    var onsetBeats: [Double]
    var isGrace: [Bool]
    var onsetClasses: [Int]
    /// `beat_modes`: beat index -> true for "ternary", false for "binary".
    var beatIsTernary: [Int: Bool]
}

/// The lead-shift step of `predict_piece_model2` after onset decoding.
struct NoteRefinerLeadShift: Sendable {
    /// Beats prepended to the grid (0 to 4).
    var leadShift: Int
    /// Whole bars prepended in front of the old first downbeat (bar indices on `grid` are the old ones plus this).
    var extraBars: Int
    /// The effective grid every later stage uses (the input grid when `leadShift` is 0).
    var grid: BeatGrid
    /// Onsets on `grid`, never negative.
    var onsetBeats: [Double]
    /// `beat_modes` keyed by beats of `grid`.
    var beatIsTernary: [Int: Bool]
}

/// Final note durations (`dur_quarters`, `is_grace_out`, `dur_classes`).
struct NoteRefinerDurations: Sendable, Equatable {
    var durationQuarters: [Double]
    var isGrace: [Bool]
    var classes: [Int]
}

/// `compute_duration_candidates` output (row-major `[n, 24]` scores, `[n, topK]` candidates, best first).
struct DurationCandidates: Sendable {
    var topK: Int
    var baseScores: [Double]
    var topKClasses: [Int]
    var topKDurs: [Double]
    var topKScores: [Double]
    var isGraceOut: [Bool]
    var effSoundDurSec: [Double]
    var onsetQ: [Double]
    var obKey: [Int]
    var barRemQ: [Double]
    var underPedal: [Bool]
    var onSec: [Double]
}

/// The steps of `decode_durations_and_voices_coupled`, for tests and traces.
struct CoupledDecode: Sendable {
    var candidates: DurationCandidates
    /// Voices after each voice pass (two).
    var voicePasses: [[Int]]
    /// Each lane refinement's result (one, or two when the second voice pass changed the voices).
    var laneRefines: [NoteRefinerDurations]
    var durations: NoteRefinerDurations
}

/// Everything the voice, key and spelling stages need after the note refiner.
struct NoteRefinerPrediction: Sendable {
    /// Quantised notes with durations and voices, before spelling (default spelling), on `grid`.
    var qnotes: [QuantizedNote]
    /// The effective grid (`diag["effective_grid"]`): every later stage and the score use it.
    var grid: BeatGrid
    /// The caller's key overrides in bars of `grid` (the effective grid).
    var keyOverrides: [KeySegment]
    var pass1: NoteRefinerPass1Stitched
    var pass2: NoteRefinerPass2Stitched
    /// Raw `decode_onsets_structured` output on the input grid (may be negative).
    var onsets: NoteRefinerOnsets
    var leadShift: NoteRefinerLeadShift
    var staffIDs: [Int]
    var coupled: CoupledDecode
    var durations: NoteRefinerDurations { coupled.durations }
    /// Global key from the caller's `estimate_key_signature` (`kf`, `km`).
    var keyFifths: Int
    var keyMode: String
}

enum NoteRefinerDecoding {
    private static let onsetOffsetBeats = ScorerVocab.onsetOffsetBeats
    private static let durationQuartersVocab = ScorerVocab.durationQuartersVocab
    private static let numOffsetClasses = 27
    private static let graceClass = 27
    private static let fallbackClass = 28
    private static let numOnsetClasses = 29
    private static let numDurationClasses = 25

    // MARK: Window weights

    /// Center-weighted triangular window weights (float32, floor 0.1).
    static let triangularWeights: [Float] = {
        let w = ScorerVocab.m2WindowNotes
        return (0..<w).map { i in
            let t = min(Float(i + 1), Float(w - i))
            return max(Float(0.1), t / Float(Double(w) * 0.5))
        }
    }()

    /// The `ww` of a window at `start` covering `count` of `total` notes (edge windows floored at 0.5).
    static func windowWeights(start s: Int, count cnt: Int, total n: Int) -> [Float] {
        var ww = Array(triangularWeights[0..<cnt])
        if s == 0 || s + cnt >= n { ww = ww.map { $0 >= 0.5 ? $0 : Float(0.5) } }
        return ww
    }

    // MARK: Pass 1

    /// Pass-1 stitching of `predict_piece_model2`: weighted mean onset / staff logits and the mean scale probabilities.
    /// `outputs[k]` belongs to the window at `starts[k]`.
    static func stitchPass1(starts: [Int], outputs: [NoteRefinerPass1Outputs], noteCount n: Int) -> NoteRefinerPass1Stitched {
        let nOn = numOnsetClasses
        var accOnset = [Double](repeating: 0, count: n * nOn)
        var accStaff = [Double](repeating: 0, count: n * 2)
        var wNode = [Double](repeating: 0, count: n)
        var scaleSum = [Double](repeating: 0, count: 3)
        var scaleW = 0.0
        for (s, out) in zip(starts, outputs) {
            let cnt = min(ScorerVocab.m2WindowNotes, n - s)
            let ww = windowWeights(start: s, count: cnt, total: n)
            for i in 0..<cnt {
                let gi = s + i
                for c in 0..<nOn { accOnset[gi * nOn + c] += Double(out.onsetLogits[i * nOn + c] * ww[i]) }
                for c in 0..<2 { accStaff[gi * 2 + c] += Double(out.staffLogits[i * 2 + c] * ww[i]) }
                wNode[gi] += Double(ww[i])
            }
            for k in 0..<3 { scaleSum[k] += Double(out.scaleLogits[k]) * Double(cnt) }
            scaleW += Double(cnt)
        }
        for i in 0..<n {
            let w = npMaximum(wNode[i], 1e-6)
            for c in 0..<nOn { accOnset[i * nOn + c] /= w }
            for c in 0..<2 { accStaff[i * 2 + c] /= w }
        }
        var meanScale = scaleSum.map { $0 / pyMax(1.0, scaleW) }
        let mx = meanScale.max()!
        meanScale = meanScale.map { $0 - mx }
        let p = meanScale.map { Foundation.exp($0) }
        let denom = npMaximum(1e-12, numpyPairwiseSum(p))
        return NoteRefinerPass1Stitched(onsetLogits: accOnset, staffLogits: accStaff, scaleProbs: p.map { Float($0 / denom) })
    }

    /// `_build_onset_mode_penalties`: `(binary_pen, ternary_pen)` over the 29 onset classes.
    private static let modePenalties: (binary: [Double], ternary: [Double]) = {
        var bin = [Double](repeating: 0, count: 29), ter = [Double](repeating: 0, count: 29)
        for (idx, val) in onsetOffsetBeats.enumerated() {
            let av = abs(val)
            if av < 1e-4 || abs(av - 1.0) < 1e-4 { continue }
            if abs(av - 0.5) < 1e-4 { ter[idx] = -0.10; continue }
            func isSub(_ k: Double) -> Bool { abs(av * k - roundHalfEven(av * k)) < 1e-3 }
            if isSub(4) || isSub(8) {
                ter[idx] = -0.85
            } else if isSub(3) || isSub(6) || isSub(12) {
                bin[idx] = -0.85
            }
        }
        bin[28] = -0.45
        ter[28] = -0.45
        return (bin, ter)
    }()

    /// `decode_onsets_structured`: chord-pooled onset classes with a binary / ternary beat-subdivision DP.
    /// `onsetLogits` is the stitched `[n, 29]`; `beatPos` from `NoteRefinerFeatures.gridInputs`. With
    /// `allowNegativeLead` onsets before beat 0 are kept (for `applyLeadShift`), else clamped at 0.
    static func decodeOnsets(notes: [ScorerNote], beatPos bPos: [Double], onsetLogits: [Double], grid: BeatGrid,
                             allowNegativeLead: Bool) -> NoteRefinerOnsets {
        let n = notes.count
        guard n > 0 else { return NoteRefinerOnsets(onsetBeats: [], isGrace: [], onsetClasses: [], beatIsTernary: [:]) }
        let nC = numOnsetClasses, nOff = numOffsetClasses
        let logProbs = logSoftmax64(onsetLogits, cols: nC)
        let onSec = notes.map(\.onset)

        // 1. Simultaneous attacks (<= 35 ms from the anchor, <= 25 ms steps, no repeated pitch).
        var clusters: [[Int]] = []
        var i = 0
        while i < n {
            var j = i + 1
            var seen: Set<Int> = [notes[i].pitch]
            while j < n && (onSec[j] - onSec[i]) <= 0.035 && (onSec[j] - onSec[j - 1]) <= 0.025 && !seen.contains(notes[j].pitch) {
                seen.insert(notes[j].pitch)
                j += 1
            }
            let raw = Array(i..<j)
            if raw.count > 1 {
                let graceProb = { (idx: Int) in Foundation.exp(logProbs[idx * nC + graceClass]) }
                let main = raw.filter { graceProb($0) <= 0.65 }
                for gi in raw where graceProb(gi) > 0.65 { clusters.append([gi]) }
                if !main.isEmpty { clusters.append(main) }
            } else {
                clusters.append(raw)
            }
            i = j
        }

        // 2. Pool member log-probabilities into the cluster's shared integer beat.
        let nClusters = clusters.count
        var clusterNearB = [Int](repeating: 0, count: nClusters)
        var clusterMedBP = [Double](repeating: 0, count: nClusters)
        var clusterIsGrace = [Bool](repeating: false, count: nClusters)
        var clusterScores = [[Double]](repeating: [Double](repeating: -1e9, count: nC), count: nClusters)
        for (ci, grp) in clusters.enumerated() {
            let med = numpyMedian(grp.map { bPos[$0] })
            let nearB = Int(roundHalfEven(med))
            clusterMedBP[ci] = med
            clusterNearB[ci] = nearB
            if grp.count == 1 && argmax(logProbs, grp[0] * nC, nC) == graceClass {
                clusterIsGrace[ci] = true
                clusterScores[ci] = Array(logProbs[(grp[0] * nC)..<((grp[0] + 1) * nC)])
                continue
            }
            var acc = [Double](repeating: 0, count: nC)
            var cnt = [Double](repeating: 0, count: nC)
            for ni in grp {
                let shift = Int(roundHalfEven(bPos[ni])) - nearB
                let lp = ni * nC
                if shift == 0 {
                    for oc in 0..<nOff { acc[oc] += logProbs[lp + oc]; cnt[oc] += 1.0 }
                } else {
                    for oc in 0..<nOff {
                        let shifted = onsetOffsetBeats[oc] + Double(shift)
                        var k = 0
                        for c in 1..<nOff where abs(onsetOffsetBeats[c] - shifted) < abs(onsetOffsetBeats[k] - shifted) { k = c }
                        if abs(onsetOffsetBeats[k] - shifted) < 1e-3 {
                            acc[k] += logProbs[lp + oc]
                            cnt[k] += 1.0
                        }
                    }
                }
                acc[graceClass] += logProbs[lp + graceClass]
                cnt[graceClass] += 1.0
                acc[fallbackClass] += logProbs[lp + fallbackClass]
                cnt[fallbackClass] += 1.0
            }
            let sz = Double(grp.count)
            var meanLP = (0..<nC).map { (acc[$0] - 4.0 * npMaximum(0.0, sz - cnt[$0])) / sz }
            if grp.count > 1 { meanLP[graceClass] = -1e9 }
            clusterScores[ci] = meanLP
        }

        // 3. Two-state (binary / ternary) Viterbi over the beats holding non-grace clusters.
        var beatToClusters: [Int: [Int]] = [:]
        for ci in 0..<nClusters where !clusterIsGrace[ci] {
            beatToClusters[Int(clusterMedBP[ci].rounded(.down)), default: []].append(ci)
        }
        let activeBeats = beatToClusters.keys.sorted()
        var beatIsTernary: [Int: Bool] = [:]
        let pen = modePenalties
        if !activeBeats.isEmpty {
            let nAct = activeBeats.count
            var dp = [[Double]](repeating: [0, 0], count: nAct)
            var back = [[Int]](repeating: [0, 0], count: nAct)
            for (t, bIdx) in activeBeats.enumerated() {
                let seg = grid.segment(atBeat: max(0, bIdx))
                let compound = ScorerVocab.pulseGroupingIsCompound[seg.pulseGroupingID]
                var emBin = compound ? 0.0 : 0.15
                var emTer = compound ? 0.25 : 0.0
                for ci in beatToClusters[bIdx]! {
                    let sc = clusterScores[ci]
                    let wC = Double(clusters[ci].count).squareRoot()
                    emBin += wC * maxOf((0..<nC).map { sc[$0] + pen.binary[$0] })
                    emTer += wC * maxOf((0..<nC).map { sc[$0] + pen.ternary[$0] })
                }
                if t == 0 {
                    dp[0] = [emBin, emTer]
                } else {
                    let tPen = activeBeats[t] - activeBeats[t - 1] <= 2 ? 0.35 : 0.10
                    for (cur, em) in [(0, emBin), (1, emTer)] {
                        let s0 = dp[t - 1][0] - (cur == 0 ? 0.0 : tPen)
                        let s1 = dp[t - 1][1] - (cur == 1 ? 0.0 : tPen)
                        if s0 >= s1 {
                            dp[t][cur] = s0 + em
                            back[t][cur] = 0
                        } else {
                            dp[t][cur] = s1 + em
                            back[t][cur] = 1
                        }
                    }
                }
            }
            var modes = [Int](repeating: 0, count: nAct)
            modes[nAct - 1] = dp[nAct - 1][1] > dp[nAct - 1][0] ? 1 : 0
            for t in stride(from: nAct - 2, through: 0, by: -1) { modes[t] = back[t + 1][modes[t + 1]] }
            for (t, bIdx) in activeBeats.enumerated() { beatIsTernary[bIdx] = modes[t] == 1 }
        }

        // 4. Best class and raw onset per cluster.
        var clusterBestOC = [Int](repeating: 0, count: nClusters)
        var clusterRawQ = [Double](repeating: 0, count: nClusters)
        var clusterIsFB = [Bool](repeating: false, count: nClusters)
        for ci in 0..<nClusters {
            if clusterIsGrace[ci] {
                clusterBestOC[ci] = graceClass
                clusterRawQ[ci] = clusterMedBP[ci]
                continue
            }
            let ternary = beatIsTernary[Int(clusterMedBP[ci].rounded(.down))] ?? false
            let modePen = ternary ? pen.ternary : pen.binary
            var sc = (0..<nC).map { clusterScores[ci][$0] + modePen[$0] }
            sc[graceClass] = -1e9
            let best = argmax(sc, 0, nC)
            clusterBestOC[ci] = best
            if best < nOff {
                clusterRawQ[ci] = Double(clusterNearB[ci]) + onsetOffsetBeats[best]
            } else {
                clusterIsFB[ci] = true
                clusterRawQ[ci] = clusterMedBP[ci]
            }
        }

        // 5. Fallback clusters: the local non-fallback beat shift, snapped to the beat's grid and kept between
        // the nearest reliable neighbours.
        let reliable = { (k: Int) in !clusterIsGrace[k] && !clusterIsFB[k] }
        for ci in 0..<nClusters where clusterIsFB[ci] {
            let bp = clusterMedBP[ci]
            var deltas: [Double] = []
            for k in max(0, ci - 6)..<min(nClusters, ci + 7) where k != ci && reliable(k) {
                if abs(clusterMedBP[k] - bp) <= 4.0 { deltas.append(clusterRawQ[k] - clusterMedBP[k]) }
            }
            var shiftInt = 0.0
            if !deltas.isEmpty {
                let medDelta = numpyMedian(deltas)
                if abs(medDelta) >= 0.45 { shiftInt = roundHalfEven(medDelta) }
            }
            let subDiv = (beatIsTernary[Int(bp.rounded(.down))] ?? false) ? 3.0 : 4.0
            var cand = roundHalfEven((bp + shiftInt) * subDiv) / subDiv
            let prevQ = stride(from: ci - 1, through: 0, by: -1).first(where: reliable).map { clusterRawQ[$0] }
            let nextQ = (ci + 1..<nClusters).first(where: reliable).map { clusterRawQ[$0] }
            if let p = prevQ, let q = nextQ, p <= q {
                cand = pyMin(pyMax(cand, p), q)
            } else if let p = prevQ, cand < p {
                cand = p
            } else if let q = nextQ, cand > q {
                cand = q
            }
            clusterRawQ[ci] = cand
        }

        // 6. Emit quantised onsets and classes.
        var onsetBeats = [Double](repeating: 0, count: n)
        var isGrace = [Bool](repeating: false, count: n)
        var onsetClasses = [Int](repeating: 0, count: n)
        for (ci, grp) in clusters.enumerated() {
            if clusterIsGrace[ci] {
                for ni in grp {
                    onsetBeats[ni] = allowNegativeLead ? bPos[ni] : pyMax(0.0, bPos[ni])
                    isGrace[ni] = true
                    onsetClasses[ni] = graceClass
                }
                continue
            }
            let qOnB = allowNegativeLead ? clusterRawQ[ci] : pyMax(0.0, clusterRawQ[ci])
            for ni in grp {
                onsetBeats[ni] = qOnB
                isGrace[ni] = false
                onsetClasses[ni] = clusterBestOC[ci]
            }
        }
        return NoteRefinerOnsets(onsetBeats: onsetBeats, isGrace: isGrace, onsetClasses: onsetClasses, beatIsTernary: beatIsTernary)
    }

    /// The lead-shift step of `predict_piece_model2`: when onsets were decoded before the grid's first beat
    /// (no beat / downbeat lock), prepend up to 4 beats (and whole bars in front of the first downbeat) so
    /// they land at beat >= 0; otherwise clamp them at 0. `onsets` from `decodeOnsets(allowNegativeLead:)`.
    static func applyLeadShift(_ onsets: NoteRefinerOnsets, grid: BeatGrid, hasBeatOrDownbeatLock: Bool) -> NoteRefinerLeadShift {
        let raw = onsets.onsetBeats
        let nonGrace = raw.indices.filter { !onsets.isGrace[$0] }.map { raw[$0] }
        let clamped = raw.map { npMaximum(0.0, $0) }
        let unchanged = NoteRefinerLeadShift(leadShift: 0, extraBars: 0, grid: grid, onsetBeats: clamped,
                                             beatIsTernary: onsets.beatIsTernary)
        guard !hasBeatOrDownbeatLock, let minOn = nonGrace.min(), minOn < -1e-4, grid.beatsSec.count >= 2 else {
            return unchanged
        }
        let leadShift = min(4, Int((-minOn - 1e-4).rounded(.up)))
        guard leadShift > 0 else { return unchanged }

        // Spacing of the new beats: median of the first (up to 7) valid IBIs, clipped to [0.15, 3] s.
        let head = Array(grid.beatsSec.prefix(8))
        let valid = zip(head.dropFirst(), head).map { $0 - $1 }.filter { $0.isFinite && $0 > 1e-3 }
        let ibi0 = valid.isEmpty ? clip(60.0 / pyMax(grid.tempoBPMMedian, 20.0), 0.15, 3.0) : clip(numpyMedian(valid), 0.15, 3.0)
        let b0 = grid.beatsSec[0]
        let prepBeats = (0..<leadShift).map { k in b0 - ibi0 * Double(leadShift - k) }
        var newDBs = grid.downbeatIndices.map { $0 + leadShift }
        let bpb0 = max(1, grid.segment(atBeat: 0).beatsPerBar)
        var extraBars = 0
        if !newDBs.isEmpty {
            while newDBs[0] >= bpb0 {
                newDBs.insert(newDBs[0] - bpb0, at: 0)
                extraBars += 1
            }
        }
        var newSegs = grid.metreSegments
        if extraBars > 0 && !newSegs.isEmpty {
            for s in newSegs.indices {
                if s > 0 { newSegs[s].startBar += extraBars } else { newSegs[s].startBar = 0 }
                newSegs[s].endBar += extraBars
            }
        }
        let newConfs = grid.beatConfidences.isEmpty ? [] : [Double](repeating: 0.5, count: leadShift) + grid.beatConfidences
        var eff = BeatGrid(beatsSec: prepBeats + grid.beatsSec, downbeatIndices: newDBs, metreSegments: newSegs,
                           pickupBeats: newDBs.first ?? 0, tempoBPMMedian: grid.tempoBPMMedian, beatConfidences: newConfs,
                           dpScore: grid.dpScore, numCandidates: grid.numCandidates)
        eff.debug = grid.debug
        let shift = Double(leadShift)
        var modes: [Int: Bool] = [:]
        for (b, ternary) in onsets.beatIsTernary { modes[b + leadShift] = ternary }
        return NoteRefinerLeadShift(leadShift: leadShift, extraBars: extraBars, grid: eff,
                                    onsetBeats: raw.map { npMaximum(0.0, $0 + shift) }, beatIsTernary: modes)
    }

    /// `_hand_span_penalty`.
    private static func handSpanPenalty(_ span: Int) -> Double {
        if span <= 12 { return 0.0 }
        var p = -0.60 * Double(span - 12)
        if span > 15 { p -= 1.50 * Double(span - 15) }
        return p
    }

    /// `decode_staves_viterbi`: per-note staff ids (0 = treble / right hand, 1 = bass / left hand).
    static func decodeStaves(notes: [ScorerNote], onsetBeats: [Double], staffLogits: [Double]) -> [Int] {
        let n = notes.count
        guard n > 0 else { return [] }
        let logP = logSoftmax64(staffLogits, cols: 2)
        let pitches = notes.map(\.pitch)
        let onSec = notes.map(\.onset)

        // Simultaneous quantised-onset slices, each ordered by (pitch, index).
        var bySlice: [Int: [Int]] = [:]
        for i in 0..<n { bySlice[Int(roundHalfEven(onsetBeats[i] * 48.0)), default: []].append(i) }
        let slices = bySlice.keys.sorted().map { k in
            bySlice[k]!.sorted { pitches[$0] != pitches[$1] ? pitches[$0] < pitches[$1] : $0 < $1 }
        }
        let m = slices.count

        struct Candidate {
            var assign: [Int]
            var em: Double
            var rh: (min: Int, max: Int)?
            var lh: (min: Int, max: Int)?
        }
        var cands: [[Candidate]] = []
        var sliceSec = [Double](repeating: 0, count: m)
        for (si, idxs) in slices.enumerated() {
            sliceSec[si] = idxs.map { onSec[$0] }.min()!
            let k = idxs.count
            var raw: [[Int]] = (0...k).map { split in (0..<k).map { $0 < split ? 1 : 0 } }
            let argmaxA = idxs.map { logP[$0 * 2 + 1] > logP[$0 * 2] ? 1 : 0 }
            if !raw.contains(argmaxA) { raw.append(argmaxA) }
            var scored: [Candidate] = []
            for a in raw {
                var em = 0.0
                var rh: [Int] = [], lh: [Int] = []
                for (r, idx) in idxs.enumerated() {
                    em += logP[idx * 2 + a[r]]
                    if a[r] == 0 { rh.append(pitches[idx]) } else { lh.append(pitches[idx]) }
                }
                let rhR = rh.isEmpty ? nil : (min: rh.min()!, max: rh.max()!)
                let lhR = lh.isEmpty ? nil : (min: lh.min()!, max: lh.max()!)
                if let r = rhR { em += handSpanPenalty(r.max - r.min) }
                if let l = lhR { em += handSpanPenalty(l.max - l.min) }
                if let l = lhR, let r = rhR, l.max > r.min { em -= 1.20 + 0.15 * Double(l.max - r.min) }
                scored.append(Candidate(assign: a, em: em, rh: rhR, lh: lhR))
            }
            cands.append(scored)
        }

        var dpScores: [[Double]] = [cands[0].map(\.em)]
        var backPtrs: [[Int]] = [[Int](repeating: 0, count: cands[0].count)]
        for si in 1..<max(1, m) {
            let dt = pyMax(0.0, sliceSec[si] - sliceSec[si - 1])
            let prev = cands[si - 1]
            let prevDP = dpScores[si - 1]
            // Stepwise monophonic lines keep to one hand.
            let bothMono = slices[si].count == 1 && slices[si - 1].count == 1
            let monoStep = bothMono ? abs(pitches[slices[si][0]] - pitches[slices[si - 1][0]]) : 999
            let monoSwitchPen = bothMono && dt <= 1.20 && monoStep <= 4 ? 1.50 : (bothMono && dt <= 1.20 && monoStep <= 7 ? 0.70 : 0.0)
            var curDP: [Double] = [], curBP: [Int] = []
            for c in cands[si] {
                var bestVal = -1e18
                var bestPI = 0
                for (pi, p) in prev.enumerated() {
                    var trans = 0.0
                    if monoSwitchPen > 0.0 && ((c.rh != nil) != (p.rh != nil)) { trans -= monoSwitchPen }
                    if dt <= 0.30 {
                        if dt <= 0.08 {
                            if let rc = c.rh, let rp = p.rh {
                                let comb = max(rc.max, rp.max) - min(rc.min, rp.min)
                                if comb > 13 { trans -= 0.40 * Double(comb - 13) }
                            }
                            if let lc = c.lh, let lp = p.lh {
                                let comb = max(lc.max, lp.max) - min(lc.min, lp.min)
                                if comb > 13 { trans -= 0.40 * Double(comb - 13) }
                            }
                        }
                        if dt <= 0.25 {
                            if let rc = c.rh, let rp = p.rh {
                                let jump = abs(0.5 * Double(rc.min + rc.max) - 0.5 * Double(rp.min + rp.max))
                                if jump > 14.0 { trans -= 0.12 * (jump - 14.0) }
                            }
                            if let lc = c.lh, let lp = p.lh {
                                let jump = abs(0.5 * Double(lc.min + lc.max) - 0.5 * Double(lp.min + lp.max))
                                if jump > 14.0 { trans -= 0.12 * (jump - 14.0) }
                            }
                        }
                        if dt <= 0.20 {
                            if let rc = c.rh, let lp = p.lh, rc.min < lp.max { trans -= 0.25 }
                            if let lc = c.lh, let rp = p.rh, lc.max > rp.min { trans -= 0.25 }
                        }
                    }
                    let val = prevDP[pi] + trans + c.em
                    if val > bestVal {
                        bestVal = val
                        bestPI = pi
                    }
                }
                curDP.append(bestVal)
                curBP.append(bestPI)
            }
            dpScores.append(curDP)
            backPtrs.append(curBP)
        }

        var chosen = [Int](repeating: 0, count: m)
        chosen[m - 1] = argmax(dpScores[m - 1], 0, dpScores[m - 1].count)
        for si in stride(from: m - 2, through: 0, by: -1) { chosen[si] = backPtrs[si + 1][chosen[si + 1]] }
        var staffIDs = [Int](repeating: 0, count: n)
        for (si, idxs) in slices.enumerated() {
            let a = cands[si][chosen[si]].assign
            for (r, idx) in idxs.enumerated() { staffIDs[idx] = a[r] }
        }
        return staffIDs
    }

    // MARK: Pass 2

    /// Pass-2 stitching of `predict_piece_model2`: weighted mean duration logits, `duration_log_q` and the
    /// full-window voice pointer. Each window's voice logits are anchored to its `new_voice` logit; a note's
    /// pointer to the note `d + 1` back is averaged over the windows holding both (edge weight
    /// `min(w_i, w_j)`), then `_finalize_stitched_voice_log_probs` normalises each note once over its legal
    /// classes. `outputs[k]` belongs to the window at `starts[k]`.
    static func stitchPass2(starts: [Int], outputs: [NoteRefinerPass2Outputs], noteCount n: Int) -> NoteRefinerPass2Stitched {
        let nDur = numDurationClasses
        let lags = ScorerVocab.m2VoiceLags
        let nV = ScorerVocab.m2VoiceLogits
        let specOff = ScorerVocab.m2WindowNotes
        var accDur = [Double](repeating: 0, count: n * nDur)
        var accDurLog = [Double](repeating: 0, count: n)
        var accVSpec = [Double](repeating: 0, count: n * 2)
        var accVLB = [Double](repeating: 0, count: n * lags)
        var wVLB = [Double](repeating: 0, count: n * lags)
        var wNode = [Double](repeating: 0, count: n)
        for (s, out) in zip(starts, outputs) {
            let cnt = min(ScorerVocab.m2WindowNotes, n - s)
            let ww = windowWeights(start: s, count: cnt, total: n)
            let vo = out.voiceLogits
            for i in 0..<cnt {
                let gi = s + i
                let w = ww[i]
                for c in 0..<nDur { accDur[gi * nDur + c] += Double(out.durationLogits[i * nDur + c] * w) }
                accDurLog[gi] += Double(out.durationLogQ[i] * w)
                let anchor = Double(vo[i * nV + specOff])
                for c in 0..<2 { accVSpec[gi * 2 + c] += (Double(vo[i * nV + specOff + c]) - anchor) * Double(w) }
                wNode[gi] += Double(w)
                // Pointer from note i to the earlier note j of this window, lag i - j (column i - j - 1).
                for j in 0..<i {
                    let wEdge = Double(min(w, ww[j]))
                    let k = gi * lags + (i - j - 1)
                    accVLB[k] += (Double(vo[i * nV + j]) - anchor) * wEdge
                    wVLB[k] += wEdge
                }
            }
        }
        for i in 0..<n {
            let w = npMaximum(wNode[i], 1e-6)
            for c in 0..<nDur { accDur[i * nDur + c] /= w }
            accDurLog[i] /= w
            wNode[i] = w
        }
        let (vLB, vSpec) = finalizeStitchedVoiceLogProbs(accVLB: accVLB, wVLB: wVLB, accVSpec: accVSpec, wNode: wNode, lags: lags)
        return NoteRefinerPass2Stitched(durationLogits: accDur, durationLogQ: accDurLog, voiceSpec: vSpec,
                                        voiceLookbackLogp: vLB)
    }

    /// `_finalize_stitched_voice_log_probs`: one log-softmax per note over its covered lags and the two
    /// special classes (float64), returned as float32; uncovered lags are -1e9.
    static func finalizeStitchedVoiceLogProbs(accVLB: [Double], wVLB: [Double], accVSpec: [Double], wNode: [Double],
                                              lags: Int) -> (lookback: [Float], spec: [Double]) {
        let n = wNode.count
        let cols = lags + 2
        var vLB = [Float](repeating: 0, count: n * lags)
        var vSpec = [Double](repeating: 0, count: n * 2)
        var combined = [Double](repeating: 0, count: cols)
        var valid = [Bool](repeating: true, count: cols)
        var expV = [Double](repeating: 0, count: cols)
        for i in 0..<n {
            let wSafe = npMaximum(wNode[i], 1e-6)
            for c in 0..<lags {
                let k = i * lags + c
                valid[c] = wVLB[k] > 0.0
                combined[c] = valid[c] ? accVLB[k] / npMaximum(1e-6, wVLB[k]) : -1e9
            }
            combined[lags] = accVSpec[i * 2] / wSafe
            combined[lags + 1] = accVSpec[i * 2 + 1] / wSafe
            var rowMax = valid[0] ? combined[0] : -1e9
            for c in 1..<cols {
                let v = valid[c] ? combined[c] : -1e9
                if v > rowMax { rowMax = v }
            }
            for c in 0..<cols { expV[c] = valid[c] ? Foundation.exp(clip(combined[c] - rowMax, -80.0, 0.0)) : 0.0 }
            let logZ = rowMax + Foundation.log(npMaximum(1e-30, numpyPairwiseSum(expV)))
            for c in 0..<lags { vLB[i * lags + c] = valid[c] ? Float(combined[c] - logZ) : Float(-1e9) }
            // `stitched_v_spec` is float32 in Python; kept widened for the voice decoder.
            vSpec[i * 2] = Double(Float(combined[lags] - logZ))
            vSpec[i * 2 + 1] = Double(Float(combined[lags + 1] - logZ))
        }
        return (vLB, vSpec)
    }

    /// `DURATION_LOG2_ARR`.
    private static let durationLog2: [Double] = durationQuartersVocab.prefix(24).map { Foundation.log2($0) }

    /// `compute_duration_candidates`: the neural duration scores (log-softmax of the stitched logits, a
    /// Gaussian pull towards `duration_log_q`, the same-pitch restrike cap) and each note's top-K classes,
    /// plus the per-note context the lane refinement reads. Grace notes (from Pass 1, or a confident
    /// grace class) take class 24 and 1/8 quarter. With key-release offsets (`offsetSemantics < 0.5`) a
    /// release under the sustain pedal counts as sounding until pedal-up (or the same pitch's restrike).
    static func durationCandidates(notes: [ScorerNote], grid: BeatGrid, onsetBeats: [Double], durationLogits: [Double],
                                   durationLogQ: [Double], isGrace: [Bool], pedals: [ScorerPedal], offsetSemantics: Double,
                                   regWeight: Double = 0.60, regSigma: Double = 0.35, topK: Int = 3) -> DurationCandidates {
        let n = notes.count
        let nValid = numDurationClasses - 1
        let k = max(1, min(topK, nValid))
        let durVocab = Array(durationQuartersVocab.prefix(nValid))
        var out = DurationCandidates(topK: k, baseScores: [], topKClasses: [], topKDurs: [], topKScores: [], isGraceOut: [],
                                     effSoundDurSec: [], onsetQ: [], obKey: [], barRemQ: [], underPedal: [], onSec: [])
        guard n > 0 else { return out }
        let logP = logSoftmax64(durationLogits, cols: numDurationClasses)
        let pitches = notes.map(\.pitch)
        let onSec = notes.map(\.onset)
        let offSec = notes.map(\.offset)
        let soundDur = (0..<n).map { npMaximum(0.01, offSec[$0] - onSec[$0]) }
        let onsetQ = onsetBeats.map { grid.beatToQuarter($0) }
        let obKey = onsetBeats.map { Int(roundHalfEven($0 * 48.0)) }

        // Same-pitch next onset in quarters and seconds (never extend past the note's own restrike).
        var samePitchGapQ = [Double](repeating: 16.0, count: n)
        var nextSamePitchSec = [Double](repeating: .infinity, count: n)
        let timeOrder = stableSorted(Array(0..<n)) { obKey[$0] < obKey[$1] }
        var lastPitchQ: [Int: Double] = [:]
        var lastPitchSec: [Int: Double] = [:]
        var pos = n - 1
        while pos >= 0 {
            var lo = pos
            while lo > 0 && obKey[timeOrder[lo - 1]] == obKey[timeOrder[pos]] { lo -= 1 }
            for p in lo...pos {
                let ni = timeOrder[p]
                if let nxt = lastPitchQ[pitches[ni]], nxt > onsetQ[ni] + 1e-4 { samePitchGapQ[ni] = nxt - onsetQ[ni] }
                if let nxt = lastPitchSec[pitches[ni]], nxt > onSec[ni] + 1e-4 { nextSamePitchSec[ni] = nxt }
            }
            for p in lo...pos {
                let ni = timeOrder[p]
                lastPitchQ[pitches[ni]] = onsetQ[ni]
                lastPitchSec[pitches[ni]] = onSec[ni]
            }
            pos = lo - 1
        }

        // Releases inside a (merged) sustain-pedal interval, and the pedal-aware sounding length.
        var effSoundDur = soundDur
        var underPedal = [Bool](repeating: false, count: n)
        let rawIV: [(on: Double, off: Double)] = pedals.filter { $0.offset > $0.onset + 1e-3 }
            .map { (on: $0.onset, off: $0.offset) }
            .sorted { a, b in a.on != b.on ? a.on < b.on : a.off < b.off }
        if !rawIV.isEmpty {
            var iv = [rawIV[0]]
            for p in rawIV.dropFirst() {
                if p.on <= iv[iv.count - 1].off {
                    if p.off > iv[iv.count - 1].off { iv[iv.count - 1].off = p.off }
                } else {
                    iv.append(p)
                }
            }
            let pStarts = iv.map(\.on)
            for i in 0..<n {
                let pi = searchSortedRight(pStarts, offSec[i] + 0.07) - 1
                if pi >= 0 && offSec[i] <= iv[pi].off + 0.07 { underPedal[i] = true }
            }
            if offsetSemantics < 0.5 {
                for i in 0..<n {
                    // The latest pedal starting at or before the release + 40 ms (`searchsorted(..., "right") - 1`).
                    let pi = searchSortedRight(pStarts, offSec[i] + 0.04) - 1
                    if pi >= 0 && iv[pi].off > offSec[i] {
                        let effOff = pyMin(iv[pi].off, nextSamePitchSec[i])
                        if effOff > offSec[i] { effSoundDur[i] = pyMax(soundDur[i], effOff - onSec[i]) }
                    }
                }
            }
        }

        // Remaining quarters to the current barline (to the first downbeat in a pickup bar).
        let db0 = grid.downbeatIndices.first.map(Double.init) ?? 0.0
        let barRemQ = onsetBeats.map { b -> Double in
            let (bar, bib, seg) = grid.barAndBeat(b)
            let remB = bar == 0 && db0 > 0.0 ? pyMax(0.0, db0 - b) : pyMax(0.0, Double(max(1, seg.beatsPerBar)) - bib)
            return remB * pyMax(0.0625, seg.quartersPerBeat)
        }

        var graceOut = isGrace
        let regScale = regWeight * (0.5 / pyMax(1e-4, regSigma * regSigma))
        var base = [Double](repeating: -1e9, count: n * nValid)
        var tkClasses = [Int](repeating: 0, count: n * k)
        var tkDurs = [Double](repeating: 0.125, count: n * k)
        var tkScores = [Double](repeating: -1e9, count: n * k)
        for i in 0..<n {
            let row = i * numDurationClasses
            if graceOut[i] || (argmax(logP, row, numDurationClasses) == numDurationClasses - 1
                                && Foundation.exp(logP[row + numDurationClasses - 1]) > 0.60) {
                graceOut[i] = true
                for j in 0..<k { tkClasses[i * k + j] = numDurationClasses - 1 }
                continue
            }
            var sc = (0..<nValid).map { c -> Double in
                let d = durationLog2[c] - durationLogQ[i]
                return logP[row + c] - regScale * (d * d)
            }
            let spCap = samePitchGapQ[i]
            if spCap < 15.0 {
                let over = durVocab.map { $0 > spCap * 1.05 + 1e-3 }
                if over.contains(true) && over.contains(false) {
                    for c in 0..<nValid where over[c] { sc[c] -= 4.0 + 2.0 * (durVocab[c] - spCap) }
                }
            }
            for c in 0..<nValid { base[i * nValid + c] = sc[c] }
            // `np.argsort(-sc, kind="stable")[:k]`: descending, exact ties to the smaller class id (v0.4.2).
            let order = sc.indices.sorted { a, b in sc[a] > sc[b] || (sc[a] == sc[b] && a < b) }.prefix(k)
            for (j, c) in order.enumerated() {
                tkClasses[i * k + j] = c
                tkDurs[i * k + j] = durVocab[c]
                tkScores[i * k + j] = sc[c]
            }
        }
        out.baseScores = base
        out.topKClasses = tkClasses
        out.topKDurs = tkDurs
        out.topKScores = tkScores
        out.isGraceOut = graceOut
        out.effSoundDurSec = effSoundDur
        out.onsetQ = onsetQ
        out.obKey = obKey
        out.barRemQ = barRemQ
        out.underPedal = underPedal
        out.onSec = onSec
        return out
    }

    /// `_compute_next_group_gaps`: per group key (a staff or a voice lane), the gap from each note to the
    /// group's next distinct quantised onset, in quarters (mean onset of that chord, at least 1/16) and seconds
    /// (its earliest onset, at least 20 ms); 16 quarters and 4 s when there is none. Ignored notes are skipped.
    static func nextGroupGaps(groupKeys: [Int], obKey: [Int], onsetQ: [Double], onSec: [Double],
                              ignore: [Bool]) -> (q: [Double], sec: [Double]) {
        let n = obKey.count
        var nextQ = [Double](repeating: 16.0, count: n)
        var nextSec = [Double](repeating: 4.0, count: n)
        for g in Set(groupKeys).sorted() {
            let sOrd = stableSorted((0..<n).filter { groupKeys[$0] == g && !ignore[$0] }) { obKey[$0] < obKey[$1] }
            if sOrd.isEmpty { continue }
            var groups: [[Int]] = [[sOrd[0]]]
            for j in 1..<sOrd.count {
                if obKey[sOrd[j]] != obKey[sOrd[j - 1]] { groups.append([sOrd[j]]) } else { groups[groups.count - 1].append(sOrd[j]) }
            }
            for gi in 0..<max(0, groups.count - 1) {
                let nxt = groups[gi + 1]
                let nxtQ = numpyMean(nxt.map { onsetQ[$0] })
                let nxtS = nxt.map { onSec[$0] }.min()!
                for ni in groups[gi] {
                    nextQ[ni] = npMaximum(0.0625, nxtQ - onsetQ[ni])
                    nextSec[ni] = npMaximum(0.02, nxtS - onSec[ni])
                }
            }
        }
        return (nextQ, nextSec)
    }

    /// `refine_durations_by_voice_lane` with `decode_durations_and_voices_coupled`'s settings: re-scores each
    /// note's top-K duration candidates against the next onset of its `(staff, voice)` lane (2.2, or 2.9 when
    /// the release is under the pedal) and the barline (0.5), and penalises (1.4) overrunning the lane's next onset.
    static func refineDurationsByVoiceLane(_ cand: DurationCandidates, staffIDs: [Int], voiceIDs: [Int],
                                           laneNextOnsetBonus: Double = 2.20, pedalLaneNextOnsetBonus: Double? = 2.90,
                                           barFillBonus: Double = 0.50, laneOverlapPen: Double = 1.40,
                                           staccatoFrac: Double = 0.25, maxLaneMatchQ: Double = 8.05) -> NoteRefinerDurations {
        let n = cand.isGraceOut.count
        guard n > 0 else { return NoteRefinerDurations(durationQuarters: [], isGrace: [], classes: []) }
        let nValid = numDurationClasses - 1
        let durVocab = Array(durationQuartersVocab.prefix(nValid))
        let k = cand.topK
        let laneKeys = (0..<n).map { staffIDs[$0] * 16 + voiceIDs[$0] }
        let (useQ, useSec) = nextGroupGaps(groupKeys: laneKeys, obKey: cand.obKey, onsetQ: cand.onsetQ, onSec: cand.onSec,
                                           ignore: cand.isGraceOut)
        var durQ = [Double](repeating: 0.125, count: n)
        var classes = [Int](repeating: numDurationClasses - 1, count: n)
        for i in 0..<n where !cand.isGraceOut[i] {
            var sc = [Double](repeating: -1e9, count: nValid)
            var candMask = [Bool](repeating: false, count: nValid)
            for j in 0..<k {
                let c = cand.topKClasses[i * k + j]
                sc[c] = cand.baseScores[i * nValid + c]
                candMask[c] = true
            }
            let nlQ = useQ[i], nlS = useSec[i]
            let notStaccato = cand.effSoundDurSec[i] >= staccatoFrac * nlS
            let effLnb = pedalLaneNextOnsetBonus.map { cand.underPedal[i] ? $0 : laneNextOnsetBonus } ?? laneNextOnsetBonus
            if effLnb != 0.0 && nlQ <= maxLaneMatchQ && notStaccato {
                let tol = pyMax(0.02, 0.03 * nlQ)
                for c in 0..<nValid where candMask[c] && abs(durVocab[c] - nlQ) <= tol { sc[c] += effLnb }
            }
            let brQ = cand.barRemQ[i]
            if barFillBonus != 0.0 && 0.24 <= brQ && brQ <= 8.05 && nlQ >= brQ - 0.02 && notStaccato {
                let tol = pyMax(0.02, 0.03 * brQ)
                for c in 0..<nValid where candMask[c] && abs(durVocab[c] - brQ) <= tol { sc[c] += barFillBonus }
            }
            if laneOverlapPen > 0.0 && nlQ < 15.0 {
                let over = (0..<nValid).map { candMask[$0] && durVocab[$0] > nlQ * 1.05 + 1e-3 }
                let allCandOver = (0..<nValid).allSatisfy { !candMask[$0] || over[$0] }
                if over.contains(true) && !allCandOver {
                    for c in 0..<nValid where over[c] { sc[c] -= laneOverlapPen }
                }
            }
            let best = argmax(sc, 0, nValid)
            classes[i] = best
            durQ[i] = durVocab[best]
        }
        return NoteRefinerDurations(durationQuarters: durQ, isGrace: cand.isGraceOut, classes: classes)
    }

    /// `decode_durations_and_voices_coupled`: top-K duration candidates, the 3-lane voice beam on the top-1
    /// durations, a lane-aware duration refinement, then a second voice pass (and refinement again when the
    /// voices changed). Sets `voice`, `durationQuarter`, `durationBeat` and `isGrace` of `qnotes`.
    static func decodeDurationsAndVoicesCoupled(_ qnotes: inout [QuantizedNote], notes: [ScorerNote], grid: BeatGrid,
                                                onsetBeats: [Double], staffIDs: [Int], pass2: NoteRefinerPass2Stitched,
                                                isGrace: [Bool], pedals: [ScorerPedal],
                                                offsetSemantics: Double) -> CoupledDecode {
        let n = notes.count
        let cand = durationCandidates(notes: notes, grid: grid, onsetBeats: onsetBeats, durationLogits: pass2.durationLogits,
                                      durationLogQ: pass2.durationLogQ, isGrace: isGrace, pedals: pedals,
                                      offsetSemantics: offsetSemantics)
        var trace = CoupledDecode(candidates: cand, voicePasses: [], laneRefines: [],
                                  durations: NoteRefinerDurations(durationQuarters: [], isGrace: [], classes: []))
        guard n > 0 else { return trace }
        let qpbs = onsetBeats.map { pyMax(0.0625, grid.barAndBeat($0).segment.quartersPerBeat) }
        func apply(_ d: NoteRefinerDurations) {
            for i in 0..<n {
                qnotes[i].durationQuarter = d.durationQuarters[i]
                qnotes[i].durationBeat = d.durationQuarters[i] / qpbs[i]
                qnotes[i].isGrace = d.isGrace[i]
            }
        }
        for i in 0..<n {
            let d = cand.topKDurs[i * cand.topK]
            qnotes[i].durationQuarter = d
            qnotes[i].durationBeat = d / qpbs[i]
            qnotes[i].isGrace = cand.isGraceOut[i]
        }
        func voicePass() -> [Int] {
            VoiceDecoding.assignVoicesStructured(&qnotes, vSpec: pass2.voiceSpec, voiceLookbackLogp: pass2.voiceLookbackLogp)
            let v = qnotes.map(\.voice)
            trace.voicePasses.append(v)
            return v
        }
        func refine(_ voices: [Int]) -> NoteRefinerDurations {
            let d = refineDurationsByVoiceLane(cand, staffIDs: staffIDs, voiceIDs: voices)
            trace.laneRefines.append(d)
            apply(d)
            return d
        }
        let voices = voicePass()
        var durations = refine(voices)
        let second = voicePass()
        if second != voices { durations = refine(second) }
        trace.durations = durations
        return trace
    }

    // MARK: Quantised notes

    /// The `QuantizedNote`s of `predict_piece_model2` before the coupled decode (duration 1, voice 1) and
    /// spelling, on the effective grid.
    static func quantizedNotes(notes: [ScorerNote], pedals: [ScorerPedal], lead: NoteRefinerLeadShift, staffIDs: [Int],
                               isGrace: [Bool]) -> [QuantizedNote] {
        let grid = lead.grid
        return notes.enumerated().map { i, nt in
            let qOnB = lead.onsetBeats[i]
            let (meas, bInM, _) = grid.barAndBeat(qOnB)
            let ternary = lead.beatIsTernary[Int(qOnB.rounded(.down))] ?? false
            let underPedal = pedals.contains { $0.onset - 0.07 <= nt.offset && nt.offset <= $0.offset + 0.07 }
            return QuantizedNote(
                id: nt.id, pitch: nt.pitch, onsetSec: nt.onset, offsetSec: nt.offset, velocity: nt.velocity,
                onsetBeat: qOnB, durationBeat: 1.0, onsetQuarter: grid.beatToQuarter(qOnB), durationQuarter: 1.0,
                measure: meas, beatInMeasure: bInM, subdivision: ternary ? 3 : 4, staff: staffIDs[i] + 1, voice: 1,
                underPedal: underPedal, isGrace: isGrace[i])
        }
    }

    // MARK: Whole note-refiner stage

    /// The key of each note for the Pass-2 features: the override over the note's printed measure
    /// (as the key signature is placed), else `global`.
    static func noteKeys(onsetBeats: [Double], grid: BeatGrid, keyOverrides: [KeySegment], global: ScoreKey) -> [ScoreKey] {
        let quarters = onsetBeats.map { grid.beatToQuarter($0) }
        let printed = MusicXMLWriter.PrintedMeasures(grid: grid, pickupQuarters: grid.beatToQuarter(Double(grid.pickupBeats)),
                                                     lastQuarter: quarters.max() ?? 0)
        return quarters.map { quarter in
            let bar = printed.bar(atQuarter: quarter)
            return keyOverrides.last { $0.startBar <= bar && bar < $0.endBar }.map { ScoreKey(fifths: $0.fifths, mode: $0.mode) } ?? global
        }
    }

    /// Runs this file's and `NoteRefinerFeatures`' part of `predict_piece_model2` in Python order: grid inputs,
    /// Pass-1 windows, Pass-1 stitching, onset decoding, the lead shift (which may prepend beats to `grid`),
    /// staves, the global key, Pass-2 windows, Pass-2 stitching, durations and quantised notes. Everything after
    /// the lead shift runs on the effective grid, returned as `grid` of the prediction.
    /// `notes` / `pedals` in reference order; `pass1(x, mask)` and `pass2(x, mask)` run one window;
    /// `keySignature(notes)` is `estimate_key_signature`. `hasBeatOrDownbeatLock` is whether the grid holds a user
    /// beat or downbeat lock (no lead shift then). `keyOverrides(grid)` gives the user's keys (from a correction UI)
    /// in bars of a grid; it is called with the effective grid, so keys pinned over recording times cover the bars
    /// the lead shift adds. Notes in those bars take that key instead of the global one in the Pass-2 features (a
    /// note's bar is its printed measure's on the effective grid), and the bars are returned. Returns nil for an
    /// empty piece.
    static func predict(notes: [ScorerNote], pedals: [ScorerPedal], grid: BeatGrid, offsetSemantics: Double,
                        hasBeatOrDownbeatLock: Bool,
                        pass1: ([Float], [Float]) throws -> NoteRefinerPass1Outputs,
                        keySignature: ([ScorerNote]) -> (fifths: Int, mode: String),
                        keyOverrides: (BeatGrid) -> [KeySegment] = { _ in [] },
                        pass2: ([Float], [Float]) throws -> NoteRefinerPass2Outputs) rethrows -> NoteRefinerPrediction? {
        let n = notes.count
        guard n > 0 else { return nil }
        let g = NoteRefinerFeatures.gridInputs(notes, grid: grid)
        let starts = NoteRefinerFeatures.windowStarts(noteCount: n)
        let x1 = starts.map { s in
            NoteRefinerFeatures.pass1Window(notes: notes, range: s..<min(n, s + ScorerVocab.m2WindowNotes), pedals: pedals,
                                            grid: g, offsetSemantics: offsetSemantics)
        }
        let out1 = try x1.map { try pass1($0.x, $0.mask) }
        let p1 = stitchPass1(starts: starts, outputs: out1, noteCount: n)
        let onsets = decodeOnsets(notes: notes, beatPos: g.beatPos, onsetLogits: p1.onsetLogits, grid: grid,
                                  allowNegativeLead: !hasBeatOrDownbeatLock)
        let lead = applyLeadShift(onsets, grid: grid, hasBeatOrDownbeatLock: hasBeatOrDownbeatLock)
        let effGrid = lead.grid
        let staffIDs = decodeStaves(notes: notes, onsetBeats: lead.onsetBeats, staffLogits: p1.staffLogits)
        let key = keySignature(notes)
        let effOverrides = keyOverrides(effGrid)
        let noteKeys = effOverrides.isEmpty ? nil
            : Self.noteKeys(onsetBeats: lead.onsetBeats, grid: effGrid, keyOverrides: effOverrides,
                            global: ScoreKey(fifths: key.fifths, mode: key.mode))
        let extra = NoteRefinerFeatures.pass2ExtraFeatures(notes, grid: effGrid, onsetBeats: lead.onsetBeats, staffIDs: staffIDs,
                                                           keyFifths: key.fifths, keyMode: key.mode, noteKeys: noteKeys)
        let out2 = try zip(starts, x1).map { s, w in
            try pass2(NoteRefinerFeatures.pass2Window(pass1X: w.x, extra: extra, start: s), w.mask)
        }
        let p2 = stitchPass2(starts: starts, outputs: out2, noteCount: n)
        var qnotes = quantizedNotes(notes: notes, pedals: pedals, lead: lead, staffIDs: staffIDs, isGrace: onsets.isGrace)
        let coupled = decodeDurationsAndVoicesCoupled(&qnotes, notes: notes, grid: effGrid, onsetBeats: lead.onsetBeats,
                                                      staffIDs: staffIDs, pass2: p2, isGrace: onsets.isGrace, pedals: pedals,
                                                      offsetSemantics: offsetSemantics)
        return NoteRefinerPrediction(qnotes: qnotes, grid: effGrid, keyOverrides: effOverrides, pass1: p1, pass2: p2,
                                     onsets: onsets, leadShift: lead, staffIDs: staffIDs, coupled: coupled,
                                     keyFifths: key.fifths, keyMode: key.mode)
    }

    // MARK: numpy helpers

    /// `_log_softmax_np` over rows of a row-major `[rows, cols]` float64 array.
    private static func logSoftmax64(_ x: [Double], cols: Int) -> [Double] {
        var out = [Double](repeating: 0, count: x.count)
        var e = [Double](repeating: 0, count: cols)
        for r in 0..<(x.count / cols) {
            let base = r * cols
            let m = maxOf(Array(x[base..<(base + cols)]))
            for c in 0..<cols { e[c] = Foundation.exp(x[base + c] - m) }
            let lse = Foundation.log(npMaximum(1e-30, numpyPairwiseSum(e)))
            for c in 0..<cols { out[base + c] = (x[base + c] - m) - lse }
        }
        return out
    }

    /// `np.argmax` (first maximum) of `a[start ..< start + count]`, relative to `start`.
    private static func argmax(_ a: [Double], _ start: Int, _ count: Int) -> Int {
        var best = 0
        for c in 1..<count where a[start + c] > a[start + best] { best = c }
        return best
    }

    /// `np.max` (NaN-free inputs).
    private static func maxOf(_ a: [Double]) -> Double { a.dropFirst().reduce(a[0]) { $1 > $0 ? $1 : $0 } }

    /// `np.maximum(a, b)` (first argument wins ties and NaN).
    @inline(__always) private static func npMaximum(_ a: Double, _ b: Double) -> Double { (a >= b || a.isNaN) ? a : b }
    /// Python's built-in `min(a, b)`.
    @inline(__always) private static func pyMin(_ a: Double, _ b: Double) -> Double { b < a ? b : a }
    /// `np.clip(x, lo, hi)` of a scalar.
    @inline(__always) private static func clip(_ x: Double, _ lo: Double, _ hi: Double) -> Double { numpyClip(x, lo, hi) }

    /// `np.searchsorted(a, v, side="right")`.
    private static func searchSortedRight(_ a: [Double], _ v: Double) -> Int {
        var lo = 0, hi = a.count
        while lo < hi {
            let mid = (lo + hi) / 2
            if a[mid] <= v { lo = mid + 1 } else { hi = mid }
        }
        return lo
    }
}
