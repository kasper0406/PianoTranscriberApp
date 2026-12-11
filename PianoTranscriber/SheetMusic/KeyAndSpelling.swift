//
//  KeyAndSpelling.swift
//  PianoTranscriber
//
//  Key signature and key-segment estimation (Temperley profiles), Meredith ps13 pitch spelling and
//  pedal-line simplification, ported from midi-to-score v0.4.3 `scorer/pitch.py`, the key-segment
//  spelling step of `predict_piece_model2` (`scorer/m2/train_model2.py`, neural spelling off) and
//  `simplify_pedals` (`scorer/quantize.py`).
//

import Accelerate
import Foundation

@inline(__always) func pythonModulo(_ a: Int, _ b: Int) -> Int {
    let m = a % b
    return (m != 0 && ((m < 0) != (b < 0))) ? m + b : m
}

enum KeyEstimation {
    private static let majorProfile: [Double] = [5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0]
    private static let minorProfile: [Double] = [5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0]
    private static let majorPCToFifths: [Int: Int] = [0: 0, 7: 1, 2: 2, 9: 3, 4: 4, 11: 5, 6: 6, 5: -1, 10: -2, 3: -3, 8: -4, 1: -5]
    private static let minorPCToFifths: [Int: Int] = [9: 0, 4: 1, 11: 2, 6: 3, 1: 4, 8: 5, 3: -6, 2: -1, 7: -2, 0: -3, 5: -4, 10: -5]

    /// `np.dot` / `np.linalg.norm` on float64 vectors call BLAS `ddot`. The reference numpy is
    /// built against Accelerate, so use the same routine; the app builds with
    /// `ACCELERATE_NEW_LAPACK`, and both interfaces matched `np.dot` on 100,000 random 12-vectors.
    /// Its rounding decides exact ties, such as C major against C minor for a lone C (the
    /// reference picks C minor).
    private static func dot(_ a: [Double], _ b: [Double]) -> Double {
        precondition(a.count == b.count)
        return cblas_ddot(__LAPACK_int(a.count), a, 1, b, 1)
    }

    private static func normalised(_ profile: [Double]) -> [Double] {
        let mean = numpyMean(profile)
        let centred = profile.map { $0 - mean }
        let norm = dot(centred, centred).squareRoot()
        return centred.map { $0 / norm }
    }

    /// Global key signature `(fifths, mode)` from duration-capped, velocity/bass/cadence-weighted
    /// pitch-class histograms correlated against Temperley's profiles.
    static func estimate(_ notes: [ScorerNote]) -> (fifths: Int, mode: String) {
        guard !notes.isEmpty else { return (0, "major") }
        var pcWeights = [Double](repeating: 0, count: 12)
        let tMin = notes.map(\.onset).min()!
        let tMax = notes.map(\.onset).max()!
        for n in notes {
            let dur = min(max(n.duration, 0.05), 1.5)
            let velW = 0.5 + 0.5 * (Double(max(1, min(127, n.velocity))) / 127.0)
            let bassW = n.pitch < 52 ? 1.25 : 1.0
            let cadenceW = (n.onset >= tMax - 2.0 || n.onset <= tMin + 2.0) ? 1.5 : 1.0
            pcWeights[pythonModulo(n.pitch, 12)] += dur * velW * bassW * cadenceW
        }
        if numpyPairwiseSum(pcWeights) <= 0 { return (0, "major") }
        let mean = numpyMean(pcWeights)
        let pcNorm = pcWeights.map { $0 - mean }
        let pcStd = dot(pcNorm, pcNorm).squareRoot()
        if pcStd <= 1e-12 { return (0, "major") }
        let majN = normalised(majorProfile)
        let minN = normalised(minorProfile)

        var bestScore = -1e9
        var bestFifths = 0
        var bestMode = "major"
        for tonic in 0..<12 {
            let rot = (0..<12).map { pcNorm[($0 + tonic) % 12] / pcStd }
            let majCorr = dot(rot, majN)
            let minCorr = dot(rot, minN)
            if majCorr > bestScore {
                bestScore = majCorr
                bestFifths = majorPCToFifths[tonic]!
                bestMode = "major"
            }
            if minCorr > bestScore {
                bestScore = minCorr
                bestFifths = minorPCToFifths[tonic]!
                bestMode = "minor"
            }
        }
        return (bestFifths, bestMode)
    }

    /// The correlations `estimate` compares, for every key: `[0..<12]` major and `[12..<24]` minor
    /// on tonic pitch class 0...11. Nil without notes or pitch variety. Not part of the reference
    /// pipeline; the correction UI orders its key choices by it.
    static func profileCorrelations(_ notes: [ScorerNote]) -> [Double]? {
        guard !notes.isEmpty else { return nil }
        var pcWeights = [Double](repeating: 0, count: 12)
        let tMin = notes.map(\.onset).min()!
        let tMax = notes.map(\.onset).max()!
        for n in notes {
            let dur = min(max(n.duration, 0.05), 1.5)
            let velW = 0.5 + 0.5 * (Double(max(1, min(127, n.velocity))) / 127.0)
            let bassW = n.pitch < 52 ? 1.25 : 1.0
            let cadenceW = (n.onset >= tMax - 2.0 || n.onset <= tMin + 2.0) ? 1.5 : 1.0
            pcWeights[pythonModulo(n.pitch, 12)] += dur * velW * bassW * cadenceW
        }
        let mean = numpyMean(pcWeights)
        let centred = pcWeights.map { $0 - mean }
        let std = dot(centred, centred).squareRoot()
        guard std > 1e-12 else { return nil }
        return profileScores(centred.map { $0 / std })
    }

    /// `segments` with the user's keys written over their bars (`overrides` may run past the end).
    /// With `throughBar` the last segment first runs to that bar, so overrides reach bars after the
    /// last attack.
    static func applying(_ overrides: [KeySegment], to segments: [KeySegment], throughBar: Int? = nil) -> [KeySegment] {
        guard !overrides.isEmpty, !segments.isEmpty else { return segments }
        var base = segments.map { (start: $0.startBar, end: $0.endBar, value: ScoreKey(fifths: $0.fifths, mode: $0.mode)) }
        if let throughBar { base[base.count - 1].end = max(base[base.count - 1].end, throughBar) }
        let patches = overrides.map { (start: $0.startBar, end: $0.endBar, value: ScoreKey(fifths: $0.fifths, mode: $0.mode)) }
        return BarRuns.overlay(base, patches).map { KeySegment(startBar: $0.start, endBar: $0.end, fifths: $0.value.fifths, mode: $0.value.mode) }
    }

    // MARK: Key segments (`estimate_key_segments`)

    /// `_KEY_STATES`: 0..11 major on tonic 0..11, 12..23 minor on tonic 0..11, as `(mode, fifths)`.
    private static let keyStates: [(mode: String, fifths: Int)] =
        (0..<12).map { ("major", majorPCToFifths[$0]!) } + (0..<12).map { ("minor", minorPCToFifths[$0]!) }
    /// `_STATE_SIG_CLASS`: signature pitch-class collection (`fifths % 12`) of each state.
    private static let stateSigClass: [Int] = keyStates.map { pythonModulo($0.fifths, 12) }
    /// `_SIG_CLASS_TO_FIFTHS_STD`.
    private static let sigClassToFifthsStd = [0, 1, 2, 3, 4, 5, 6, -5, -4, -3, -2, -1]

    /// `_NORM_KEY_PROFILES`: `(24, 12)` row-major unit-norm zero-mean profiles.
    private static let normKeyProfiles: [Double] = {
        let maj = normalised(majorProfile)
        let mn = normalised(minorProfile)
        var profs = [Double](repeating: 0, count: 24 * 12)
        for tonic in 0..<12 {
            for i in 0..<12 {
                profs[tonic * 12 + i] = maj[pythonModulo(i - tonic, 12)]
                profs[(12 + tonic) * 12 + i] = mn[pythonModulo(i - tonic, 12)]
            }
        }
        return profs
    }()

    /// `_NORM_KEY_PROFILES @ v`: numpy's matmul calls BLAS `dgemv` (Accelerate), whose rounding
    /// differs from 24 separate `ddot`s; `cblas_dgemv` matched `@` on 20,000 random vectors.
    private static func profileScores(_ v: [Double]) -> [Double] {
        var y = [Double](repeating: 0, count: 24)
        cblas_dgemv(CblasRowMajor, CblasNoTrans, 24, 12, 1.0, normKeyProfiles, 12, v, 1, 0.0, &y, 1)
        return y
    }

    /// `_resolve_written_fifths`.
    private static func resolveWrittenFifths(_ sigClass: Int, _ mode: String, initialKey: (fifths: Int, mode: String)?,
                                             neighborFifths: Int?) -> Int {
        if let initialKey, pythonModulo(initialKey.fifths, 12) == sigClass {
            return max(-7, min(7, initialKey.fifths))
        }
        if sigClass == 6 {
            if let neighborFifths { return neighborFifths >= 0 ? 6 : -6 }
            return mode == "major" ? 6 : -6
        }
        return sigClassToFifthsStd[sigClass]
    }

    /// Port of `estimate_key_segments`: mid-piece key-signature segments over 0-based half-open bars
    /// (bar 0 is measure 1; a pickup measure 0 folds into bar 0) by a dwell-constrained Viterbi.
    /// Sections separated by an empty bar and at least `silenceBreakSec` of silence are segmented
    /// on their own (see `silenceSections`) and joined.
    static func keySegments(_ notes: [QuantizedNote], initialKey: (fifths: Int, mode: String)?, numBars: Int? = nil,
                            minSegmentBars: Int = 8, switchPenalty: Double = 3.2, relModePenalty: Double = 0.25,
                            globalPriorWeight: Double = 0.03, silenceBreakSec: Double = 4.5) -> [KeySegment] {
        let initKF = initialKey.map { max(-7, min(7, $0.fifths)) } ?? 0
        let initKM = initialKey?.mode ?? "major"

        if notes.isEmpty {
            let totalB = numBars.map { max(1, $0) } ?? 1
            return [KeySegment(startBar: 0, endBar: totalB, fifths: initKF, mode: initKM)]
        }
        let maxBar = notes.map { max(0, $0.measure - 1) }.max()!
        let nBars = max(maxBar + 1, numBars ?? 1)

        let sections = silenceSections(notes, numBars: nBars, silenceBreakSec: silenceBreakSec)
        if sections.count > 1 {
            var combined: [KeySegment] = []
            for (secIdx, sec) in sections.enumerated() {
                let secBars = sec.endBar - sec.startBar
                let secSegs = keySegments(sec.notes, initialKey: secIdx == 0 ? initialKey : nil,
                                          numBars: secBars, minSegmentBars: minSegmentBars,
                                          switchPenalty: switchPenalty, relModePenalty: relModePenalty,
                                          globalPriorWeight: secIdx == 0 ? globalPriorWeight : 0.0, silenceBreakSec: 0.0)
                // A section after a silence shorter than two minimum segments (a coda) keeps the previous
                // key unless it clearly establishes its own (strictly when it is shorter than one).
                func activeBars(_ ns: [QuantizedNote]) -> Int { Set(ns.map { max(0, min(secBars - 1, $0.measure - 1)) }).count }
                var activeSecBars = activeBars(sec.notes.filter { !$0.isGrace })
                if activeSecBars == 0 && !sec.notes.isEmpty { activeSecBars = activeBars(sec.notes) }
                let effSecBars = min(secBars, activeSecBars)
                let lMin = max(1, minSegmentBars)
                if secIdx > 0, let last = combined.last, effSecBars < 2 * lMin,
                   secSegs.count == 1, pythonModulo(secSegs[0].fifths, 12) != pythonModulo(last.fifths, 12),
                   !isClearCodaKey(sec.notes, candFifths: secSegs[0].fifths, candMode: secSegs[0].mode,
                                   prevFifths: last.fifths, strictShort: effSecBars < lMin) {
                    combined[combined.count - 1].endBar = sec.endBar
                    continue
                }
                for s in secSegs {
                    if let last = combined.last, pythonModulo(last.fifths, 12) == pythonModulo(s.fifths, 12) {
                        combined[combined.count - 1].endBar = sec.startBar + s.endBar
                    } else {
                        combined.append(KeySegment(startBar: sec.startBar + s.startBar, endBar: sec.startBar + s.endBar,
                                                   fifths: s.fifths, mode: s.mode))
                    }
                }
            }
            return combined
        }

        var barPC = [Double](repeating: 0, count: nBars * 12)
        var barAttacks = [Int](repeating: 0, count: nBars)
        for nt in notes {
            let b = max(0, min(nBars - 1, nt.measure - 1))
            let dq = pyMax(nt.durationQuarter, 0.125)
            let dur = 4.0 < dq ? 4.0 : dq
            let vel = max(1, min(127, nt.velocity))
            let velW = 0.5 + 0.5 * (Double(vel) / 127.0)
            let bassW = nt.pitch < 52 ? 1.25 : 1.0
            let graceW = nt.isGrace ? 0.25 : 1.0
            barPC[b * 12 + pythonModulo(nt.pitch, 12)] += dur * velW * bassW * graceW
            if !nt.isGrace { barAttacks[b] += 1 }
        }

        var emissions = [Double](repeating: 0, count: nBars * 24)
        var barInformative = [Bool](repeating: false, count: nBars)
        for b in 0..<nBars {
            let row = Array(barPC[(b * 12)..<(b * 12 + 12)])
            let totalW = numpyPairwiseSum(row)
            if totalW <= 1e-6 { continue }
            let mean = numpyMean(row)
            let centered = row.map { $0 - mean }
            let std = dot(centered, centered).squareRoot()
            if std <= 1e-12 { continue }
            let distinctPCs = row.filter { $0 > 1e-9 }.count
            let weightConf = totalW / 2.0 < 1.0 ? totalW / 2.0 : 1.0
            let pcConf = Double(distinctPCs) / 3.0 < 1.0 ? Double(distinctPCs) / 3.0 : 1.0
            let attackConf = barAttacks[b] > 0 ? (Double(barAttacks[b]) / 2.0 < 1.0 ? Double(barAttacks[b]) / 2.0 : 1.0) : 0.5
            let conf = weightConf * pcConf * attackConf
            let scores = profileScores(centered.map { $0 / std })
            for k in 0..<24 { emissions[b * 24 + k] = scores[k] * conf }
            if totalW >= 0.25 && distinctPCs >= 2 { barInformative[b] = true }
        }

        func singleKeyResult() -> [KeySegment] {
            if initialKey != nil { return [KeySegment(startBar: 0, endBar: nBars, fifths: initKF, mode: initKM)] }
            // `emissions.sum(axis=0)`: a sequential reduction over bars.
            var tot = Array(emissions[0..<24])
            for b in 1..<nBars { for k in 0..<24 { tot[k] += emissions[b * 24 + k] } }
            let bestK = argmaxFirst(tot)
            return [KeySegment(startBar: 0, endBar: nBars, fifths: keyStates[bestK].fifths, mode: keyStates[bestK].mode)]
        }

        let L = max(1, minSegmentBars)
        if nBars < 2 * L || barInformative.filter({ $0 }).count < L { return singleKeyResult() }

        if initialKey != nil && globalPriorWeight > 0.0 {
            let initSig = pythonModulo(initKF, 12)
            for b in 0..<nBars {
                let w = globalPriorWeight * (barInformative[b] ? 1.0 : 0.0)
                for k in 0..<24 { emissions[b * 24 + k] = emissions[b * 24 + k] + w * (stateSigClass[k] == initSig ? 1.0 : 0.0) }
            }
        }

        // Transition penalties `[prev * 24 + next]`.
        let negInf = -1e18
        var samePen = [Double](repeating: negInf, count: 24 * 24)
        var diffPen = [Double](repeating: negInf, count: 24 * 24)
        for p in 0..<24 {
            for q in 0..<24 {
                if stateSigClass[p] == stateSigClass[q] {
                    samePen[p * 24 + q] = p == q ? 0.0 : -relModePenalty
                } else {
                    diffPen[p * 24 + q] = -switchPenalty
                }
            }
        }

        // Dwell-counter Viterbi; state `(t, key, dwell)` at `(t * 24 + key) * L + dwell`.
        var dp = [Double](repeating: negInf, count: nBars * 24 * L)
        var bpK = [Int](repeating: -1, count: nBars * 24 * L)
        var bpD = [Int](repeating: -1, count: nBars * 24 * L)
        func at(_ t: Int, _ k: Int, _ d: Int) -> Int { (t * 24 + k) * L + d }
        for k in 0..<24 { dp[at(0, k, 0)] = emissions[k] }

        /// Best previous key for `next` from dwell `dPrev` under `pen` (`np.argmax` over axis 0).
        func bestPrev(_ t: Int, _ dPrev: Int, _ next: Int, _ pen: [Double]) -> (k: Int, v: Double) {
            var bestK = 0
            var bestV = dp[at(t - 1, 0, dPrev)] + pen[next]
            for pk in 1..<24 {
                let v = dp[at(t - 1, pk, dPrev)] + pen[pk * 24 + next]
                if v > bestV { bestV = v; bestK = pk }
            }
            return (bestK, bestV)
        }

        for t in 1..<nBars {
            let em = Array(emissions[(t * 24)..<(t * 24 + 24)])
            // 1. Switch signature class: enters d = 0 from d = L - 1, on informative bars only.
            if barInformative[t] {
                for nk in 0..<24 {
                    let (k, v) = bestPrev(t, L - 1, nk, diffPen)
                    if v > negInf * 0.5 {
                        dp[at(t, nk, 0)] = v + em[nk]
                        bpK[at(t, nk, 0)] = k
                        bpD[at(t, nk, 0)] = L - 1
                    }
                }
            }
            // 2. Stay in the signature class: d advances by one.
            if L > 1 {
                for dPrev in 0..<(L - 1) {
                    for nk in 0..<24 {
                        let (k, v) = bestPrev(t, dPrev, nk, samePen)
                        if v > negInf * 0.5 {
                            dp[at(t, nk, dPrev + 1)] = v + em[nk]
                            bpK[at(t, nk, dPrev + 1)] = k
                            bpD[at(t, nk, dPrev + 1)] = dPrev
                        }
                    }
                }
            }
            // 3. Stay at saturated dwell d = L - 1 (wins exact ties).
            for nk in 0..<24 {
                let (k, v) = bestPrev(t, L - 1, nk, samePen)
                if v > negInf * 0.5 && (v + em[nk]) >= dp[at(t, nk, L - 1)] {
                    dp[at(t, nk, L - 1)] = v + em[nk]
                    bpK[at(t, nk, L - 1)] = k
                    bpD[at(t, nk, L - 1)] = L - 1
                }
            }
        }

        let endScores = (0..<24).map { dp[at(nBars - 1, $0, L - 1)] }
        if endScores.max()! <= negInf * 0.5 { return singleKeyResult() }

        var pathK = [Int](repeating: 0, count: nBars)
        var curK = argmaxFirst(endScores)
        var curD = L - 1
        for t in stride(from: nBars - 1, through: 0, by: -1) {
            pathK[t] = curK
            if t > 0 {
                let pk = bpK[at(t, curK, curD)], pd = bpD[at(t, curK, curD)]
                if pk < 0 || pd < 0 { return singleKeyResult() }
                curK = pk
                curD = pd
            }
        }

        // Merge contiguous bars sharing a signature class.
        struct Run { var start: Int; var end: Int; var sigClass: Int; var mode: String; var informative: Int }
        var runs: [Run] = []
        for (b, k) in pathK.enumerated() {
            let sc = stateSigClass[k]
            let infB = barInformative[b] ? 1 : 0
            if let last = runs.last, last.sigClass == sc {
                runs[runs.count - 1].end = b + 1
                runs[runs.count - 1].informative += infB
            } else {
                runs.append(Run(start: b, end: b + 1, sigClass: sc, mode: keyStates[k].mode, informative: infB))
            }
        }

        // Merge runs with fewer than two informative bars into a neighbour.
        while runs.count > 1 {
            guard let weak = runs.firstIndex(where: { $0.informative < 2 }) else { break }
            if weak > 0 {
                runs[weak - 1].end = runs[weak].end
                runs[weak - 1].informative += runs[weak].informative
                runs.remove(at: weak)
            } else {
                runs[1].start = runs[0].start
                runs[1].informative += runs[0].informative
                runs.remove(at: 0)
            }
        }
        if runs.count <= 1 { return singleKeyResult() }

        var resolved: [KeySegment] = []
        for (idx, r) in runs.enumerated() {
            var nbrF: Int?
            if let last = resolved.last {
                nbrF = last.fifths
            } else if idx + 1 < runs.count {
                let nxtSC = runs[idx + 1].sigClass
                if nxtSC != 6 { nbrF = sigClassToFifthsStd[nxtSC] }
            }
            let fifthsR = resolveWrittenFifths(r.sigClass, r.mode, initialKey: initialKey, neighborFifths: nbrF)
            if let last = resolved.last, last.fifths == fifthsR {
                resolved[resolved.count - 1].endBar = r.end
            } else {
                resolved.append(KeySegment(startBar: r.start, endBar: r.end, fifths: fifthsR, mode: r.mode))
            }
        }
        if resolved.count <= 1 { return singleKeyResult() }

        // v0.4.2: a last segment of fewer than 2L active bars in the final quarter of the piece (a late
        // coda) joins the previous key unless it clearly establishes its own.
        let last = resolved[resolved.count - 1]
        func bar(_ nt: QuantizedNote) -> Int { max(0, min(nBars - 1, nt.measure - 1)) }
        let activeLastBars = Set(notes.filter { !$0.isGrace && last.startBar <= bar($0) && bar($0) < last.endBar }.map(bar)).count
        if activeLastBars < 2 * L && last.startBar >= max(L, Int(0.75 * Double(nBars))) {
            let tail = notes.filter { last.startBar <= bar($0) && bar($0) < last.endBar }
            if !tail.isEmpty && !isClearCodaKey(tail, candFifths: last.fifths, candMode: last.mode,
                                                prevFifths: resolved[resolved.count - 2].fifths,
                                                strictShort: activeLastBars < L) {
                resolved[resolved.count - 2].endBar = last.endBar
                resolved.removeLast()
            }
        }
        return resolved
    }

    /// `_key_sig_pc_set` in CPython's set iteration order.
    private static func keySigPCSet(_ fifths: Int) -> [Int] {
        let f = max(-7, min(7, fifths))
        return CPythonIntSet.iterationOrder(((f - 1)..<(f + 6)).map { pythonModulo(7 * $0, 12) })
    }

    /// `_is_clear_coda_key`: whether a post-silence or late-piece coda's single key (`candFifths`, `candMode`,
    /// another signature than `prevFifths`) is established. `strictShort` (a coda shorter than the minimum
    /// segment): its best profile correlation in that signature is at least 0.60, at least 92% of the weight
    /// is in the scale (with the raised leading tone in minor), tonic and dominant hold 30%, and the
    /// signature's accidentals carry 2% (in minor, b6 and b7 may be missing when the leading tone is there).
    /// Otherwise 0.68 / 85% / 30% / 1.5%, or a purely diatonic modulation (correlation 0.65, 94% in the
    /// scale, tonic and dominant 22%).
    static func isClearCodaKey(_ notes: [QuantizedNote], candFifths: Int, candMode: String, prevFifths: Int,
                               strictShort: Bool = true) -> Bool {
        if notes.isEmpty || pythonModulo(candFifths, 12) == pythonModulo(prevFifths, 12) { return false }
        var pcW = [Double](repeating: 0, count: 12)
        for nt in notes {
            let dq = pyMax(nt.durationQuarter, 0.125)
            let dur = 4.0 < dq ? 4.0 : dq
            let vel = max(1, min(127, nt.velocity))
            let velW = 0.5 + 0.5 * (Double(vel) / 127.0)
            let bassW = nt.pitch < 52 ? 1.25 : 1.0
            let graceW = nt.isGrace ? 0.25 : 1.0
            pcW[pythonModulo(nt.pitch, 12)] += dur * velW * bassW * graceW
        }
        let totalW = numpyPairwiseSum(pcW)
        if totalW <= 1e-6 { return false }
        let mean = numpyMean(pcW)
        let centered = pcW.map { $0 - mean }
        let std = dot(centered, centered).squareRoot()
        if std <= 1e-12 { return false }

        let candSig = pythonModulo(candFifths, 12)
        var candIndices = (0..<24).filter { stateSigClass[$0] == candSig && keyStates[$0].mode == candMode }
        if candIndices.isEmpty { candIndices = (0..<24).filter { stateSigClass[$0] == candSig } }
        if candIndices.isEmpty { return false }
        let corrs = profileScores(centered.map { $0 / std })
        var bestK = candIndices[0]
        for k in candIndices.dropFirst() where corrs[k] > corrs[bestK] { bestK = k }
        let corr = corrs[bestK]
        let tonicPC = bestK % 12

        let diaPCs = keySigPCSet(candFifths)
        var scalePCs = Set(diaPCs)
        if candMode == "minor" { scalePCs.insert((tonicPC + 11) % 12) }
        let diaFrac = numpyPairwiseSum(scalePCs.sorted().map { pcW[$0] }) / totalW
        let tdFrac = (pcW[tonicPC] + pcW[(tonicPC + 7) % 12]) / totalW
        let minCorr = strictShort ? 0.60 : 0.68
        let minDia = strictShort ? 0.92 : 0.85
        let minAcc = strictShort ? 0.02 : 0.015
        let pureDiatonicMod = !strictShort && corr >= 0.65 && diaFrac >= 0.94 && tdFrac >= 0.22
        if !pureDiatonicMod && (corr < minCorr || diaFrac < minDia || tdFrac < 0.30) { return false }

        if candFifths != 0 {
            let naturalPCs: Set<Int> = [0, 2, 4, 5, 7, 9, 11]
            // Set differences keep CPython's iteration order, which sets the summation order below.
            var sigAccs = CPythonIntSet.iterationOrder(diaPCs.filter { !naturalPCs.contains($0) })
            if candMode == "minor" && pcW[(tonicPC + 11) % 12] >= 0.02 * totalW {
                let drop: Set<Int> = [(tonicPC + 8) % 12, (tonicPC + 10) % 12]
                sigAccs = CPythonIntSet.iterationOrder(sigAccs.filter { !drop.contains($0) })
            }
            if !sigAccs.isEmpty && numpyPairwiseSum(sigAccs.map { pcW[$0] }) < minAcc * totalW { return false }
        }
        return true
    }

    /// The silence-gap split of `estimate_key_segments` over `numBars` bars: a new section starts at
    /// each active bar that follows an empty bar and starts at least `silenceBreakSec` after the
    /// previous active bar's last offset. Each section's notes have their measures rebased to it
    /// (bar `startBar` becomes measure 1). One section (all notes, unchanged) when nothing splits.
    static func silenceSections(_ notes: [QuantizedNote], numBars nBars: Int, silenceBreakSec: Double)
        -> [(startBar: Int, endBar: Int, notes: [QuantizedNote])] {
        let whole = [(startBar: 0, endBar: nBars, notes: notes)]
        guard silenceBreakSec > 0.0 && nBars >= 3 else { return whole }
        func bar(_ nt: QuantizedNote) -> Int { max(0, min(nBars - 1, nt.measure - 1)) }
        var barMinOn: [Int: Double] = [:]
        var barMaxOff: [Int: Double] = [:]
        for nt in notes {
            let b = bar(nt)
            if barMinOn[b] == nil || nt.onsetSec < barMinOn[b]! { barMinOn[b] = nt.onsetSec }
            if barMaxOff[b] == nil || nt.offsetSec > barMaxOff[b]! { barMaxOff[b] = nt.offsetSec }
        }
        let activeBars = barMinOn.keys.sorted()
        var splitBars: [Int] = []
        for i in activeBars.indices.dropFirst() {
            let bPrev = activeBars[i - 1], bCur = activeBars[i]
            if bCur > bPrev + 1 && (barMinOn[bCur]! - barMaxOff[bPrev]!) >= silenceBreakSec { splitBars.append(bCur) }
        }
        guard !splitBars.isEmpty else { return whole }
        let bounds = [0] + splitBars + [nBars]
        return (0..<(bounds.count - 1)).map { s in
            let sB = bounds[s], eB = bounds[s + 1]
            let secNotes: [QuantizedNote] = notes.compactMap { nt in
                let b = bar(nt)
                guard sB <= b && b < eB else { return nil }
                var rebased = nt
                rebased.measure = (b - sB) + 1
                return rebased
            }
            return (sB, eB, secNotes)
        }
    }

    /// Port of `key_fifths_for_notes`: the key-signature fifths of each note's measure.
    static func keyFifthsForNotes(_ notes: [QuantizedNote], segments: [KeySegment], defaultFifths: Int = 0,
                                  bars: [Int]? = nil) -> [Int] {
        if notes.isEmpty { return [] }
        guard let lastSegment = segments.last else { return Array(repeating: defaultFifths, count: notes.count) }
        return notes.enumerated().map { i, nt in
            let b0 = bars?[i] ?? max(0, nt.measure - 1)
            return segments.first { $0.startBar <= b0 && b0 < $0.endBar }?.fifths ?? lastSegment.fifths
        }
    }

    /// `np.argmax`: index of the first maximum (no NaNs here).
    private static func argmaxFirst(_ values: [Double]) -> Int {
        var best = 0
        for i in 1..<values.count where values[i] > values[best] { best = i }
        return best
    }
}

struct PitchSpelling: Sendable, Equatable {
    var step: String
    var alter: Int
    var octave: Int
}

enum PitchSpeller {
    private static let morphToStep = ["C", "D", "E", "F", "G", "A", "B"]
    private static let morphToNaturalPC = [0, 2, 4, 5, 7, 9, 11]
    private static let ps13MorphInterval = [0, 1, 1, 2, 2, 3, 3, 4, 5, 5, 6, 6]

    /// `_key_signature_pc_to_morph` / `key_signature_pc_to_step_id`: pitch class -> diatonic step (0 = C).
    static func keySignaturePCToMorph(_ keyFifths: Int) -> [Int] {
        var table = [Int](repeating: 0, count: 12)
        for tpc in (keyFifths - 5)..<(keyFifths + 7) {
            table[pythonModulo(7 * tpc, 12)] = pythonModulo(4 * tpc, 7)
        }
        return table
    }

    static func spelling(pitch: Int, morph inputMorph: Int) -> PitchSpelling {
        var morph = inputMorph
        let pc = pythonModulo(pitch, 12)
        var diff = pythonModulo(pc - morphToNaturalPC[morph], 12)
        if diff > 6 { diff -= 12 }
        if abs(diff) > 2 {
            for alt in 0..<7 {
                var d2 = pythonModulo(pc - morphToNaturalPC[alt], 12)
                if d2 > 6 { d2 -= 12 }
                if abs(d2) <= 1 {
                    morph = alt
                    diff = d2
                    break
                }
            }
        }
        let octave = Int((Double(pitch - diff) / 12.0).rounded(.down)) - 1
        return PitchSpelling(step: morphToStep[morph], alter: diff, octave: octave)
    }

    /// Meredith ps13 spelling of a time-ordered pitch sequence with a light key-signature prior
    /// (`spell_pitches_ps13`). With `noteKeyFifths`, each run of notes sharing a local key is spelled
    /// on its own.
    static func spell(_ pitches: [Int], keyFifths inputKeyFifths: Int, noteKeyFifths: [Int]? = nil, kPre: Int = 10,
                      kPost: Int = 40, keyPriorWeight: Double = 2.0) -> [PitchSpelling] {
        let n = pitches.count
        guard n > 0 else { return [] }
        var keyFifths = inputKeyFifths
        if let noteKeyFifths {
            precondition(noteKeyFifths.count == n, "noteKeyFifths length != pitches length")
            let firstKF = noteKeyFifths[0]
            if noteKeyFifths.allSatisfy({ $0 == firstKF }) {
                keyFifths = firstKF
            } else {
                var out: [PitchSpelling] = []
                var runStart = 0
                while runStart < n {
                    let runKF = noteKeyFifths[runStart]
                    var runEnd = runStart + 1
                    while runEnd < n && noteKeyFifths[runEnd] == runKF { runEnd += 1 }
                    out += spell(Array(pitches[runStart..<runEnd]), keyFifths: runKF, kPre: kPre, kPost: kPost,
                                 keyPriorWeight: keyPriorWeight)
                    runStart = runEnd
                }
                return out
            }
        }
        let pcs = pitches.map { pythonModulo($0, 12) }
        let tonicMorph = keySignaturePCToMorph(keyFifths)
        var tonicAssign = [[Int]](repeating: [Int](repeating: 0, count: 12), count: 12)
        for t in 0..<12 {
            for c in 0..<12 { tonicAssign[t][c] = (tonicMorph[t] + ps13MorphInterval[pythonModulo(c - t, 12)]) % 7 }
        }
        var prefix = [[Double]](repeating: [Double](repeating: 0, count: 12), count: n + 1)
        for i in 0..<n {
            prefix[i + 1] = prefix[i]
            prefix[i + 1][pcs[i]] += 1
        }
        var morphs = [Int](repeating: 0, count: n)
        for i in 0..<n {
            let lo = max(0, i - kPre), hi = min(n, i + kPost)
            let c = pcs[i]
            var scores = [Double](repeating: 0, count: 7)
            for t in 0..<12 { scores[tonicAssign[t][c]] += prefix[hi][t] - prefix[lo][t] }
            scores[tonicMorph[c]] += keyPriorWeight
            var best = 0
            for m in 1..<7 where scores[m] > scores[best] { best = m }
            morphs[i] = best
        }
        if n >= 3 {
            for i in 1..<(n - 1) {
                let pPrev = pitches[i - 1], pCur = pitches[i], pNext = pitches[i + 1]
                if pPrev == pNext && abs(pCur - pPrev) == 1 && morphs[i] == morphs[i - 1] {
                    let cand = pythonModulo(morphs[i - 1] + (pCur > pPrev ? 1 : -1), 7)
                    if abs(spelling(pitch: pCur, morph: cand).alter) <= 1 { morphs[i] = cand }
                }
            }
        }
        return (0..<n).map { spelling(pitch: pitches[$0], morph: morphs[$0]) }
    }

    /// The key-segment spelling step of `predict_piece_model2` (neural spelling off), run after voice
    /// assignment: `estimate_key_segments(qnotes, initial_key=(kf, km))`, then ps13 spelling in the
    /// opening segment's key, with each note's segment key (`key_fifths_for_notes`) when there is
    /// more than one segment, then `fix_simultaneous_augmented_unisons`. Writes step/alter/octave into `qnotes`. Returns the segments, the
    /// opening key (the score's key) and the per-note key fifths (nil with a single segment).
    ///
    /// `keyOverrides` (bars, from a correction UI) replace the estimated segments over their bars.
    /// With overrides every note gets its key from the segments by its printed measure
    /// (`printedMeasures`, as the key signature is placed), so ps13 spells the pinned bars in their
    /// pinned key; and as a pinned key is the user's word, the notes there that belong to the key
    /// (its scale, plus the raised leading tone in minor) take the key's spelling. Without overrides
    /// this is exactly the reference step.
    static func spellWithKeySegments(_ qnotes: inout [QuantizedNote], keyFifths kf: Int, keyMode km: String,
                                     keyOverrides: [KeySegment] = [], printedMeasures: MusicXMLWriter.PrintedMeasures? = nil)
        -> (segments: [KeySegment], openFifths: Int, openMode: String, noteKeyFifths: [Int]?) {
        let segments = KeyEstimation.applying(keyOverrides, to: KeyEstimation.keySegments(qnotes, initialKey: (kf, km)))
        let openKF = segments.first?.fifths ?? kf
        let openKM = segments.first?.mode ?? km
        // With overrides a note's bar is its printed measure's; without, the reference's measure.
        let printedBars = keyOverrides.isEmpty ? nil : printedMeasures.map { p in qnotes.map { p.bar(atQuarter: $0.onsetQuarter) } }
        let noteKFs = segments.count > 1 || !keyOverrides.isEmpty
            ? KeyEstimation.keyFifthsForNotes(qnotes, segments: segments, defaultFifths: openKF, bars: printedBars) : nil
        var spellings = spell(qnotes.map(\.pitch), keyFifths: openKF, noteKeyFifths: noteKFs)
        if !keyOverrides.isEmpty {
            for (idx, qn) in qnotes.enumerated() {
                let b0 = printedBars?[idx] ?? max(0, qn.measure - 1)
                guard let pinned = keyOverrides.last(where: { $0.startBar <= b0 && b0 < $0.endBar }),
                      let morph = inKeyMorphs(fifths: pinned.fifths, mode: pinned.mode)[pythonModulo(qn.pitch, 12)]
                else { continue }
                spellings[idx] = spelling(pitch: qn.pitch, morph: morph)
            }
        }
        for i in qnotes.indices {
            qnotes[i].step = spellings[i].step
            qnotes[i].alter = spellings[i].alter
            qnotes[i].octave = spellings[i].octave
        }
        fixSimultaneousAugmentedUnisons(&qnotes, defaultFifths: openKF, defaultMode: openKM, keySegments: segments, bars: printedBars)
        return (segments, openKF, openKM, noteKFs)
    }

    /// `_morph_to_exact_spelling`: the spelling of `pitch` on diatonic step `morph`, or nil beyond a double accidental.
    static func exactSpelling(pitch: Int, morph: Int) -> PitchSpelling? {
        let pc = pythonModulo(pitch, 12)
        var diff = pythonModulo(pc - morphToNaturalPC[morph], 12)
        if diff > 6 { diff -= 12 }
        if abs(diff) > 2 { return nil }
        let octave = Int((Double(pitch - diff) / 12.0).rounded(.down)) - 1
        return PitchSpelling(step: morphToStep[morph], alter: diff, octave: octave)
    }

    /// `_key_sig_alters_dict`: the key signature's alteration of each step.
    static func keySignatureAlters(_ fifths: Int) -> [String: Int] {
        var alters = Dictionary(uniqueKeysWithValues: morphToStep.map { ($0, 0) })
        let f = max(-7, min(7, fifths))
        if f > 0 { for st in ["F", "C", "G", "D", "A", "E", "B"].prefix(f) { alters[st] = 1 } }
        if f < 0 { for st in ["B", "E", "A", "D", "G", "C", "F"].prefix(-f) { alters[st] = -1 } }
        return alters
    }

    /// `resolve_chord_augmented_unison_spellings`: respells two chord notes a semitone apart on the same step
    /// and octave (E5 + E#5) onto adjacent steps (E5 + F5), choosing which note moves by the key signature;
    /// notes in a chromatic cluster of three or more are left alone. In a minor key a spelling that is the raised
    /// leading tone (F## in G# minor, C# in D minor) is preferred (v0.4.2). `mutableMask` false pins a note.
    static func resolveChordAugmentedUnisons(pitches: [Int], spellings: [PitchSpelling], keyFifths: Int,
                                             keyMode: String = "major", mutableMask: [Bool]? = nil) -> [PitchSpelling] {
        let n = pitches.count
        if n < 2 { return spellings }
        precondition(spellings.count == n, "spellings length != pitches length")
        let mut = mutableMask ?? [Bool](repeating: true, count: n)
        var out = spellings

        let uniq = Array(Set(pitches)).sorted()
        var cluster = Set<Int>()
        var runStart = 0
        while runStart < uniq.count {
            var runEnd = runStart + 1
            while runEnd < uniq.count && uniq[runEnd] == uniq[runEnd - 1] + 1 { runEnd += 1 }
            if runEnd - runStart >= 3 { cluster.formUnion(uniq[runStart..<runEnd]) }
            runStart = runEnd
        }

        let ksAlters = keySignatureAlters(keyFifths)
        let leadSp = keyMode == "minor" ? minorLeadingToneSpelling(keyFifths) : nil
        let order = stableSorted(Array(0..<n)) { pitches[$0] < pitches[$1] }
        for posA in 0..<n {
            let ia = order[posA], pa = pitches[ia]
            if cluster.contains(pa) { continue }
            for posB in (posA + 1)..<max(posA + 1, n) {
                let ib = order[posB], pb = pitches[ib]
                if pb - pa > 1 { break }
                if pb == pa || cluster.contains(pb) { continue }
                let a = out[ia], b = out[ib]
                if a.step != b.step || a.octave != b.octave { continue }
                if !mut[ia] && !mut[ib] { continue }
                guard let curM = morphToStep.firstIndex(of: a.step) else { continue }

                var candidates: [(score: Double, idx: Int, pitch: Int, spelling: PitchSpelling)] = []
                for (idxChg, pChg, targetM, keptP, kept) in [(ib, pb, (curM + 1) % 7, pa, a), (ia, pa, pythonModulo(curM - 1, 7), pb, b)] {
                    if !mut[idxChg] { continue }
                    guard let cand = exactSpelling(pitch: pChg, morph: targetM) else { continue }
                    var sc = 0.0
                    if (0..<n).contains(where: { pitches[$0] != pChg && out[$0].step == cand.step && out[$0].octave == cand.octave }) {
                        sc -= 100.0
                    }
                    if abs(cand.alter) > 1 { sc -= 50.0 }
                    sc -= 2.0 * Double(abs(cand.alter))
                    if cand.alter == ksAlters[cand.step] { sc += 3.0 }
                    if kept.alter == ksAlters[kept.step] { sc += 0.5 }
                    if (keyFifths > 0 && cand.alter < 0) || (keyFifths < 0 && cand.alter > 0) { sc -= 1.5 }
                    if let lead = leadSp, (pythonModulo(pChg, 12) == lead.pc && cand.step == lead.step && cand.alter == lead.alter)
                        || (pythonModulo(keptP, 12) == lead.pc && kept.step == lead.step && kept.alter == lead.alter) {
                        sc += 58.0
                    }
                    candidates.append((sc, idxChg, pChg, cand))
                }
                guard var best = candidates.first else { continue }
                for c in candidates.dropFirst() where c.score > best.score { best = c }
                if best.score > -40.0 || abs(out[best.idx].alter) > 1 {
                    for k in 0..<n where pitches[k] == best.pitch && mut[k] { out[k] = best.spelling }
                }
            }
        }
        return out
    }

    /// `_minor_leading_tone_spelling`: pitch class, step and alteration of the raised leading tone (#7) of the
    /// minor key with `keyFifths`.
    static func minorLeadingToneSpelling(_ keyFifths: Int) -> (pc: Int, step: String, alter: Int) {
        let tpc = max(-7, min(7, keyFifths)) + 8
        return (pythonModulo(7 * tpc, 12), morphToStep[pythonModulo(4 * tpc, 7)], Int((Double(tpc + 1) / 7.0).rounded(.down)))
    }

    /// `fix_simultaneous_augmented_unisons`: resolves augmented unisons in every chord (same measure, staff,
    /// voice and onset tick; grace notes clustered within 30 ms) in the key of its bar (`keySegments`, else
    /// `defaultFifths` / `defaultMode`). `bars` overrides the 0-based bar used for the key lookup. Returns the
    /// notes changed.
    @discardableResult
    static func fixSimultaneousAugmentedUnisons(_ notes: inout [QuantizedNote], defaultFifths: Int, defaultMode: String = "major",
                                                keySegments: [KeySegment], bars: [Int]? = nil,
                                                divisionsPerQuarter: Int = 24) -> Int {
        if notes.count < 2 { return 0 }
        struct BucketKey: Hashable { var measure: Int, staff: Int, voice: Int, tick: Int, grace: Bool }
        var buckets: [BucketKey: [Int]] = [:]
        var keyOrder: [BucketKey] = []
        for (idx, nt) in notes.enumerated() {
            let key = BucketKey(measure: nt.measure, staff: nt.staff, voice: nt.voice,
                                tick: Int(roundHalfEven(nt.onsetQuarter * Double(divisionsPerQuarter))), grace: nt.isGrace)
            if buckets[key] == nil { keyOrder.append(key) }
            buckets[key, default: []].append(idx)
        }
        var changed = 0
        for key in keyOrder {
            let rawIdxs = buckets[key]!
            if rawIdxs.count < 2 { continue }
            var clusters: [[Int]]
            if key.grace {
                let ordered = rawIdxs.sorted { a, b in
                    (notes[a].onsetSec, notes[a].pitch, a) < (notes[b].onsetSec, notes[b].pitch, b)
                }
                clusters = []
                for i in ordered {
                    if let last = clusters.last, abs(notes[i].onsetSec - notes[last[0]].onsetSec) <= 0.030,
                       last.allSatisfy({ notes[$0].pitch != notes[i].pitch }) {
                        clusters[clusters.count - 1].append(i)
                    } else {
                        clusters.append([i])
                    }
                }
            } else {
                clusters = [rawIdxs]
            }
            var kf = defaultFifths
            var km = defaultMode.isEmpty ? "major" : defaultMode
            if let lastSeg = keySegments.last {
                let b0 = bars?[rawIdxs[0]] ?? max(0, key.measure - 1)
                let seg = keySegments.first { $0.startBar <= b0 && b0 < $0.endBar } ?? lastSeg
                kf = seg.fifths
                km = seg.mode.isEmpty ? "major" : seg.mode
            }
            for idxs in clusters where idxs.count >= 2 {
                let old = idxs.map { PitchSpelling(step: notes[$0].step, alter: notes[$0].alter, octave: notes[$0].octave) }
                let resolved = resolveChordAugmentedUnisons(pitches: idxs.map { notes[$0].pitch }, spellings: old, keyFifths: kf, keyMode: km)
                for (j, i) in idxs.enumerated() where resolved[j] != old[j] {
                    notes[i].step = resolved[j].step
                    notes[i].alter = resolved[j].alter
                    notes[i].octave = resolved[j].octave
                    changed += 1
                }
            }
        }
        return changed
    }

    /// Spelling step (morph) of each pitch class that belongs to the key: the seven scale degrees
    /// of the key signature and, for a minor key, the raised leading tone.
    static func inKeyMorphs(fifths: Int, mode: String) -> [Int: Int] {
        var out: [Int: Int] = [:]
        var tpcs = Array((fifths - 1)...(fifths + 5))
        if mode == "minor" { tpcs.append(fifths + 8) }
        for tpc in tpcs { out[pythonModulo(7 * tpc, 12)] = pythonModulo(4 * tpc, 7) }
        return out
    }
}

enum PedalLines {
    /// Port of `simplify_pedals`: merges short pedal gaps, drops blips (under `minDurationSec`, or
    /// under a quarter beat before or after snapping), snaps pedal lines to half beats and merges
    /// snapped lines that touch or overlap.
    static func simplify(_ pedals: [ScorerPedal], grid: BeatGrid, minDurationSec: Double = 0.08,
                         mergeGapSec: Double = 0.12) -> [PedalLine] {
        let ordered = stableSorted(pedals.filter { $0.offset > $0.onset }) { a, b in
            a.onset < b.onset || (a.onset == b.onset && a.offset < b.offset)
        }
        guard let first = ordered.first else { return [] }
        var merged: [(on: Double, off: Double)] = [(first.onset, first.offset)]
        for p in ordered.dropFirst() {
            let prev = merged[merged.count - 1]
            if p.onset - prev.off <= mergeGapSec {
                merged[merged.count - 1] = (prev.on, pyMax(prev.off, p.offset))
            } else {
                merged.append((p.onset, p.offset))
            }
        }
        var snapped: [(on: Double, off: Double)] = []
        for (onS, offS) in merged {
            if offS - onS < minDurationSec { continue }
            let rawOnB = grid.secondsToBeat(onS)
            let rawOffB = grid.secondsToBeat(offS)
            if rawOffB - rawOnB < 0.25 { continue }
            let onB = pyMax(0.0, roundHalfEven(rawOnB * 2.0) / 2.0)
            let offB = roundHalfEven(rawOffB * 2.0) / 2.0
            if offB - onB < 0.25 { continue }
            snapped.append((onB, offB))
        }
        snapped = stableSorted(snapped) { a, b in a.on < b.on || (a.on == b.on && a.off < b.off) }
        var normBeats: [(on: Double, off: Double)] = []
        for (onB, offB) in snapped {
            if let last = normBeats.last, onB <= last.off + 1e-6 {
                normBeats[normBeats.count - 1] = (last.on, pyMax(last.off, offB))
            } else {
                normBeats.append((onB, offB))
            }
        }
        var lines: [PedalLine] = []
        for (onB, offB) in normBeats {
            let onQ = grid.beatToQuarter(onB)
            let offQ = grid.beatToQuarter(offB)
            if offQ <= onQ + 1e-6 { continue }
            lines.append(PedalLine(onsetBeat: onB, offsetBeat: offB, onsetQuarter: onQ, offsetQuarter: offQ))
        }
        return lines
    }
}

/// CPython's `set` of small non-negative ints: the iteration order after inserting values in order into
/// an empty set (`hash(i) == i`; an 8-slot table probed `i -> 5i + 1`, grown fourfold when 3/5 full),
/// where it decides a summation order.
enum CPythonIntSet {
    static func iterationOrder(_ values: [Int]) -> [Int] {
        var table = [Int?](repeating: nil, count: 8)
        var used = 0
        func place(_ v: Int, _ table: inout [Int?], clean: Bool) -> Bool {
            let mask = table.count - 1
            var i = v & mask
            var perturb = v
            while true {
                let probes = i + 9 <= mask ? 9 : 0
                for j in 0...probes {
                    if table[i + j] == nil { table[i + j] = v; return true }
                    if !clean && table[i + j] == v { return false }
                }
                perturb >>= 5
                i = (i * 5 + 1 + perturb) & mask
            }
        }
        for v in values {
            precondition(v >= 0)
            guard place(v, &table, clean: false) else { continue }
            used += 1
            if used * 5 >= (table.count - 1) * 3 {
                var size = 8
                while size <= used * 4 { size <<= 1 }
                var grown = [Int?](repeating: nil, count: size)
                for x in table.compactMap({ $0 }) { _ = place(x, &grown, clean: true) }
                table = grown
            }
        }
        return table.compactMap { $0 }
    }
}
