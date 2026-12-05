//
//  KeyAndSpelling.swift
//  PianoTranscriber
//
//  Key signature estimation (Temperley profiles), Meredith ps13 pitch spelling and pedal-line
//  simplification, ported from midi-to-score `scorer/pitch.py` and `simplify_pedals`
//  (`scorer/quantize.py`).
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

    /// Meredith ps13 spelling of a time-ordered pitch sequence with a light key-signature prior.
    static func spell(_ pitches: [Int], keyFifths: Int, kPre: Int = 10, kPost: Int = 40,
                      keyPriorWeight: Double = 2.0) -> [PitchSpelling] {
        let n = pitches.count
        guard n > 0 else { return [] }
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
}

enum PedalLines {
    /// Merges short pedal gaps, drops blips and quantises pedal lines to half beats.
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
                merged[merged.count - 1] = (prev.on, max(prev.off, p.offset))
            } else {
                merged.append((p.onset, p.offset))
            }
        }
        var lines: [PedalLine] = []
        for (on, off) in merged {
            if off - on < minDurationSec { continue }
            var onB = roundHalfEven(grid.secondsToBeat(on) * 2.0) / 2.0
            var offB = roundHalfEven(grid.secondsToBeat(off) * 2.0) / 2.0
            onB = pyMax(0.0, onB)
            if offB <= onB { offB = onB + 0.5 }
            lines.append(PedalLine(onsetBeat: onB, offsetBeat: offB,
                                   onsetQuarter: grid.beatToQuarter(onB), offsetQuarter: grid.beatToQuarter(offB)))
        }
        return lines
    }
}
