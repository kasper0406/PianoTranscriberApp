//
//  NoteRefinerDecoding.swift
//  PianoTranscriber
//
//  Stitching of Model 2 window outputs, quantisation and voice assignment, ported from
//  midi-to-score `decode_piece_with_model2` and `_assign_voices_from_affinities`
//  (`scorer/m2/train_model2.py`).
//

import Foundation

/// Raw outputs of one Model 2 window (batch dimension dropped).
struct NoteRefinerWindowOutputs: Sendable {
    /// `[512, 27]` onset-offset class logits.
    var onsetLogits: [Float]
    /// `[512, 24]` duration class logits.
    var durationLogits: [Float]
    /// `[512, 2]` staff logits (treble, bass).
    var staffLogits: [Float]
    /// `[512, 34]` voice logits: 32 look-back affinities, new voice, chord mate.
    var voiceLogits: [Float]
}

enum NoteRefinerDecoding {
    /// Center-weighted triangular window weights (float32, floor 0.1).
    static let triangularWeights: [Float] = {
        let w = ScorerVocab.m2WindowNotes
        return (0..<w).map { i in
            let t = min(Float(i + 1), Float(w - i))
            return max(Float(0.1), t / Float(Double(w) * 0.5))
        }
    }()

    /// `jax.nn.log_softmax` over one row, in float32.
    static func logSoftmax(_ row: ArraySlice<Float>) -> [Float] {
        let m = row.max() ?? 0
        var sum: Float = 0
        for v in row { sum += exp(v - m) }
        let lse = log(sum)
        return row.map { ($0 - m) - lse }
    }

    /// Stitches windows (in `starts` order) and decodes quantised notes.
    /// `ordered` must be in reference order; `grid` inputs from `NoteRefinerFeatures.gridInputs`.
    static func decode(ordered: [ScorerNote], pedals: [ScorerPedal], grid: BeatGrid, gridInputs g: NoteGridInputs,
                       windows: [(start: Int, outputs: NoteRefinerWindowOutputs)]) -> [QuantizedNote] {
        let nTotal = ordered.count
        guard nTotal > 0 else { return [] }
        let nOn = ScorerVocab.numOnsetClasses, nDur = ScorerVocab.numDurationClasses
        let nVoice = ScorerVocab.m2VoiceLogits, lookback = ScorerVocab.m2VoiceLookback
        var accOnset = [Double](repeating: 0, count: nTotal * nOn)
        var accDur = [Double](repeating: 0, count: nTotal * nDur)
        var accStaff = [Double](repeating: 0, count: nTotal * 2)
        var wNode = [Double](repeating: 0, count: nTotal)
        var edges = VoiceEdges()

        for (s, out) in windows {
            let cnt = min(ScorerVocab.m2WindowNotes, nTotal - s)
            guard cnt > 0 else { continue }
            var ww = Array(triangularWeights[0..<cnt])
            if s == 0 { ww = ww.map { max($0, Float(0.5)) } }
            if s + cnt >= nTotal { ww = ww.map { max($0, Float(0.5)) } }
            for i in 0..<cnt {
                let gi = s + i
                let wi = ww[i]
                for c in 0..<nOn { accOnset[gi * nOn + c] += Double(out.onsetLogits[i * nOn + c] * wi) }
                for c in 0..<nDur { accDur[gi * nDur + c] += Double(out.durationLogits[i * nDur + c] * wi) }
                for c in 0..<2 { accStaff[gi * 2 + c] += Double(out.staffLogits[i * 2 + c] * wi) }
                wNode[gi] += Double(wi)
                let rowV = logSoftmax(out.voiceLogits[(i * nVoice)..<((i + 1) * nVoice)])
                let maxR = min(lookback, i)
                if maxR >= 1 {
                    for r in 1...maxR {
                        edges.add(gi, gi - r, value: Double(rowV[r - 1]) * Double(wi), weight: Double(wi))
                    }
                }
            }
        }
        for i in 0..<nTotal { wNode[i] = max(wNode[i], 1e-6) }

        var qnotes: [QuantizedNote] = []
        qnotes.reserveCapacity(nTotal)
        for (i, nt) in ordered.enumerated() {
            let oc = argmaxFirst(accOnset, row: i, width: nOn, divisor: wNode[i])
            let dc = argmaxFirst(accDur, row: i, width: nDur, divisor: wNode[i])
            let staff = (accStaff[i * 2 + 1] / wNode[i]) > (accStaff[i * 2] / wNode[i]) ? 2 : 1
            let bPos = g.beatPos[i]
            let nearB = roundHalfEven(bPos)
            var qOnB: Double
            var isGrace: Bool
            if oc < ScorerVocab.onsetOffsetBeats.count {
                qOnB = pyMax(0.0, nearB + ScorerVocab.onsetOffsetBeats[oc])
                isGrace = false
            } else if oc == ScorerVocab.onsetClassGrace {
                qOnB = pyMax(0.0, bPos)
                isGrace = true
            } else {
                qOnB = pyMax(0.0, roundHalfEven(bPos * 4.0) / 4.0)
                isGrace = false
            }
            var qDurQ = ScorerVocab.durationQuartersVocab[dc]
            if qDurQ <= 0.02 {
                qDurQ = 0.125
                isGrace = true
            }
            let (meas, bInM, qSeg) = grid.barAndBeat(qOnB)
            let qpb = max(0.25, qSeg.quartersPerBeat)
            let qOnQ = grid.beatToQuarter(qOnB)
            let underPedal = pedals.contains { $0.onset - 0.07 <= nt.offset && nt.offset <= $0.offset + 0.07 }
            qnotes.append(QuantizedNote(
                id: nt.id, pitch: nt.pitch, onsetSec: nt.onset, offsetSec: nt.offset, velocity: nt.velocity,
                onsetBeat: qOnB, durationBeat: qDurQ / qpb, onsetQuarter: qOnQ, durationQuarter: qDurQ,
                measure: meas, beatInMeasure: bInM, staff: staff, voice: 1, underPedal: underPedal, isGrace: isGrace))
        }
        assignVoices(&qnotes, edges: edges)
        return qnotes
    }

    private static func argmaxFirst(_ a: [Double], row: Int, width: Int, divisor: Double) -> Int {
        var best = 0
        var bestV = a[row * width] / divisor
        for c in 1..<width {
            let v = a[row * width + c] / divisor
            if v > bestV { bestV = v; best = c }
        }
        return best
    }

    /// Stitched voice-affinity edges keyed by `(note, earlier note)`.
    struct VoiceEdges {
        private var sum: [Int64: Double] = [:]
        private var weight: [Int64: Double] = [:]

        private static func key(_ i: Int, _ j: Int) -> Int64 { (Int64(i) << 32) | Int64(UInt32(truncatingIfNeeded: j)) }

        mutating func add(_ i: Int, _ j: Int, value: Double, weight w: Double) {
            let k = Self.key(i, j)
            sum[k, default: 0] += value
            weight[k, default: 0] += w
        }

        /// Mean affinity of `i` to `j`, or nil if there is no edge (or zero weight).
        func affinity(_ i: Int, _ j: Int) -> Double? {
            let k = Self.key(i, j)
            guard let w = weight[k], w > 0 else { return nil }
            return sum[k, default: 0] / w
        }
    }

    /// Per staff, assigns one or two voice lanes from the stitched affinities and overlap exclusion.
    static func assignVoices(_ qnotes: inout [QuantizedNote], edges: VoiceEdges) {
        for staff in [1, 2] {
            let idxs = qnotes.indices.filter { qnotes[$0].staff == staff }
            if idxs.isEmpty { continue }
            var laneLast: [Int?] = [nil, nil, nil]
            var laneEndQ: [Double] = [0, -1e9, -1e9]
            var lanePitch: [Double] = [0, staff == 1 ? 72.0 : 52.0, staff == 1 ? 64.0 : 44.0]

            // Python dicts keep insertion order; preserve it explicitly.
            var byOnKeys: [Int] = []
            var byOn: [Int: [Int]] = [:]
            for i in idxs {
                let k = Int(roundHalfEven(qnotes[i].onsetQuarter * 48))
                if byOn[k] == nil { byOnKeys.append(k) }
                byOn[k, default: []].append(i)
            }
            for ok in byOnKeys.sorted() {
                let group = stableSorted(byOn[ok]!) { qnotes[$0].pitch > qnotes[$1].pitch }
                let tOn = qnotes[group[0]].onsetQuarter

                var durKeys: [Int] = []
                var durGroups: [Int: [Int]] = [:]
                for i in group {
                    let k = Int(roundHalfEven(qnotes[i].durationQuarter * 48))
                    if durGroups[k] == nil { durKeys.append(k) }
                    durGroups[k, default: []].append(i)
                }
                func meanPitch(_ sg: [Int]) -> Double {
                    Double(sg.reduce(0) { $0 + qnotes[$1].pitch }) / Double(sg.count)
                }
                // `sorted(..., reverse=True)` is stable for equal keys.
                let subgroups = stableSorted(durKeys.map { durGroups[$0]! }) { meanPitch($0) > meanPitch($1) }

                var usedLanes = Set<Int>()
                for sg in subgroups {
                    var bestLane = 1
                    var bestScore = -1e18
                    for lane in [1, 2] {
                        if usedLanes.contains(lane) && subgroups.count <= 2 { continue }
                        let overlapPen = tOn < laneEndQ[lane] - 0.06 ? -3.0 : 0.0
                        let learned: Double
                        if let li = laneLast[lane] {
                            let vals = sg.compactMap { edges.affinity($0, li) }
                            learned = vals.isEmpty ? -2.5 : numpyMean(vals)
                        } else {
                            learned = lane == 1 ? 0.0 : -1.8
                        }
                        let avgP = meanPitch(sg)
                        let pitchPen = -0.06 * abs(avgP - lanePitch[lane])
                        let regBonus = ((lane == 1 && avgP >= lanePitch[2]) || (lane == 2 && avgP < lanePitch[1])) ? 0.25 : 0.0
                        let score = learned + overlapPen + pitchPen + regBonus
                        if score > bestScore {
                            bestScore = score
                            bestLane = lane
                        }
                    }
                    for gi in sg { qnotes[gi].voice = bestLane }
                    usedLanes.insert(bestLane)
                    laneLast[bestLane] = sg[0]
                    laneEndQ[bestLane] = sg.map { qnotes[$0].onsetQuarter + qnotes[$0].durationQuarter }.max()!
                    lanePitch[bestLane] = meanPitch(sg)
                }
            }
        }
    }
}

/// Stable sort (Swift's `sorted` is not guaranteed stable).
func stableSorted<T>(_ items: [T], by areInIncreasingOrder: (T, T) -> Bool) -> [T] {
    items.enumerated().sorted { a, b in
        if areInIncreasingOrder(a.element, b.element) { return true }
        if areInIncreasingOrder(b.element, a.element) { return false }
        return a.offset < b.offset
    }.map(\.element)
}
