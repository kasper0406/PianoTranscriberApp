//
//  VoiceDecoding.swift
//  PianoTranscriber
//
//  Persistent-lane voice assignment from stitched Model 2 voice affinities, ported from
//  midi-to-score v0.1.0 `assign_voices_structured` (`scorer/m2/m2_decode.py`).
//

import Foundation

enum VoiceDecoding {
    /// Port of `assign_voices_structured`: sets `voice` (1 or 2) per staff.
    /// `edgeSum`/`edgeWeight` are the stitched edges keyed by `(later note, earlier note)`;
    /// `vSpec` is the stitched `acc_v_spec` (`n x 2` row-major: `new_voice`, `chord_mate` log-probs).
    static func assignVoicesStructured(_ qnotes: inout [QuantizedNote], edgeSum: [VoiceEdge: Double],
                                       edgeWeight: [VoiceEdge: Double], vSpec: [Double]?) {
        let n = qnotes.count
        if n == 0 { return }
        if let vSpec { precondition(vSpec.count == n * 2) }

        func edgeScore(_ gi: Int, _ gj: Int) -> Double? {
            let key = gi > gj ? VoiceEdge(i: gi, j: gj) : VoiceEdge(i: gj, j: gi)
            let w = edgeWeight[key] ?? 0.0
            if w > 0.0 { return edgeSum[key]! / w }
            return nil
        }
        /// Python `max(-4.0, x)`.
        func floorAt4(_ x: Double) -> Double { pyMax(-4.0, x) }

        for staff in [1, 2] {
            let idxs = qnotes.indices.filter { qnotes[$0].staff == staff }
            if idxs.isEmpty { continue }

            // Lanes are 1 and 2; index 0 is unused.
            var laneLastGroup: [[Int]] = [[], [], []]
            var laneRecent: [[Int]] = [[], [], []]  // deque(maxlen=8), oldest first
            var laneEndQ: [Double] = [0, -1e9, -1e9]
            var laneLastOnQ: [Double] = [0, -1e9, -1e9]
            var lanePitchEMA: [Double] = [0, staff == 1 ? 72.0 : 52.0, staff == 1 ? 64.0 : 44.0]
            var laneActive = [false, false, false]

            var byOn: [Int: [Int]] = [:]
            for i in idxs {
                byOn[Int(roundHalfEven(qnotes[i].onsetQuarter * 48.0)), default: []].append(i)
            }

            func noteToLaneScore(_ gi: Int, _ lane: Int, _ tOn: Double) -> Double {
                let overlapPen = tOn < laneEndQ[lane] - 0.06 ? -2.8 : 0.0
                let nvLP = vSpec.map { $0[gi * 2] } ?? -2.0
                if !laneActive[lane] {
                    let base = lane == 1 ? 0.0 : (-1.4 + 0.55 * floorAt4(nvLP))
                    return base + overlapPen
                }
                var bestEdge: Double?
                for lj in laneLastGroup[lane] {
                    if let es = edgeScore(gi, lj), bestEdge == nil || es > bestEdge! { bestEdge = es }
                }
                if bestEdge == nil {
                    for lj in laneRecent[lane] {
                        if let es = edgeScore(gi, lj), bestEdge == nil || es > bestEdge! { bestEdge = es }
                    }
                }
                let learned = bestEdge ?? (-1.2 + 0.25 * floorAt4(nvLP))
                let pDiff = abs(Double(qnotes[gi].pitch) - lanePitchEMA[lane])
                let pitchPen = -0.055 * (pDiff < 36.0 ? pDiff : 36.0)
                let idlePen = (lane == 2 && (tOn - laneLastOnQ[2]) > 4.0) ? -0.45 : 0.0
                return learned + overlapPen + pitchPen + idlePen
            }

            func intraChordCohesion(_ grp: [Int]) -> Double {
                if grp.count <= 1 { return 0.0 }
                let byIdx = grp.sorted()
                var coh = 0.0
                for posK in 1..<byIdx.count {
                    let gi = byIdx[posK]
                    let cmLP = vSpec.map { $0[gi * 2 + 1] } ?? -1.0
                    coh += 0.65 * floorAt4(cmLP)
                    var bestIntra: Double?
                    for gj in byIdx[..<posK] {
                        if let es = edgeScore(gi, gj), bestIntra == nil || es > bestIntra! { bestIntra = es }
                    }
                    if let bestIntra { coh += 0.45 * floorAt4(bestIntra) }
                }
                let durs = grp.map { pyMax(0.0625, qnotes[$0].durationQuarter) }
                let ratio = pyMaxOf(durs) / pyMinOf(durs)
                if ratio >= 1.8 { coh -= 0.70 * log2(ratio) }
                return coh
            }

            func crossCutPenalty(_ topGrp: [Int], _ botGrp: [Int]) -> Double {
                var pen = 0.0
                for gi in topGrp {
                    for gj in botGrp {
                        if let es = edgeScore(gi, gj), es > -1.5 { pen -= 0.50 * (es + 1.5) }
                    }
                }
                if let vSpec {
                    let allSorted = (topGrp + botGrp).sorted()
                    let topSet = Set(topGrp)
                    for idxPos in 1..<allSorted.count {
                        let gi = allSorted[idxPos]
                        let prevG = allSorted[idxPos - 1]
                        if topSet.contains(gi) != topSet.contains(prevG) {
                            let cm = vSpec[gi * 2 + 1]
                            pen -= 0.90 * exp(cm < 0.0 ? cm : 0.0)
                        }
                    }
                }
                return pen
            }

            func commitLane(_ lane: Int, _ grp: [Int], _ tOn: Double) {
                for gi in grp {
                    qnotes[gi].voice = lane
                    laneRecent[lane].append(gi)
                    if laneRecent[lane].count > 8 { laneRecent[lane].removeFirst() }
                }
                laneLastGroup[lane] = grp
                laneEndQ[lane] = pyMaxOf(grp.map { qnotes[$0].onsetQuarter + qnotes[$0].durationQuarter })
                laneLastOnQ[lane] = tOn
                let meanP = meanPitch(grp)
                if !laneActive[lane] {
                    lanePitchEMA[lane] = meanP
                    laneActive[lane] = true
                } else {
                    lanePitchEMA[lane] = 0.65 * lanePitchEMA[lane] + 0.35 * meanP
                }
            }

            /// `sum(float(pitch) for x in grp) / float(len(grp))`.
            func meanPitch(_ grp: [Int]) -> Double {
                var s = 0.0
                for x in grp { s += Double(qnotes[x].pitch) }
                return s / Double(grp.count)
            }

            /// `sum(_note_to_lane_score(gi, lane, t_on) for gi in grp)`.
            func laneScoreSum(_ grp: [Int], _ lane: Int, _ tOn: Double) -> Double {
                var s = 0.0
                for gi in grp { s += noteToLaneScore(gi, lane, tOn) }
                return s
            }

            for ok in byOn.keys.sorted() {
                let group = byOn[ok]!.sorted { a, b in
                    qnotes[a].pitch != qnotes[b].pitch ? qnotes[a].pitch > qnotes[b].pitch : a < b
                }
                let tOn = qnotes[group[0]].onsetQuarter

                // Hypothesis A: the whole chord in lane 1 or lane 2.
                var splitAt: Int?  // nil = single
                var singleLane = 1
                var bestScore = -1e18
                let cohAll = intraChordCohesion(group)
                for lane in [1, 2] {
                    var sc = laneScoreSum(group, lane, tOn) + cohAll
                    if laneActive[1] && laneActive[2] {
                        let avgP = meanPitch(group)
                        if (lane == 1 && avgP >= lanePitchEMA[2]) || (lane == 2 && avgP < lanePitchEMA[1]) {
                            sc += 0.20
                        }
                    }
                    if sc > bestScore {
                        bestScore = sc
                        singleLane = lane
                        splitAt = nil
                    }
                }

                // Hypothesis B: group[:k] -> lane 1, group[k:] -> lane 2.
                if group.count >= 2 {
                    for k in 1..<group.count {
                        let gTop = Array(group[..<k])
                        let gBot = Array(group[k...])
                        let scTop = laneScoreSum(gTop, 1, tOn) + intraChordCohesion(gTop)
                        let scBot = laneScoreSum(gBot, 2, tOn) + intraChordCohesion(gBot)
                        let crossPen = crossCutPenalty(gTop, gBot)
                        let regB = 0.25
                        let splitCost = -0.95
                        let dTop = numpyMedian(gTop.map { qnotes[$0].durationQuarter })
                        let dBot = numpyMedian(gBot.map { qnotes[$0].durationQuarter })
                        let dRatio = pyMax(dTop, dBot) / pyMax(0.0625, dBot < dTop ? dBot : dTop)
                        let durSepBonus = dRatio >= 1.8 ? 0.55 * log2(dRatio) : 0.0
                        let scSplit = scTop + scBot + crossPen + regB + splitCost + durSepBonus
                        if scSplit > bestScore {
                            bestScore = scSplit
                            splitAt = k
                        }
                    }
                }

                if let k = splitAt {
                    commitLane(1, Array(group[..<k]), tOn)
                    commitLane(2, Array(group[k...]), tOn)
                } else {
                    commitLane(singleLane, group, tOn)
                }
            }
        }
    }

    /// Python `max(values)` (first maximum wins).
    private static func pyMaxOf(_ values: [Double]) -> Double {
        var best = values[0]
        for v in values.dropFirst() where v > best { best = v }
        return best
    }

    /// Python `min(values)` (first minimum wins).
    private static func pyMinOf(_ values: [Double]) -> Double {
        var best = values[0]
        for v in values.dropFirst() where v < best { best = v }
        return best
    }
}
