//
//  VoiceDecoding.swift
//  PianoTranscriber
//
//  Per-staff beam-search voice assignment (up to three lanes per staff) from the stitched Model 2
//  full-window voice pointer, ported from midi-to-score v0.4.3 `assign_voices_structured`
//  (`scorer/m2/m2_decode.py`).
//

import Foundation

enum VoiceDecoding {
    /// A still-sounding note of a lane: `(pitch, end_q)`.
    private struct Held {
        var pitch: Int
        var endQ: Double
    }

    /// One voice lane of a beam state: `(a, lg, rec, act, end, lon, ema)`.
    private struct Lane {
        var active = false
        var lastGroup: [Int] = []
        var recent: [Int] = []  // last 8 notes, oldest first
        var held: [Held] = []
        var endQ = -1e9
        var lastOnQ = -1e9
        var pitchEMA: Double
    }

    private struct BeamState {
        var score: Double
        /// Lanes 1, 2 and 3.
        var lanes: [Lane]
        /// Index into the decode's history (the Python back pointer), -1 for none.
        var back: Int
    }

    /// The beam's duplicate-state signature `(a1, a2, a3, lg1, lg2, lg3, end1, end2, end3)`.
    private struct Signature: Hashable {
        var active: [Bool]
        var lastGroups: [[Int]]
        var ends: [Int]
    }

    /// A chord partition into lanes 1, 2 and 3 (positions in the chord, high to low pitch).
    private struct Partition: Hashable {
        var g: [[Int]]
    }

    /// `(r, is_mate, p_intra)` of a chord note in its lane.
    private struct Mate {
        var r: Int
        var isMate: Bool
        var pIntra: Double
    }

    private struct CandInfo {
        var g: [[Int]]
        var meta: [[Mate]]
        var intraBonus: Double
        var pMean: [Double]
        var pts: [[Int]]
    }

    private struct Candidate {
        var score: Double
        var state: Int
        /// Lane (1...3) for a single note, candidate index for a chord.
        var pick: Int
        var still: [[Held]]
    }

    /// Port of `assign_voices_structured` as `decode_durations_and_voices_coupled` calls it: sets `voice`
    /// (1...`maxVoicesPerStaff`) per staff by a beam search over the stitched voice heads.
    /// - `vSpec`: stitched `acc_v_spec`, `n x 2` row-major (`new_voice`, `chord_mate` log-probs).
    /// - `voiceLookbackLogp`: stitched `voice_lookback_logp`, `n x lags` row-major float32
    ///   (log-prob that the note `k` notes back is the predecessor in its voice; `-1e9` = no data).
    static func assignVoicesStructured(_ qnotes: inout [QuantizedNote], vSpec: [Double], voiceLookbackLogp: [Float],
                                       beamWidth: Int = 8, maxVoicesPerStaff: Int = 3, openVoice3Penalty: Double = 1.35,
                                       l3IdlePen: Double = 0.25, l3HomophonyPen: Double = 0.40) {
        let n = qnotes.count
        if n == 0 { return }
        precondition(vSpec.count == n * 2 && voiceLookbackLogp.count % n == 0)
        precondition(maxVoicesPerStaff >= 1, "max_voices_per_staff must be >= 1")
        if maxVoicesPerStaff == 1 {
            for i in 0..<n { qnotes[i].voice = 1 }
            return
        }

        let minProb = exp(-6.0)
        let lb = voiceLookbackLogp.count / n
        let bw = max(1, beamWidth)
        let beamMargin = 5.0
        let useLane3 = maxVoicesPerStaff >= 3

        let overlapPenW = 1.05
        let openL2Pen = 0.20
        let l2IdlePen = 0.15
        let l2HomophonyPen = 0.04
        let openL3Pen = openVoice3Penalty
        let l3IdleP = l3IdlePen
        let l3HomoP = l3HomophonyPen
        let pitchJumpW = 0.030
        let crossPenW = 0.35
        let cmMarginW = 0.08
        let cmMarginCenter = 4.2
        let durSepW = 0.45
        // Python `max(l3_idle_p, open_l3_pen)`.
        let l3IdleCost = openL3Pen > l3IdleP ? openL3Pen : l3IdleP
        let farBias = [-1.0, -1.2, -1.3]

        // `np.where(v > -1e5, np.exp(np.minimum(0.0, v)), -1.0)` in float32.
        let vp: [Float] = voiceLookbackLogp.map { v in v > -1e5 ? expf(v < 0 ? v : 0) : -1.0 }

        let pitches = qnotes.map(\.pitch)
        let onQs = qnotes.map(\.onsetQuarter)
        let durQs = qnotes.map { pyMax(0.0625, $0.durationQuarter) }
        // Grace notes take no metrical time, so they never hold a lane.
        let endQs = (0..<n).map { qnotes[$0].isGrace ? onQs[$0] : onQs[$0] + durQs[$0] }
        let staves = qnotes.map(\.staff)

        let nvLps = (0..<n).map { vSpec[$0 * 2] }
        let cmLps = (0..<n).map { vSpec[$0 * 2 + 1] }
        let cmProbs = cmLps.map { exp($0 < 0.0 ? $0 : 0.0) }

        /// Predecessor probability of `lj` for note `gi` (either direction), or -1 when unknown.
        func edgeProb(_ gi: Int, _ lj: Int) -> Double {
            let d = gi - lj
            if 0 < d && d <= lb { return Double(vp[gi * lb + d - 1]) }
            if 0 < -d && -d <= lb { return Double(vp[lj * lb - d - 1]) }
            return -1.0
        }

        @inline(__always) func clampedLog(_ p: Double) -> Double { log(p > minProb ? p : minProb) }

        /// `_lane_hist_score`: summed predecessor probability of `gi` over the lane's last group, else 0.7 x over
        /// its recent notes, and its clamped log; without any data `(0, far_bias + 0.15 * max(-4, new_voice))`.
        func laneHistScore(_ gi: Int, _ lane: Lane, _ far: Double) -> (sum: Double, logScore: Double) {
            var sP = 0.0
            var found = false
            for lj in lane.lastGroup {
                let v = edgeProb(gi, lj)
                if v >= 0.0 {
                    sP += v
                    found = true
                }
            }
            if !found {
                for lj in lane.recent {
                    let v = edgeProb(gi, lj)
                    if v >= 0.0 {
                        sP += 0.7 * v
                        found = true
                    }
                }
            }
            if found { return (sP, clampedLog(sP)) }
            let nv = nvLps[gi]
            return (0.0, far + 0.15 * (nv > -4.0 ? nv : -4.0))
        }

        func pitchJump(_ p: Double, _ ema: Double) -> Double {
            let dp = abs(p - ema)
            return pitchJumpW * (dp < 30.0 ? dp : 30.0)
        }

        /// `() if (not act or end <= thr) else tuple(x for x in act if x[1] > thr)`.
        func stillHeld(_ lane: Lane, _ thr: Double) -> [Held] {
            if lane.held.isEmpty || lane.endQ <= thr { return [] }
            return lane.held.filter { $0.endQ > thr }
        }

        func lastEight(_ a: [Int], _ b: [Int]) -> [Int] { Array((a + b).suffix(8)) }

        /// Python `max(x[1] for x in held)`.
        func maxEnd(_ held: [Held]) -> Double {
            var m = held[0].endQ
            for h in held.dropFirst() where h.endQ > m { m = h.endQ }
            return m
        }

        /// Python `sorted(..., key=lambda x: x[0], reverse=True)` (stable).
        func sortedDescending(_ c: [Candidate]) -> [Candidate] { stableSorted(c) { $0.score > $1.score } }

        var history: [(prev: Int, g: [[Int]])] = []

        for staff in [1, 2] {
            let idxs = (0..<n).filter { staves[$0] == staff }
            if idxs.isEmpty { continue }

            var byOn: [Int: [Int]] = [:]
            for i in idxs { byOn[Int(roundHalfEven(onQs[i] * 48.0)), default: []].append(i) }

            let initEMA: [Double] = staff == 1 ? [72.0, 64.0, 58.0] : [52.0, 44.0, 38.0]
            var beam = [BeamState(score: 0.0, lanes: initEMA.map { Lane(pitchEMA: $0) }, back: -1)]

            for ok in byOn.keys.sorted() {
                let rawG = byOn[ok]!
                let kLen = rawG.count

                // ---- Single note ----
                if kLen == 1 {
                    let gi = rawG[0]
                    let tOn = onQs[gi]
                    let tOvThr = tOn + 0.05
                    let gp = pitches[gi]
                    let gpD = Double(gp)
                    let ge = endQs[gi]
                    let nvGi = nvLps[gi]
                    let nvCl6 = nvGi > -6.0 ? nvGi : -6.0
                    let nvOpen2 = 0.25 * nvCl6 - openL2Pen
                    let nvOpen3 = 0.25 * nvCl6 - openL3Pen

                    var nextCands: [Candidate] = []
                    for (stIdx, st) in beam.enumerated() {
                        let (l1, l2, l3) = (st.lanes[0], st.lanes[1], st.lanes[2])
                        let still = st.lanes.map { stillHeld($0, tOvThr) }
                        let (still1, still2, still3) = (still[0], still[1], still[2])

                        // Option 1: lane 1.
                        var sc1 = st.score
                        if still1.contains(where: { $0.pitch != gp }) { sc1 -= overlapPenW }
                        if l1.active {
                            sc1 += laneHistScore(gi, l1, farBias[0]).logScore
                            sc1 -= pitchJump(gpD, l1.pitchEMA)
                            if l2.active && gpD < l2.pitchEMA - 2.0 { sc1 -= 0.15 }
                            if l3.active && gpD < l3.pitchEMA - 2.0 { sc1 -= 0.15 }
                        }
                        nextCands.append(Candidate(score: sc1, state: stIdx, pick: 1, still: still))

                        // Option 2: lane 2 (symmetry break when both lanes are inactive).
                        if l1.active || l2.active {
                            var sc2 = st.score
                            if still2.contains(where: { $0.pitch != gp }) { sc2 -= overlapPenW }
                            if !l2.active {
                                sc2 += nvOpen2
                            } else {
                                if (tOn - l2.lastOnQ) > 4.0 {
                                    sc2 -= l2IdlePen
                                } else if still1.isEmpty && still2.isEmpty && still3.isEmpty {
                                    sc2 -= l2HomophonyPen
                                }
                                sc2 += laneHistScore(gi, l2, farBias[1]).logScore
                                sc2 -= pitchJump(gpD, l2.pitchEMA)
                                if l1.active && gpD > l1.pitchEMA + 2.0 { sc2 -= 0.15 }
                                if l3.active && gpD < l3.pitchEMA - 2.0 { sc2 -= 0.15 }
                            }
                            nextCands.append(Candidate(score: sc2, state: stIdx, pick: 2, still: still))
                        }

                        // Option 3: lane 3, once lanes 1 and 2 are open; a new lane 3 only while both are held.
                        if useLane3 && l1.active && l2.active && (l3.active || (!still1.isEmpty && !still2.isEmpty)) {
                            var sc3 = st.score
                            if still3.contains(where: { $0.pitch != gp }) { sc3 -= overlapPenW }
                            if !l3.active {
                                sc3 += nvOpen3
                            } else {
                                if (tOn - l3.lastOnQ) > 4.0 {
                                    sc3 -= l3IdleCost
                                } else if !(!still1.isEmpty && !still2.isEmpty) {
                                    sc3 -= l3HomoP
                                }
                                sc3 += laneHistScore(gi, l3, farBias[2]).logScore
                                sc3 -= pitchJump(gpD, l3.pitchEMA)
                                if gpD > l2.pitchEMA + 2.0 { sc3 -= 0.15 }
                                if gpD > l1.pitchEMA + 2.0 { sc3 -= 0.15 }
                            }
                            nextCands.append(Candidate(score: sc3, state: stIdx, pick: 3, still: still))
                        }
                    }

                    if nextCands.count > 1 { nextCands = sortedDescending(nextCands) }
                    let thrSc = nextCands[0].score - beamMargin
                    var newBeam: [BeamState] = []
                    var seenSigs = Set<Signature>()
                    let giLb = gi - lb

                    for c in nextCands {
                        if c.score < thrSc { break }
                        let st = beam[c.state]
                        let p = c.pick - 1
                        var lanes = st.lanes
                        var sig = Signature(active: [], lastGroups: [], ends: [])
                        for k in 0..<3 {
                            if k == p {
                                let held = c.still[k].filter { $0.pitch != gp } + [Held(pitch: gp, endQ: ge)]
                                let end = held.count == 1 ? ge : maxEnd(held)
                                sig.active.append(true)
                                sig.lastGroups.append([gi])
                                sig.ends.append(Int(end * 8.0))
                                lanes[k].held = held
                                lanes[k].endQ = end
                                lanes[k].pitchEMA = !st.lanes[k].active ? gpD : (0.65 * st.lanes[k].pitchEMA + 0.35 * gpD)
                                lanes[k].active = true
                                lanes[k].lastGroup = [gi]
                                lanes[k].recent = lastEight(st.lanes[k].recent, [gi])
                                lanes[k].lastOnQ = tOn
                            } else {
                                let lane = st.lanes[k]
                                sig.active.append(lane.active)
                                sig.lastGroups.append((lane.lastGroup.last.map { $0 >= giLb } ?? false) ? lane.lastGroup : [])
                                sig.ends.append(c.still[k].isEmpty ? -1 : Int(lane.endQ * 8.0))
                                lanes[k].held = c.still[k]
                            }
                        }
                        if seenSigs.contains(sig) { continue }
                        seenSigs.insert(sig)
                        var g: [[Int]] = [[], [], []]
                        g[p] = [gi]
                        history.append((st.back, g))
                        newBeam.append(BeamState(score: c.score, lanes: lanes, back: history.count - 1))
                        if newBeam.count >= bw { break }
                    }
                    beam = newBeam
                    continue
                }

                // ---- Chord (two or more notes) ----
                let group = rawG.sorted { pitches[$0] != pitches[$1] ? pitches[$0] > pitches[$1] : $0 < $1 }
                let tOn = onQs[group[0]]
                let tOvThr = tOn + 0.05
                let gPitches = group.map { pitches[$0] }
                let gDurs = group.map { durQs[$0] }
                let gEnds = group.map { endQs[$0] }
                let giLb = group.max()! - lb
                let orderByGi = (0..<kLen).sorted { group[$0] < group[$1] }

                // Intra-chord predecessor probabilities `[r][q]` (later note r, earlier note q).
                var intraP = [[Double]](repeating: [Double](repeating: 0.0, count: kLen), count: kLen)
                for r in 0..<kLen {
                    for q in 0..<kLen where group[r] > group[q] {
                        let v = edgeProb(group[r], group[q])
                        if v >= 0.0 { intraP[r][q] = v }
                    }
                }

                // Candidate partitions into lanes 1, 2 and 3, in Python's insertion order.
                let allLocs = Array(0..<kLen)
                var cands: [Partition] = []
                var seenP = Set<Partition>()
                func add(_ a: [Int], _ b: [Int], _ c: [Int]) {
                    let p = Partition(g: [a, b, c])
                    if !seenP.contains(p) {
                        seenP.insert(p)
                        cands.append(p)
                    }
                }
                add(allLocs, [], [])
                add([], allLocs, [])
                if kLen == 2 {
                    add([0], [1], [])
                    add([1], [0], [])
                } else if kLen == 3 {
                    for (p1, p2) in [([0], [1, 2]), ([1, 2], [0]), ([0, 1], [2]), ([2], [0, 1]), ([0, 2], [1]), ([1], [0, 2])] {
                        add(p1, p2, [])
                    }
                } else {
                    // Contiguous pitch splits (also crossed when there are at most six notes).
                    for splitK in 1..<kLen {
                        let gHi = Array(allLocs[..<splitK]), gLo = Array(allLocs[splitK...])
                        add(gHi, gLo, [])
                        if kLen <= 6 { add(gLo, gHi, []) }
                    }
                    // Held-note split when the chord's durations contrast by 1.8x or more.
                    if pyMaxOf(gDurs) / pyMinOf(gDurs) >= 1.8 {
                        let medD = gDurs.sorted()[kLen / 2]
                        let gLong = (0..<kLen).filter { gDurs[$0] > medD * 1.3 }
                        let gShort = (0..<kLen).filter { !gLong.contains($0) }
                        if !gLong.isEmpty && !gShort.isEmpty {
                            add(gLong, gShort, [])
                            add(gShort, gLong, [])
                        }
                    }
                }
                if useLane3 {
                    add([], [], allLocs)
                    if kLen == 2 {
                        add([0], [], [1])
                        add([], [0], [1])
                        add([1], [], [0])
                        add([], [1], [0])
                    } else if kLen == 3 {
                        add([0], [], [1, 2])
                        add([0, 1], [], [2])
                        add([], [0], [1, 2])
                        add([], [0, 1], [2])
                        add([0], [1], [2])
                        add([0], [2], [1])
                        add([1], [0], [2])
                    } else {
                        for splitK in 1..<kLen {
                            let gHi = Array(allLocs[..<splitK]), gLo = Array(allLocs[splitK...])
                            add(gHi, [], gLo)
                            add([], gHi, gLo)
                        }
                        if kLen <= 6 {
                            for s1 in 1..<(kLen - 1) {
                                for s2 in (s1 + 1)..<kLen {
                                    add(Array(allLocs[..<s1]), Array(allLocs[s1..<s2]), Array(allLocs[s2...]))
                                }
                            }
                        } else {
                            add([allLocs[0]], Array(allLocs[1..<(kLen - 1)]), [allLocs[kLen - 1]])
                            let t1 = kLen / 3, t2 = (2 * kLen) / 3
                            add(Array(allLocs[..<t1]), Array(allLocs[t1..<t2]), Array(allLocs[t2...]))
                        }
                    }
                }

                /// `_seq_mean_f64(values)` (v0.4.2): left-to-right float64 sum, then one division.
                func mean(_ values: [Double]) -> Double { sequentialMean(values) }
                func meanPitch(_ pts: [Int]) -> Double { Double(pts.reduce(0, +)) / Double(pts.count) }

                // State-independent per-candidate scores.
                var candInfo: [CandInfo] = []
                for p in cands {
                    var intraBonus = 0.0
                    let activeGs = p.g.filter { !$0.isEmpty }
                    if activeGs.count > 1 {
                        var means: [Double] = []
                        for gx in activeGs {
                            if gx.count > 1 {
                                let ds = gx.map { gDurs[$0] }
                                let rx = pyMaxOf(ds) / pyMinOf(ds)
                                if rx >= 1.8 { intraBonus -= 0.35 * log(rx) }
                                means.append(mean(ds))
                            } else {
                                means.append(gDurs[gx[0]])
                            }
                        }
                        // Duration separation bonus between distinct voice lanes.
                        let dr = pyMaxOf(means) / pyMax(1e-6, pyMinOf(means))
                        if dr >= 1.8 { intraBonus += durSepW * log(dr) }
                    } else {
                        let dr = pyMaxOf(gDurs) / pyMinOf(gDurs)
                        if dr >= 1.8 { intraBonus -= 0.35 * log(dr) }
                    }

                    var metas: [[Mate]] = []
                    for gx in p.g {
                        var out: [Mate] = []
                        let ord = gx.count <= 1 ? gx : orderByGi.filter { gx.contains($0) }
                        for (posK, r) in ord.enumerated() {
                            if posK == 0 {
                                out.append(Mate(r: r, isMate: false, pIntra: 0.0))
                            } else {
                                let gi = group[r]
                                var pIntra = cmProbs[gi]
                                for prevR in ord[..<posK] { pIntra += intraP[r][prevR] }
                                out.append(Mate(r: r, isMate: true, pIntra: pIntra))
                                var margin = cmLps[gi] - nvLps[gi]
                                margin = margin > 6.0 ? 6.0 : (margin < -2.0 ? -2.0 : margin)
                                intraBonus += cmMarginW * (margin - cmMarginCenter)
                            }
                        }
                        metas.append(out)
                    }

                    let pts = p.g.map { $0.map { gPitches[$0] } }
                    let pMean = pts.map { $0.isEmpty ? 0.0 : meanPitch($0) }
                    // Pairwise voice crossing (the chord is sorted high to low).
                    for (a, b) in [(0, 1), (0, 2), (1, 2)] where !pts[a].isEmpty && !pts[b].isEmpty {
                        let lowA = pts[a][pts[a].count - 1]
                        if pts[b][0] > lowA { intraBonus -= crossPenW + 0.04 * Double(pts[b][0] - lowA) }
                    }
                    candInfo.append(CandInfo(g: p.g, meta: metas, intraBonus: intraBonus, pMean: pMean, pts: pts))
                }

                // `len({round(d * 16.0) for d in g_durs})`.
                let nDistinctDurs = Set(gDurs.map { roundHalfEven($0 * 16.0) }).count
                let chordHas2Durs = kLen >= 2 && nDistinctDurs >= 2
                let chordHas3Durs = kLen >= 3 && nDistinctDurs >= 3

                var nextCands: [Candidate] = []
                for (stIdx, st) in beam.enumerated() {
                    let still = st.lanes.map { stillHeld($0, tOvThr) }
                    let (a1, a2, a3) = (st.lanes[0].active, st.lanes[1].active, st.lanes[2].active)

                    var pHist = [[Double]](repeating: [Double](repeating: 0.0, count: kLen), count: 3)
                    var lFirst = pHist
                    var pj = pHist
                    for k in 0..<3 {
                        if k == 2 && !useLane3 { continue }
                        let lane = st.lanes[k]
                        if lane.active {
                            for r in 0..<kLen {
                                let (sP, lF) = laneHistScore(group[r], lane, farBias[k])
                                pHist[k][r] = sP
                                lFirst[k][r] = lF
                                pj[k][r] = -pitchJump(Double(gPitches[r]), lane.pitchEMA)
                            }
                        } else if k > 0 {
                            for r in 0..<kLen {
                                let nv = nvLps[group[r]]
                                lFirst[k][r] = 0.25 * (nv > -6.0 ? nv : -6.0)
                            }
                        }
                    }

                    let l2Idle = a2 && (tOn - st.lanes[1].lastOnQ) > 4.0
                    let l3Idle = a3 && (tOn - st.lanes[2].lastOnQ) > 4.0
                    let anyStill = still.contains { !$0.isEmpty }
                    let held1 = !still[0].isEmpty, held2 = !still[1].isEmpty
                    let both12Held = held1 && held2

                    for (ci, c) in candInfo.enumerated() {
                        let (g1, g2, g3) = (!c.g[0].isEmpty, !c.g[1].isEmpty, !c.g[2].isEmpty)
                        let heldPlusTwo = (held1 && g2 && chordHas2Durs) || (held2 && g1 && chordHas2Durs)
                        // Symmetry breaking on unopened lanes.
                        if !a1 && !a2 && !a3 {
                            if !g1 { continue }
                            if g2 && c.pMean[1] > c.pMean[0] + voiceTieEps { continue }
                            if g3 && (!g2 || c.pMean[2] > c.pMean[1] + voiceTieEps || !chordHas3Durs) { continue }
                        } else if g3 && !a3 {
                            // Open lane 3 when lanes 1 and 2 are both held, one is held while two voices of
                            // different lengths enter, or the chord brings three distinct durations.
                            if !((a1 || g1) && (a2 || g2)) { continue }
                            if !(both12Held || heldPlusTwo || (g1 && g2 && chordHas3Durs)) { continue }
                        }

                        var sc = st.score + c.intraBonus
                        for k in 0..<3 where !c.g[k].isEmpty {
                            let active = st.lanes[k].active
                            if still[k].contains(where: { !c.pts[k].contains($0.pitch) }) { sc -= overlapPenW }
                            if k == 0 && !active {
                                for m in c.meta[k] where m.isMate { sc += clampedLog(m.pIntra) }
                                continue
                            }
                            if !active {
                                sc -= k == 1 ? openL2Pen : openL3Pen
                                for m in c.meta[k] {
                                    sc += m.isMate ? clampedLog(m.pIntra) : lFirst[k][m.r]
                                }
                                continue
                            }
                            if k == 1 {
                                if l2Idle {
                                    sc -= l2IdlePen
                                } else if !g1 && !g3 && !anyStill {
                                    sc -= l2HomophonyPen
                                }
                            } else if k == 2 {
                                let threeWayNeed = both12Held || heldPlusTwo || (g1 && g2 && chordHas3Durs)
                                if l3Idle {
                                    sc -= l3IdleCost
                                } else if !threeWayNeed {
                                    sc -= l3HomoP
                                }
                            }
                            for m in c.meta[k] {
                                if m.isMate {
                                    sc += clampedLog(m.pIntra + pHist[k][m.r]) + pj[k][m.r]
                                } else {
                                    sc += lFirst[k][m.r] + pj[k][m.r]
                                }
                            }
                        }

                        let ema = st.lanes.map(\.pitchEMA)
                        if a1 && a2 {
                            if g1 && !g2 && c.pMean[0] < ema[1] - 2.0 - voiceTieEps {
                                sc -= 0.15
                            } else if g2 && !g1 && c.pMean[1] > ema[0] + 2.0 + voiceTieEps {
                                sc -= 0.15
                            }
                        }
                        if a3 {
                            if g1 && !g3 && c.pMean[0] < ema[2] - 2.0 - voiceTieEps { sc -= 0.15 }
                            if g2 && !g3 && c.pMean[1] < ema[2] - 2.0 - voiceTieEps { sc -= 0.15 }
                            if g3 && !g2 && a2 && c.pMean[2] > ema[1] + 2.0 + voiceTieEps { sc -= 0.15 }
                            if g3 && !g1 && a1 && c.pMean[2] > ema[0] + 2.0 + voiceTieEps { sc -= 0.15 }
                        }
                        nextCands.append(Candidate(score: sc, state: stIdx, pick: ci, still: still))
                    }
                }

                nextCands = sortedDescending(nextCands)
                let thrSc = nextCands[0].score - beamMargin
                var newBeam: [BeamState] = []
                var seenSigs = Set<Signature>()

                /// The lane after taking `g` (chord positions; empty keeps the lane, pruned to `still`).
                func advance(_ lane: Lane, _ g: [Int], _ pts: [Int], _ pMean: Double, _ still: [Held]) -> (Lane, [Int]) {
                    var out = lane
                    guard !g.isEmpty else {
                        out.held = still
                        return (out, [])
                    }
                    let gGi = g.map { group[$0] }
                    out.active = true
                    out.lastGroup = gGi
                    out.recent = lastEight(lane.recent, gGi)
                    let newHeld = g.map { Held(pitch: gPitches[$0], endQ: gEnds[$0]) }
                    out.held = still.isEmpty ? newHeld : still.filter { !pts.contains($0.pitch) } + newHeld
                    out.endQ = maxEnd(out.held)
                    out.lastOnQ = tOn
                    out.pitchEMA = !lane.active ? pMean : (0.65 * lane.pitchEMA + 0.35 * pMean)
                    return (out, gGi)
                }

                for c in nextCands {
                    if c.score < thrSc { break }
                    let st = beam[c.state]
                    let info = candInfo[c.pick]
                    var lanes: [Lane] = []
                    var gis: [[Int]] = []
                    var sig = Signature(active: [], lastGroups: [], ends: [])
                    for k in 0..<3 {
                        let (lane, gGi) = advance(st.lanes[k], info.g[k], info.pts[k], info.pMean[k], c.still[k])
                        lanes.append(lane)
                        gis.append(gGi)
                        sig.active.append(lane.active)
                        sig.lastGroups.append((lane.lastGroup.last.map { $0 >= giLb } ?? false) ? lane.lastGroup : [])
                        sig.ends.append(lane.held.isEmpty ? -1 : Int(lane.endQ * 8.0))
                    }
                    if seenSigs.contains(sig) { continue }
                    seenSigs.insert(sig)
                    history.append((st.back, gis))
                    newBeam.append(BeamState(score: c.score, lanes: lanes, back: history.count - 1))
                    if newBeam.count >= bw { break }
                }
                beam = newBeam
            }

            // Backtrack the best path.
            var ptr = beam[0].back
            while ptr >= 0 {
                let h = history[ptr]
                for (k, g) in h.g.enumerated() { for gi in g { qnotes[gi].voice = k + 1 } }
                ptr = h.prev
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
