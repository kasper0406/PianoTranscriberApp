//
//  VoiceDecoding.swift
//  PianoTranscriber
//
//  Per-staff beam-search voice assignment from stitched Model 2 voice log-probabilities, ported
//  from midi-to-score v0.3.0 `assign_voices_structured` (`scorer/m2/m2_decode.py`).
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
        var l1: Lane
        var l2: Lane
        /// Index into the decode's history (the Python back pointer), -1 for none.
        var back: Int
    }

    /// The beam's duplicate-state signature.
    private struct Signature: Hashable {
        var a1: Bool, a2: Bool
        var lg1: [Int], lg2: [Int]
        var end1: Int, end2: Int
    }

    /// A chord partition into lane 1 and lane 2 (positions in the chord, high to low pitch).
    private struct Partition: Hashable {
        var g1: [Int]
        var g2: [Int]
    }

    /// `(r, is_mate, p_intra)` of a chord note in its lane.
    private struct Mate {
        var r: Int
        var isMate: Bool
        var pIntra: Double
    }

    private struct CandInfo {
        var g1: [Int], g2: [Int]
        var g1Meta: [Mate], g2Meta: [Mate]
        var intraBonus: Double
        var p1Mean: Double, p2Mean: Double
        var p1Pts: [Int], p2Pts: [Int]
    }

    private struct Candidate {
        var score: Double
        var state: Int
        /// Lane (1 or 2) for a single note, candidate index for a chord.
        var pick: Int
        var still1: [Held]
        var still2: [Held]
    }

    /// Port of `assign_voices_structured` as `predict_piece_model2` calls it: sets `voice` (1 or 2)
    /// per staff by a beam search over the stitched voice heads.
    /// - `vSpec`: stitched `acc_v_spec`, `n x 2` row-major float64 (`new_voice`, `chord_mate` log-probs).
    /// - `voiceLookbackLogp`: stitched `voice_lookback_logp`, `n x lookback` row-major float32
    ///   (log-prob that the note `k` notes back is the predecessor in its voice; `-1e9` = no data).
    static func assignVoicesStructured(_ qnotes: inout [QuantizedNote], vSpec: [Double], voiceLookbackLogp: [Float],
                                       beamWidth: Int = 6) {
        let n = qnotes.count
        if n == 0 { return }
        precondition(vSpec.count == n * 2 && voiceLookbackLogp.count % n == 0)

        let minProb = exp(-6.0)
        let lb = voiceLookbackLogp.count / n
        let bw = max(1, beamWidth)
        let beamMargin = 5.0

        let overlapPenW = 1.05
        let openL2Pen = 0.20
        let l2IdlePen = 0.15
        let l2HomophonyPen = 0.04
        let pitchJumpW = 0.030
        let crossPenW = 0.35
        let cmMarginW = 0.08
        let cmMarginCenter = 4.2
        let durSepW = 0.45

        // `np.where(v > -1e5, np.exp(np.minimum(0.0, v)), -1.0)` in float32, then widened.
        let vp: [Double] = voiceLookbackLogp.map { v in v > -1e5 ? Double(expf(v < 0 ? v : 0)) : -1.0 }

        let pitches = qnotes.map(\.pitch)
        let onQs = qnotes.map(\.onsetQuarter)
        let durQs = qnotes.map { pyMax(0.0625, $0.durationQuarter) }
        let endQs = (0..<n).map { onQs[$0] + durQs[$0] }
        let staves = qnotes.map(\.staff)

        let nvLps = (0..<n).map { vSpec[$0 * 2] }
        let cmLps = (0..<n).map { vSpec[$0 * 2 + 1] }
        let cmProbs = cmLps.map { exp($0 < 0.0 ? $0 : 0.0) }

        /// Predecessor probability of `lj` for note `gi` (either direction), or -1 when unknown.
        func edgeProb(_ gi: Int, _ lj: Int) -> Double {
            let d = gi - lj
            if 0 < d && d <= lb { return vp[gi * lb + d - 1] }
            if 0 < -d && -d <= lb { return vp[lj * lb - d - 1] }
            return -1.0
        }

        /// Summed predecessor probability of `gi` over the lane's last group, else 0.7 x over its
        /// recent notes; `found` is false when no pair had data.
        func historyProb(_ gi: Int, _ lane: Lane) -> (sum: Double, found: Bool) {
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
            return (sP, found)
        }

        @inline(__always) func clampedLog(_ p: Double) -> Double { log(p > minProb ? p : minProb) }

        func pitchJump(_ p: Int, _ ema: Double) -> Double {
            var dp = Double(p) - ema
            if dp < 0.0 { dp = -dp }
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

        var history: [(prev: Int, g1: [Int], g2: [Int])] = []

        for staff in [1, 2] {
            let idxs = (0..<n).filter { staves[$0] == staff }
            if idxs.isEmpty { continue }

            var byOn: [Int: [Int]] = [:]
            for i in idxs { byOn[Int(roundHalfEven(onQs[i] * 48.0)), default: []].append(i) }

            var beam = [BeamState(score: 0.0, l1: Lane(pitchEMA: staff == 1 ? 72.0 : 52.0),
                                  l2: Lane(pitchEMA: staff == 1 ? 64.0 : 44.0), back: -1)]

            for ok in byOn.keys.sorted() {
                let rawG = byOn[ok]!
                let kLen = rawG.count

                // ---- Single note ----
                if kLen == 1 {
                    let gi = rawG[0]
                    let tOn = onQs[gi]
                    let tOvThr = tOn + 0.05
                    let gp = pitches[gi]
                    let ge = endQs[gi]
                    let nvGi = nvLps[gi]
                    let nvC4 = nvGi > -4.0 ? nvGi : -4.0
                    let nvFar1 = -1.0 + 0.15 * nvC4
                    let nvOpen2 = 0.25 * (nvGi > -6.0 ? nvGi : -6.0) - openL2Pen
                    let nvFar2 = -1.2 + 0.15 * nvC4

                    var nextCands: [Candidate] = []
                    for (stIdx, st) in beam.enumerated() {
                        let still1 = stillHeld(st.l1, tOvThr)
                        let still2 = stillHeld(st.l2, tOvThr)

                        // Option 1: lane 1.
                        var sc1 = st.score
                        if still1.contains(where: { $0.pitch != gp }) { sc1 -= overlapPenW }
                        if st.l1.active {
                            let (sP, found) = historyProb(gi, st.l1)
                            sc1 += found ? clampedLog(sP) : nvFar1
                            sc1 -= pitchJump(gp, st.l1.pitchEMA)
                            if st.l2.active && Double(gp) < st.l2.pitchEMA - 2.0 { sc1 -= 0.15 }
                        }
                        nextCands.append(Candidate(score: sc1, state: stIdx, pick: 1, still1: still1, still2: still2))

                        // Option 2: lane 2 (symmetry break when both lanes are inactive).
                        if st.l1.active || st.l2.active {
                            var sc2 = st.score
                            if still2.contains(where: { $0.pitch != gp }) { sc2 -= overlapPenW }
                            if !st.l2.active {
                                sc2 += nvOpen2
                            } else {
                                if (tOn - st.l2.lastOnQ) > 4.0 {
                                    sc2 -= l2IdlePen
                                } else if still1.isEmpty && still2.isEmpty {
                                    sc2 -= l2HomophonyPen
                                }
                                let (sP, found) = historyProb(gi, st.l2)
                                sc2 += found ? clampedLog(sP) : nvFar2
                                sc2 -= pitchJump(gp, st.l2.pitchEMA)
                                if st.l1.active && Double(gp) > st.l1.pitchEMA + 2.0 { sc2 -= 0.15 }
                            }
                            nextCands.append(Candidate(score: sc2, state: stIdx, pick: 2, still1: still1, still2: still2))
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
                        var l1 = st.l1, l2 = st.l2
                        let sig: Signature
                        if c.pick == 1 {
                            l1.held = c.still1.filter { $0.pitch != gp } + [Held(pitch: gp, endQ: ge)]
                            l1.endQ = l1.held.count == 1 ? ge : maxEnd(l1.held)
                            l1.pitchEMA = !st.l1.active ? Double(gp) : (0.65 * st.l1.pitchEMA + 0.35 * Double(gp))
                            let lg2S = (st.l2.lastGroup.last.map { $0 >= giLb } ?? false) ? st.l2.lastGroup : []
                            sig = Signature(a1: true, a2: st.l2.active, lg1: [gi], lg2: lg2S, end1: Int(l1.endQ * 8.0),
                                            end2: c.still2.isEmpty ? -1 : Int(st.l2.endQ * 8.0))
                            if seenSigs.contains(sig) { continue }
                            l1.active = true
                            l1.lastGroup = [gi]
                            l1.recent = lastEight(st.l1.recent, [gi])
                            l1.lastOnQ = tOn
                            l2.held = c.still2
                            history.append((st.back, [gi], []))
                        } else {
                            l2.held = c.still2.filter { $0.pitch != gp } + [Held(pitch: gp, endQ: ge)]
                            l2.endQ = l2.held.count == 1 ? ge : maxEnd(l2.held)
                            l2.pitchEMA = !st.l2.active ? Double(gp) : (0.65 * st.l2.pitchEMA + 0.35 * Double(gp))
                            let lg1S = (st.l1.lastGroup.last.map { $0 >= giLb } ?? false) ? st.l1.lastGroup : []
                            sig = Signature(a1: st.l1.active, a2: true, lg1: lg1S, lg2: [gi],
                                            end1: c.still1.isEmpty ? -1 : Int(st.l1.endQ * 8.0), end2: Int(l2.endQ * 8.0))
                            if seenSigs.contains(sig) { continue }
                            l2.active = true
                            l2.lastGroup = [gi]
                            l2.recent = lastEight(st.l2.recent, [gi])
                            l2.lastOnQ = tOn
                            l1.held = c.still1
                            history.append((st.back, [], [gi]))
                        }
                        seenSigs.insert(sig)
                        newBeam.append(BeamState(score: c.score, l1: l1, l2: l2, back: history.count - 1))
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
                        let d = group[r] - group[q]
                        if d <= lb {
                            let v = vp[group[r] * lb + d - 1]
                            if v >= 0.0 { intraP[r][q] = v }
                        }
                    }
                }

                // Candidate partitions into lane 1 / lane 2.
                let cands: [Partition]
                if kLen == 2 {
                    cands = [.init(g1: [0, 1], g2: []), .init(g1: [], g2: [0, 1]), .init(g1: [0], g2: [1]), .init(g1: [1], g2: [0])]
                } else if kLen == 3 {
                    cands = [.init(g1: [0, 1, 2], g2: []), .init(g1: [], g2: [0, 1, 2]),
                             .init(g1: [0], g2: [1, 2]), .init(g1: [1, 2], g2: [0]),
                             .init(g1: [0, 1], g2: [2]), .init(g1: [2], g2: [0, 1]),
                             .init(g1: [0, 2], g2: [1]), .init(g1: [1], g2: [0, 2])]
                } else {
                    let allLocs = Array(0..<kLen)
                    var list: [Partition] = [.init(g1: allLocs, g2: []), .init(g1: [], g2: allLocs)]
                    var seenP = Set(list)
                    func add(_ p: Partition) {
                        if !seenP.contains(p) {
                            seenP.insert(p)
                            list.append(p)
                        }
                    }
                    // Contiguous pitch splits (also crossed when there are at most six notes).
                    for splitK in 1..<kLen {
                        let gHi = Array(allLocs[..<splitK]), gLo = Array(allLocs[splitK...])
                        add(Partition(g1: gHi, g2: gLo))
                        if kLen <= 6 { add(Partition(g1: gLo, g2: gHi)) }
                    }
                    // Held-note split when the chord's durations contrast by 1.8x or more.
                    if pyMaxOf(gDurs) / pyMinOf(gDurs) >= 1.8 {
                        let medD = gDurs.sorted()[kLen / 2]
                        let gLong = (0..<kLen).filter { gDurs[$0] > medD * 1.3 }
                        let gShort = (0..<kLen).filter { !gLong.contains($0) }
                        if !gLong.isEmpty && !gShort.isEmpty {
                            add(Partition(g1: gLong, g2: gShort))
                            add(Partition(g1: gShort, g2: gLong))
                        }
                    }
                    cands = list
                }

                /// `sum(g_durs[r] for r in g) / len(g)`.
                func meanDur(_ g: [Int]) -> Double {
                    var s = 0.0
                    for r in g { s += gDurs[r] }
                    return s / Double(g.count)
                }
                func durRatio(_ g: [Int]) -> Double { pyMaxOf(g.map { gDurs[$0] }) / pyMinOf(g.map { gDurs[$0] }) }
                func meanPitch(_ pts: [Int]) -> Double { Double(pts.reduce(0, +)) / Double(pts.count) }

                // State-independent per-candidate scores.
                var candInfo: [CandInfo] = []
                for p in cands {
                    let g1 = p.g1, g2 = p.g2
                    var intraBonus = 0.0
                    if !g1.isEmpty && !g2.isEmpty {
                        var m1 = gDurs[g1[0]], m2 = gDurs[g2[0]]
                        if g1.count > 1 {
                            let r1 = durRatio(g1)
                            if r1 >= 1.8 { intraBonus -= 0.35 * log(r1) }
                            m1 = meanDur(g1)
                        }
                        if g2.count > 1 {
                            let r2 = durRatio(g2)
                            if r2 >= 1.8 { intraBonus -= 0.35 * log(r2) }
                            m2 = meanDur(g2)
                        }
                        let dr = m1 >= m2 ? m1 / m2 : m2 / m1
                        if dr >= 1.8 { intraBonus += durSepW * log(dr) }
                    } else {
                        let dr = pyMaxOf(gDurs) / pyMinOf(gDurs)
                        if dr >= 1.8 { intraBonus -= 0.35 * log(dr) }
                    }

                    func meta(_ g: [Int]) -> [Mate] {
                        var out: [Mate] = []
                        let ord = g.count == 1 ? g : orderByGi.filter { g.contains($0) }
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
                        return out
                    }
                    let g1Meta = meta(g1)
                    let g2Meta = meta(g2)

                    let p1Pts = g1.map { gPitches[$0] }, p2Pts = g2.map { gPitches[$0] }
                    let p1Mean = g1.isEmpty ? 0.0 : meanPitch(p1Pts)
                    let p2Mean = g2.isEmpty ? 0.0 : meanPitch(p2Pts)
                    // Voice crossing.
                    if !g1.isEmpty && !g2.isEmpty && p2Pts[0] > p1Pts[p1Pts.count - 1] {
                        intraBonus -= crossPenW + 0.04 * Double(p2Pts[0] - p1Pts[p1Pts.count - 1])
                    }
                    candInfo.append(CandInfo(g1: g1, g2: g2, g1Meta: g1Meta, g2Meta: g2Meta, intraBonus: intraBonus,
                                             p1Mean: p1Mean, p2Mean: p2Mean, p1Pts: p1Pts, p2Pts: p2Pts))
                }

                var nextCands: [Candidate] = []
                for (stIdx, st) in beam.enumerated() {
                    let still1 = stillHeld(st.l1, tOvThr)
                    let still2 = stillHeld(st.l2, tOvThr)

                    var pHist1 = [Double](repeating: 0.0, count: kLen)
                    var lFirst1 = [Double](repeating: 0.0, count: kLen)
                    var pj1 = [Double](repeating: 0.0, count: kLen)
                    if st.l1.active {
                        for r in 0..<kLen {
                            let gi = group[r]
                            let (sP, found) = historyProb(gi, st.l1)
                            pHist1[r] = sP
                            if found {
                                lFirst1[r] = clampedLog(sP)
                            } else {
                                let nv = nvLps[gi]
                                lFirst1[r] = -1.0 + 0.15 * (nv > -4.0 ? nv : -4.0)
                            }
                            pj1[r] = -pitchJump(gPitches[r], st.l1.pitchEMA)
                        }
                    }

                    var pHist2 = [Double](repeating: 0.0, count: kLen)
                    var lFirst2 = [Double](repeating: 0.0, count: kLen)
                    var pj2 = [Double](repeating: 0.0, count: kLen)
                    if st.l2.active {
                        for r in 0..<kLen {
                            let gi = group[r]
                            let (sP, found) = historyProb(gi, st.l2)
                            pHist2[r] = sP
                            if found {
                                lFirst2[r] = clampedLog(sP)
                            } else {
                                let nv = nvLps[gi]
                                lFirst2[r] = -1.2 + 0.15 * (nv > -4.0 ? nv : -4.0)
                            }
                            pj2[r] = -pitchJump(gPitches[r], st.l2.pitchEMA)
                        }
                    } else {
                        for r in 0..<kLen {
                            let nv = nvLps[group[r]]
                            lFirst2[r] = 0.25 * (nv > -6.0 ? nv : -6.0)
                        }
                    }

                    let l2Idle = st.l2.active && (tOn - st.l2.lastOnQ) > 4.0

                    for (ci, c) in candInfo.enumerated() {
                        if !st.l1.active && !st.l2.active {
                            if c.g1.isEmpty { continue }
                            if !c.g2.isEmpty && c.p2Mean > c.p1Mean { continue }
                        }

                        var sc = st.score + c.intraBonus
                        if !c.g1.isEmpty {
                            if still1.contains(where: { !c.p1Pts.contains($0.pitch) }) { sc -= overlapPenW }
                            if !st.l1.active {
                                for m in c.g1Meta where m.isMate { sc += clampedLog(m.pIntra) }
                            } else {
                                for m in c.g1Meta {
                                    if m.isMate {
                                        sc += clampedLog(m.pIntra + pHist1[m.r]) + pj1[m.r]
                                    } else {
                                        sc += lFirst1[m.r] + pj1[m.r]
                                    }
                                }
                            }
                        }

                        if !c.g2.isEmpty {
                            if still2.contains(where: { !c.p2Pts.contains($0.pitch) }) { sc -= overlapPenW }
                            if !st.l2.active {
                                sc -= openL2Pen
                                for m in c.g2Meta {
                                    if m.isMate {
                                        sc += clampedLog(m.pIntra)
                                    } else {
                                        sc += lFirst2[m.r]
                                    }
                                }
                            } else {
                                if l2Idle {
                                    sc -= l2IdlePen
                                } else if c.g1.isEmpty && still1.isEmpty && still2.isEmpty {
                                    sc -= l2HomophonyPen
                                }
                                for m in c.g2Meta {
                                    if m.isMate {
                                        sc += clampedLog(m.pIntra + pHist2[m.r]) + pj2[m.r]
                                    } else {
                                        sc += lFirst2[m.r] + pj2[m.r]
                                    }
                                }
                            }
                        }

                        if st.l1.active && st.l2.active {
                            if !c.g1.isEmpty && c.g2.isEmpty && c.p1Mean < st.l2.pitchEMA - 2.0 {
                                sc -= 0.15
                            } else if !c.g2.isEmpty && c.g1.isEmpty && c.p2Mean > st.l1.pitchEMA + 2.0 {
                                sc -= 0.15
                            }
                        }
                        nextCands.append(Candidate(score: sc, state: stIdx, pick: ci, still1: still1, still2: still2))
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
                    let (l1, g1Gi) = advance(st.l1, info.g1, info.p1Pts, info.p1Mean, c.still1)
                    let (l2, g2Gi) = advance(st.l2, info.g2, info.p2Pts, info.p2Mean, c.still2)
                    let lg1S = (l1.lastGroup.last.map { $0 >= giLb } ?? false) ? l1.lastGroup : []
                    let lg2S = (l2.lastGroup.last.map { $0 >= giLb } ?? false) ? l2.lastGroup : []
                    let sig = Signature(a1: l1.active, a2: l2.active, lg1: lg1S, lg2: lg2S,
                                        end1: l1.held.isEmpty ? -1 : Int(l1.endQ * 8.0),
                                        end2: l2.held.isEmpty ? -1 : Int(l2.endQ * 8.0))
                    if seenSigs.contains(sig) { continue }
                    seenSigs.insert(sig)
                    history.append((st.back, g1Gi, g2Gi))
                    newBeam.append(BeamState(score: c.score, l1: l1, l2: l2, back: history.count - 1))
                    if newBeam.count >= bw { break }
                }
                beam = newBeam
            }

            // Backtrack the best path.
            var ptr = beam[0].back
            while ptr >= 0 {
                let h = history[ptr]
                for gi in h.g1 { qnotes[gi].voice = 1 }
                for gi in h.g2 { qnotes[gi].voice = 2 }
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
