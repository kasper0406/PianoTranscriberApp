//
//  ScoreDynamics.swift
//  PianoTranscriber
//
//  Port of midi-to-score v0.4.3 `scorer/dynamics.py`: phrase-level dynamic marks (pp...ff) from a
//  dwell-constrained Viterbi over melody-weighted bar loudness, and crescendo/diminuendo hairpins
//  over smooth multi-beat velocity ramps. Every float operation follows the Python/numpy order.
//

import Foundation

enum ScoreDynamics {
    static let markings = ["pp", "p", "mp", "mf", "f", "ff"]
    private static let absVelBounds: [Double] = [36.0, 50.0, 64.0, 78.0, 92.0]
    private static let dpq = MusicXMLWriter.divisionsPerQuarter

    struct DynamicEvent: Sendable, Equatable {
        var measure: Int
        var onsetDiv: Int
        var staff: Int
        var marking: String
    }

    struct WedgeEvent: Sendable, Equatable {
        var startMeasure: Int
        var startDiv: Int
        var endMeasure: Int
        var endDiv: Int
        /// "crescendo" or "diminuendo".
        var kind: String
    }

    private struct BeatSlot {
        var measure: Int
        var relStart: Int
        var relEnd: Int
        var gStart: Int
        var gEnd: Int
        var vel: Double
        var melVel: Double
        var hasAttack: Bool
        var firstAttackRel: Int
    }

    private struct PreparedNote {
        var onD: Int
        var endD: Int
        var pitch: Int
        var vel: Double
        var staff: Int
        var voice: Int
        var noteID: String
    }

    /// (onset div, blend velocity, melody velocity, weighted velocity, has right hand).
    private typealias OnsetSummary = (on: Int, blend: Double, mel: Double, weighted: Double, hasRH: Bool)

    typealias Layout = MusicXMLWriter.MeasureLayout

    @inline(__always) private static func cleanFloat(_ v: Double) -> Double { v == 0 ? 0 : v }

    /// Python `min(a, b)`: `a` unless `b` is strictly smaller.
    @inline(__always) private static func pyMin(_ a: Double, _ b: Double) -> Double { b < a ? b : a }

    private static func linearCorr(_ xs: [Double], _ ys: [Double]) -> Double {
        if xs.count < 2 || ys.count < 2 { return 0 }
        let mx = numpyMean(xs), my = numpyMean(ys)
        let dx = xs.map { $0 - mx }, dy = ys.map { $0 - my }
        let sxx = numpyPairwiseSum(zip(dx, dx).map { $0 * $1 })
        let syy = numpyPairwiseSum(zip(dy, dy).map { $0 * $1 })
        let denom = (sxx * syy).squareRoot()
        if denom <= 1e-9 { return 0 }
        return numpyPairwiseSum(zip(dx, dy).map { $0 * $1 }) / denom
    }

    private static func diff(_ v: [Double]) -> [Double] {
        v.count < 2 ? [] : (0..<(v.count - 1)).map { v[$0 + 1] - v[$0] }
    }

    /// `_end_div_to_measure_rel`: an exclusive end division as (measure, offset in 1...length).
    static func endDivToMeasureRel(_ layout: Layout, _ gEnd: Int) -> (Int, Int) {
        let firstStart = layout.starts[layout.firstMeasure]!
        let clamped = max(firstStart + 1, min(layout.totalDivs, gEnd))
        let (m, rel) = layout.measureAndOffset(clamped - 1)
        return (m, rel + 1)
    }

    /// `bisect_left` on sorted ints.
    static func bisectLeft(_ a: [Int], _ x: Int) -> Int {
        var lo = 0, hi = a.count
        while lo < hi {
            let mid = (lo + hi) / 2
            if a[mid] < x { lo = mid + 1 } else { hi = mid }
        }
        return lo
    }

    /// `bisect_right` on sorted ints.
    static func bisectRight(_ a: [Int], _ x: Int) -> Int {
        var lo = 0, hi = a.count
        while lo < hi {
            let mid = (lo + hi) / 2
            if x < a[mid] { hi = mid } else { lo = mid + 1 }
        }
        return lo
    }

    private static func onsetSummaries(_ notes: [PreparedNote]) -> ([OnsetSummary], [PreparedNote]) {
        var order: [Int] = []
        var byOnset: [Int: [PreparedNote]] = [:]
        for n in notes {
            if byOnset[n.onD] == nil { order.append(n.onD) }
            byOnset[n.onD, default: []].append(n)
        }
        var out: [OnsetSummary] = []
        var rhAll: [PreparedNote] = []
        for onD in order.sorted() {
            let grp = byOnset[onD]!
            let rh = grp.filter { $0.staff == 1 }
            let lh = grp.filter { $0.staff == 2 }
            rhAll.append(contentsOf: rh)
            let maxAll = grp.map(\.pitch).max()!
            let minAll = grp.map(\.pitch).min()!
            let maxRH = rh.map(\.pitch).max()
            var wSum = 0.0, wvSum = 0.0
            for n in grp {
                var w: Double
                if n.staff == 1 && n.voice == 1 {
                    w = 2.0
                } else if n.staff == 1 {
                    w = 1.1
                } else if n.staff == 2 && n.voice == 1 {
                    w = rh.isEmpty ? 1.8 : 1.0
                } else {
                    w = 0.65
                }
                if n.pitch == maxAll {
                    w *= 2.0
                } else if let mr = maxRH, n.staff == 1, n.pitch == mr {
                    w *= 1.5
                } else if n.pitch == minAll {
                    w *= 1.1
                } else {
                    w *= 0.55
                }
                wSum += w
                wvSum += w * n.vel
            }
            let weighted = wvSum / pyMax(wSum, 1e-9)
            let mel: Double
            let hasRH: Bool
            if let mr = maxRH {
                let rhTop = numpyMean(rh.filter { $0.pitch == mr }.map(\.vel))
                if !lh.isEmpty {
                    let maxLH = lh.map(\.pitch).max()!
                    let lhTop = numpyMean(lh.filter { $0.pitch == maxLH }.map(\.vel))
                    mel = pyMax(rhTop, 0.90 * lhTop)
                } else {
                    mel = rhTop
                }
                hasRH = true
            } else {
                mel = numpyMean(lh.filter { $0.pitch == maxAll }.map(\.vel))
                hasRH = false
            }
            out.append((onD, cleanFloat(0.68 * mel + 0.32 * weighted), mel, weighted, hasRH))
        }
        return (out, rhAll)
    }

    private static func beatAndBarLoudness(_ notes: [PreparedNote], _ layout: Layout)
        -> (beats: [BeatSlot], barVel: [Int: Double], barHasAttack: [Int: Bool], barFirstRel: [Int: Int], onsets: [OnsetSummary]) {
        let (summaries, rhNotes) = onsetSummaries(notes)
        var onByTime: [Int: OnsetSummary] = [:]
        for s in summaries { onByTime[s.on] = s }
        let sortedOnsets = summaries.map(\.on)
        let rhSorted = rhNotes.sorted { a, b in
            if a.onD != b.onD { return a.onD < b.onD }
            if a.pitch != b.pitch { return a.pitch > b.pitch }
            if a.voice != b.voice { return a.voice < b.voice }
            return a.noteID < b.noteID
        }
        var beats: [BeatSlot] = []
        var barVel: [Int: Double] = [:]
        var barHas: [Int: Bool] = [:]
        var barFirst: [Int: Int] = [:]
        var rhIdx = 0
        var activeRH: [PreparedNote] = []

        for m in layout.firstMeasure...max(layout.firstMeasure, layout.lastMeasure) where m <= layout.lastMeasure {
            let mStart = layout.starts[m]!, mEnd = layout.ends[m]!
            let mLen = mEnd - mStart
            let bDivs = max(1, layout.beatDivs(for: m))
            if mLen <= 0 {
                barVel[m] = 0; barHas[m] = false; barFirst[m] = 0
                continue
            }
            var spans: [(Int, Int)] = []
            var pos = mStart
            while pos < mEnd {
                var nxt = min(mEnd, pos + bDivs)
                if mEnd - nxt < bDivs / 2 && nxt < mEnd { nxt = mEnd }
                spans.append((pos, nxt))
                pos = nxt
            }
            var beatVelsRH: [Double] = []
            var beatVelsAll: [Double] = []
            var melOnsets: [Double] = []
            var firstRel: Int?
            for (bStart, bEnd) in spans {
                while rhIdx < rhSorted.count && rhSorted[rhIdx].onD < bStart {
                    let c = rhSorted[rhIdx]
                    if c.endD > bStart { activeRH.append(c) }
                    rhIdx += 1
                }
                activeRH = activeRH.filter { $0.endD > bStart }
                let i0 = bisectLeft(sortedOnsets, bStart), i1 = bisectLeft(sortedOnsets, bEnd)
                let beatOnsets = (i0..<max(i0, i1)).map { onByTime[sortedOnsets[$0]]! }
                if beatOnsets.isEmpty {
                    beats.append(BeatSlot(measure: m, relStart: bStart - mStart, relEnd: bEnd - mStart, gStart: bStart, gEnd: bEnd,
                                          vel: 0, melVel: 0, hasAttack: false, firstAttackRel: bStart - mStart))
                    continue
                }
                if firstRel == nil { firstRel = beatOnsets[0].on - mStart }
                let rhOns = beatOnsets.filter(\.hasRH)
                for rec in beatOnsets where rec.hasRH { melOnsets.append(rec.mel) }
                let bVel: Double, bMel: Double
                if !rhOns.isEmpty {
                    let rhMean = numpyMean(rhOns.map(\.blend))
                    let rhMelMean = cleanFloat(numpyMean(rhOns.map(\.mel)))
                    let allMean = numpyMean(beatOnsets.map(\.blend))
                    bVel = cleanFloat(0.72 * rhMean + 0.28 * allMean)
                    bMel = rhMelMean
                    beatVelsRH.append(bVel)
                } else {
                    let allMean = numpyMean(beatOnsets.map(\.blend))
                    let bMid = MusicXMLWriter.floorDiv(bStart + bEnd, 2)
                    let held = activeRH.filter { $0.endD > bMid }
                    if !held.isEmpty {
                        var top = held[0]
                        for h in held.dropFirst() where (h.pitch, h.vel) > (top.pitch, top.vel) { top = h }
                        bVel = cleanFloat(0.55 * top.vel + 0.45 * allMean)
                        bMel = cleanFloat(top.vel)
                    } else {
                        bVel = cleanFloat(allMean)
                        bMel = bVel
                    }
                }
                beatVelsAll.append(bVel)
                beats.append(BeatSlot(measure: m, relStart: bStart - mStart, relEnd: bEnd - mStart, gStart: bStart, gEnd: bEnd,
                                      vel: bVel, melVel: bMel, hasAttack: true, firstAttackRel: beatOnsets[0].on - mStart))
            }
            if beatVelsAll.isEmpty {
                barVel[m] = 0; barHas[m] = false; barFirst[m] = 0
            } else {
                barHas[m] = true
                barFirst[m] = firstRel ?? 0
                let meanAll = numpyMean(beatVelsAll)
                if !melOnsets.isEmpty && !beatVelsRH.isEmpty {
                    barVel[m] = cleanFloat(0.55 * numpyMean(melOnsets) + 0.30 * numpyMean(beatVelsRH) + 0.15 * meanAll)
                } else {
                    barVel[m] = cleanFloat(meanAll)
                }
            }
        }
        return (beats, barVel, barHas, barFirst, summaries)
    }

    private static func calibrate(_ vels: [Double]) -> (centers: [Double], sigma: Double) {
        var bounds: [Double]
        if vels.count < 4 {
            bounds = absVelBounds
        } else {
            let qs = [10.0, 28.0, 50.0, 72.0, 90.0].map { BeatMetre.percentile(vels, $0) }
            let spread = qs[4] - qs[0]
            let wRel = 0.35 * pyMin(1.0, pyMax(0.0, (spread - 6.0) / 16.0))
            bounds = (0..<5).map { absVelBounds[$0] + numpyClip(wRel * (qs[$0] - absVelBounds[$0]), -5.0, 5.0) }
        }
        for i in 1..<bounds.count where bounds[i] < bounds[i - 1] + 5.0 { bounds[i] = bounds[i - 1] + 5.0 }
        let centers = [
            bounds[0] - 0.5 * (bounds[1] - bounds[0]),
            0.5 * (bounds[0] + bounds[1]),
            0.5 * (bounds[1] + bounds[2]),
            0.5 * (bounds[2] + bounds[3]),
            0.5 * (bounds[3] + bounds[4]),
            bounds[4] + 0.5 * (bounds[4] - bounds[3]),
        ]
        return (centers, pyMax(10.0, numpyMean(diff(bounds))))
    }

    private static func viterbiLevels(_ sounding: [Int], _ barVel: [Int: Double], _ layout: Layout, _ centers: [Double],
                                      _ sigma: Double, minDwell: Int, switchCost: Double, subitoCost: Double) -> [Int] {
        let nS = sounding.count
        if nS == 0 { return [] }
        let nL = markings.count
        let cap = max(1, minDwell)
        let nomLen1 = max(1, layout.starts[1] != nil ? layout.length(1) : layout.length(sounding[0]))
        let satCap = pyMin(2.1, 0.80 * pyMin(switchCost, subitoCost))
        func emit(_ v: Double, _ lvl: Int, _ w: Double) -> Double {
            let c = centers[lvl]
            if lvl == 0 && v <= c { return 0 }
            if lvl == nL - 1 && v >= c { return 0 }
            let z = abs(v - c) / sigma
            return w * (pyMin(z * z, satCap) + 0.015 * pyMin(z, 12.0))
        }
        func weight(_ m: Int) -> Double { m == 0 ? pyMin(1.0, Double(layout.length(m)) / Double(nomLen1)) : 1.0 }
        let size = nS * nL * cap
        var dp = [Double](repeating: 1e18, count: size)
        var backD = [Int32](repeating: -1, count: size)
        var backK = [Int32](repeating: -1, count: size)
        @inline(__always) func ix(_ t: Int, _ d: Int, _ k: Int) -> Int { (t * nL + d) * cap + k }
        let w0 = weight(sounding[0])
        let v0 = barVel[sounding[0]]!
        for d in 0..<nL { dp[ix(0, d, 0)] = emit(v0, d, w0) }
        let eps = 1e-11
        for t in 1..<max(1, nS) {
            let mt = sounding[t]
            let wt = weight(mt)
            let vt = barVel[mt]!
            let em = (0..<nL).map { emit(vt, $0, wt) }
            for nd in 0..<nL {
                for pk in 0..<cap {
                    let nk = min(cap - 1, pk + 1)
                    let cand = dp[ix(t - 1, nd, pk)] + em[nd]
                    if cand < dp[ix(t, nd, nk)] - eps {
                        dp[ix(t, nd, nk)] = cand
                        backD[ix(t, nd, nk)] = Int32(nd)
                        backK[ix(t, nd, nk)] = Int32(pk)
                    }
                }
                for pd in 0..<nL {
                    if pd == nd || em[nd] >= em[pd] - eps { continue }
                    let dl = abs(nd - pd)
                    var pen = dl == 1 ? switchCost : subitoCost + 0.40 * Double(dl - 2)
                    let minPK: Int
                    if t == 1 && dl >= 2 {
                        minPK = 0
                        pen *= 0.42
                    } else {
                        minPK = cap - 1
                    }
                    for pk in minPK..<cap {
                        let cand = dp[ix(t - 1, pd, pk)] + pen + em[nd]
                        if cand < dp[ix(t, nd, 0)] - eps {
                            dp[ix(t, nd, 0)] = cand
                            backD[ix(t, nd, 0)] = Int32(pd)
                            backK[ix(t, nd, 0)] = Int32(pk)
                        }
                    }
                }
            }
        }
        var bestVal = 1e18, bestD = 0, bestK = 0
        let minFinalK = nS >= cap ? cap - 1 : 0
        for d in 0..<nL {
            for k in minFinalK..<cap where dp[ix(nS - 1, d, k)] < bestVal - eps {
                bestVal = dp[ix(nS - 1, d, k)]
                bestD = d
                bestK = k
            }
        }
        var levels = [Int](repeating: 0, count: nS)
        var cd = bestD, ck = bestK
        for t in stride(from: nS - 1, through: 0, by: -1) {
            levels[t] = cd
            if t > 0 {
                let i = ix(t, cd, ck)
                cd = Int(backD[i])
                ck = Int(backK[i])
            }
        }
        return levels
    }

    static func crossesAnyBoundary(_ s: Int, _ e: Int, _ boundaries: [Int]) -> Bool {
        boundaries.contains { s < $0 && $0 < e }
    }

    private static func silenceIntervals(_ notes: [PreparedNote], _ totalStart: Int, _ totalDivs: Int) -> ([(Int, Int)], [Int]) {
        var merged: [(Int, Int)] = []
        for n in notes {
            let a = max(totalStart, n.onD), b = min(totalDivs, n.endD)
            if b <= a { continue }
            if let last = merged.last, a <= last.1 {
                if b > last.1 { merged[merged.count - 1] = (last.0, b) }
            } else {
                merged.append((a, b))
            }
        }
        var sil: [(Int, Int)] = []
        var pos = totalStart
        for (a, b) in merged {
            if a > pos { sil.append((pos, a)) }
            if b > pos { pos = b }
        }
        if pos < totalDivs { sil.append((pos, totalDivs)) }
        return (sil, sil.map(\.0))
    }

    /// `_span_beats`: the length of `[a, b)` in beats of each measure it crosses.
    static func spanBeats(_ a: Int, _ b: Int, _ layout: Layout) -> Double {
        if b <= a { return 0 }
        var mCur = layout.measureAndOffset(a).measure
        var pos = a
        var acc = 0.0
        while pos < b && mCur <= layout.lastMeasure {
            let segE = min(b, layout.ends[mCur]!)
            if segE > pos {
                acc += Double(segE - pos) / Double(max(1, layout.beatDivs(for: mCur)))
                pos = segE
            }
            mCur += 1
        }
        return acc
    }

    private static func firstFullBeatSilence(_ gs: Int, _ ge: Int, _ sil: [(Int, Int)], _ silStarts: [Int],
                                             _ layout: Layout) -> (Int, Int)? {
        if sil.isEmpty || ge <= gs { return nil }
        var idx = max(0, bisectRight(silStarts, gs) - 1)
        while idx < sil.count {
            let (sa, sb) = sil[idx]
            if sa >= ge { break }
            if sb > gs {
                let oa = max(gs, sa), ob = min(ge, sb)
                if spanBeats(oa, ob, layout) >= 1.0 - 1e-9 { return (oa, ob) }
            }
            idx += 1
        }
        return nil
    }

    private static func trimFlatLeadingBeats(_ gs: Int, _ ge: Int, _ kind: String, _ sounding: [BeatSlot], _ layout: Layout,
                                             _ blocked: [Int], minKeep: Int) -> (Int, Int) {
        if ge - gs < 10 * dpq { return (gs, ge) }
        let sub = sounding.filter { $0.gEnd > gs && $0.gStart < ge }
        if sub.count <= minKeep { return (gs, ge) }
        let dir = kind == "crescendo" ? 1.0 : -1.0
        let vels = sub.map(\.vel), mels = sub.map(\.melVel)
        let xs = sub.map { 0.5 * Double($0.gStart + $0.gEnd) }
        let totalMel = dir * (mels[mels.count - 1] - mels[0])
        let nSteps = max(1, sub.count - 1)
        let maxK = min(sub.count - minKeep, sub.count / 2)
        var best = gs
        if maxK >= 1 {
            for k in 1...maxK {
                let dMel = dir * (mels[k] - mels[0])
                let melFlat = dMel <= 2.5
                    || (totalMel >= 12.0 && dMel <= 0.30 * totalMel && (dMel / totalMel) <= 0.70 * (Double(k) / Double(nSteps)))
                let velFirstFlat = k == 1 && dir * (vels[1] - vels[0]) < 1.0
                if !(melFlat || velFirstFlat) { continue }
                let remGs = layout.starts[sub[k].measure]! + sub[k].firstAttackRel
                if ge - remGs < 48 { continue }
                if crossesAnyBoundary(remGs, ge, blocked) { continue }
                if dir * (vels[vels.count - 1] - vels[k]) < 9.0 { continue }
                if dir * linearCorr(Array(xs[k...]), Array(vels[k...])) < 0.72 { continue }
                if diff(Array(vels[k...])).filter({ dir * $0 >= 1.0 }).count < 2 { continue }
                best = remGs
            }
        }
        return (best, ge)
    }

    private static func onsetsShowStepCliff(_ gs: Int, _ ge: Int, _ dir: Double, _ summaries: [OnsetSummary],
                                            _ times: [Int]) -> Bool {
        let i0 = bisectLeft(times, gs), i1 = bisectLeft(times, ge)
        let win = i1 > i0 ? Array(summaries[i0..<i1]) : []
        if win.count < 3 { return true }
        let rh = win.filter(\.hasRH).map(\.blend)
        let all = win.map(\.blend)
        let pts = rh.count >= 3 && dir * (rh[rh.count - 1] - rh[0]) >= 6.0 ? rh : all
        if pts.count < 3 { return true }
        let total = dir * (pts[pts.count - 1] - pts[0])
        if total <= 1e-6 { return true }
        let d = diff(pts).map { dir * $0 }
        if d.max()! > 0.68 * total { return true }
        if d.filter({ $0 >= 1.5 }).count < 2 { return true }
        return false
    }

    /// (measure, onset div, global onset, level, index among sounding bars).
    private typealias DynPoint = (m: Int, on: Int, g: Int, lvl: Int, idx: Int)

    private static func transitionWedges(_ points: [DynPoint], _ beats: [BeatSlot], _ layout: Layout, _ blocked: [Int],
                                         _ summaries: [OnsetSummary], _ times: [Int], _ sil: [(Int, Int)],
                                         _ silStarts: [Int]) -> [(Int, Int, String)] {
        let minBeats = 3
        let minWithin = 8.0
        if points.count < 2 || beats.isEmpty { return [] }
        let sounding = beats.filter(\.hasAttack)
        if sounding.count < minBeats { return [] }
        let soundingMeasures = Set(sounding.map(\.measure))
        var out: [(Int, Int, String)] = []
        var lastGEnd = -1
        for idx in 1..<points.count {
            let prev = points[idx - 1], cur = points[idx]
            if cur.lvl == prev.lvl { continue }
            let dir = cur.lvl > prev.lvl ? 1.0 : -1.0
            let kind = dir > 0 ? "crescendo" : "diminuendo"
            var lower = max(prev.g, lastGEnd)
            for b in blocked where b <= cur.g && b > lower { lower = b }
            var cand = sounding.filter { $0.gStart >= lower && $0.gEnd <= cur.g }
            if cand.isEmpty { continue }
            if cand.count > 16 { cand = Array(cand.suffix(16)) }
            if cand.count < minBeats { continue }
            let after = sounding.first { $0.gEnd > cur.g }
            let targetVel = after?.vel ?? cand[cand.count - 1].vel
            let landingG = after.map { layout.starts[$0.measure]! + $0.firstAttackRel } ?? cur.g
            var bestScore = -1.0
            var bestSpan: (Int, Int)?
            for s in 0...(cand.count - minBeats) {
                let sub = Array(cand[s...])
                let vels = sub.map(\.vel)
                let within = dir * (vels[vels.count - 1] - vels[0])
                let total = dir * (targetVel - vels[0])
                if within < minWithin || total < minWithin + 2.0 { continue }
                let d = diff(vels).map { dir * $0 }
                if d.min()! < -4.5 { continue }
                let mono = Double(d.filter { $0 >= -1.0 }.count) / Double(d.count)
                if mono < 0.65 { continue }
                if d.filter({ $0 >= 1.5 }).count < 2 || d.max()! > 0.65 * within { continue }
                if dir * (vels[1] - vels[0]) < 1.0 && dir * (vels[2] - vels[0]) < 2.0 { continue }
                let xs = sub.map { 0.5 * Double($0.gStart + $0.gEnd) }
                let corr = dir * linearCorr(xs, vels)
                if corr < 0.72 { continue }
                let mS = sub[0].measure
                let gs = layout.starts[mS]! + sub[0].firstAttackRel
                var ge = cur.g
                if ge - gs < 24 { continue }
                if crossesAnyBoundary(gs, ge, blocked) { continue }
                var maxGap = 0
                for k in 0..<(sub.count - 1) { maxGap = max(maxGap, sub[k + 1].gStart - sub[k].gEnd) }
                let tailGap = max(0, ge - sub[sub.count - 1].gEnd)
                let landingGap = max(0, landingG - sub[sub.count - 1].gEnd)
                if maxGap > 96 || tailGap > 48 || landingGap > 72 { continue }
                if (mS..<max(mS, cur.m)).contains(where: { !soundingMeasures.contains($0) }) { continue }
                if let (silStart, _) = firstFullBeatSilence(gs, ge, sil, silStarts, layout) {
                    if silStart < sub[sub.count - 1].gStart { continue }
                    ge = silStart
                    if ge - gs < 24 { continue }
                }
                if onsetsShowStepCliff(gs, ge, dir, summaries, times) { continue }
                let score = corr * within * Double(sub.count).squareRoot()
                if score > bestScore + 1e-9 {
                    bestScore = score
                    bestSpan = (gs, ge)
                }
            }
            if let span = bestSpan {
                let (gs, ge) = trimFlatLeadingBeats(span.0, span.1, kind, sounding, layout, blocked, minKeep: minBeats)
                out.append((gs, ge, kind))
                lastGEnd = ge
            }
        }
        return out
    }

    private static func standaloneWedges(_ existing: [(Int, Int, String)], _ points: [DynPoint], _ beats: [BeatSlot],
                                         _ layout: Layout, _ blocked: [Int], _ summaries: [OnsetSummary], _ times: [Int],
                                         _ sil: [(Int, Int)], _ silStarts: [Int]) -> [(Int, Int, String)] {
        let minBeats = 5
        let minDelta = 15.0
        let sounding = beats.filter(\.hasAttack)
        if sounding.count < minBeats { return [] }
        let soundingMeasures = Set(sounding.map(\.measure))
        let dynGs = points.map(\.g)
        var cands: [(score: Double, gs: Int, ge: Int, kind: String)] = []
        let nSB = sounding.count
        for i in 0..<nSB {
            let upper = min(14, nSB - i + 1)
            if upper <= minBeats { continue }
            for length in minBeats..<upper {
                let sub = Array(sounding[i..<(i + length)])
                let gs = layout.starts[sub[0].measure]! + sub[0].firstAttackRel
                let ge = sub[sub.count - 1].gEnd
                if ge - gs < 48 { continue }
                if sub[sub.count - 1].measure - sub[0].measure < 1 { continue }
                if crossesAnyBoundary(gs, ge, blocked) { continue }
                if dynGs.contains(where: { gs < $0 && $0 < ge }) { continue }
                if existing.contains(where: { !(ge <= $0.0 || gs >= $0.1) }) { continue }
                var maxGap = 0
                for k in 0..<(sub.count - 1) { maxGap = max(maxGap, sub[k + 1].gStart - sub[k].gEnd) }
                if maxGap > 96 { continue }
                if (sub[0].measure...sub[sub.count - 1].measure).contains(where: { !soundingMeasures.contains($0) }) { continue }
                if firstFullBeatSilence(gs, ge, sil, silStarts, layout) != nil { continue }
                let vels = sub.map(\.vel)
                let net = vels[vels.count - 1] - vels[0]
                if abs(net) < minDelta { continue }
                let dir = net > 0 ? 1.0 : -1.0
                let kind = dir > 0 ? "crescendo" : "diminuendo"
                let d = diff(vels).map { dir * $0 }
                if d.min()! < -3.0 { continue }
                if Double(d.filter { $0 >= -0.5 }.count) / Double(d.count) < 0.78 { continue }
                if d.filter({ $0 >= 1.5 }).count < 3 || d.max()! > 0.60 * abs(net) { continue }
                let n = vels.count
                if (dir * (vels[1] - vels[0]) < 1.0 && dir * (vels[2] - vels[0]) < 2.0)
                    || (dir * (vels[n - 1] - vels[n - 2]) < 1.0 && dir * (vels[n - 1] - vels[n - 3]) < 2.0) { continue }
                let xs = sub.map { 0.5 * Double($0.gStart + $0.gEnd) }
                let corr = dir * linearCorr(xs, vels)
                if corr < 0.86 { continue }
                if onsetsShowStepCliff(gs, ge, dir, summaries, times) { continue }
                cands.append((corr * abs(net) * Double(length).squareRoot(), gs, ge, kind))
            }
        }
        if cands.isEmpty { return [] }
        let keyed = cands.map { (k: -pyRoundDigits($0.score, 6), c: $0) }
        let sorted = keyed.enumerated().sorted { a, b in
            let x = a.element, y = b.element
            if x.k != y.k { return x.k < y.k }
            if x.c.gs != y.c.gs { return x.c.gs < y.c.gs }
            if x.c.ge != y.c.ge { return x.c.ge < y.c.ge }
            if x.c.kind != y.c.kind { return x.c.kind < y.c.kind }
            return a.offset < b.offset
        }.map(\.element.c)
        var chosen = existing
        var added: [(Int, Int, String)] = []
        for c in sorted {
            var conflict = false
            for (cs, ce, ck) in chosen {
                let pad = ck == c.kind ? 24 : 0
                if !(c.ge + pad <= cs || c.gs >= ce + pad) {
                    conflict = true
                    break
                }
            }
            if conflict { continue }
            let (gs, ge) = trimFlatLeadingBeats(c.gs, c.ge, c.kind, sounding, layout, blocked, minKeep: minBeats)
            chosen.append((gs, ge, c.kind))
            added.append((gs, ge, c.kind))
        }
        return added
    }

    private static func snapAbruptStepOnset(m: Int, defaultG: Int, prevG: Int, prevM: Int, nextM: Int?, prevLvl: Int,
                                            lvl: Int, centers: [Double], summaries: [OnsetSummary], times: [Int],
                                            barHas: [Int: Bool], blocked: [Int], layout: Layout) -> Int {
        let firstM = layout.firstMeasure, lastM = layout.lastMeasure
        let mStart = layout.starts[m]!, mEnd = layout.ends[m]!
        let bBefore = blocked.filter { $0 <= mStart }.max() ?? layout.starts[firstM]!
        let bAfter = blocked.filter { $0 >= mEnd }.min() ?? layout.totalDivs
        let nextBound = nextM.map { layout.starts[$0]! } ?? layout.totalDivs
        let canSearchPrev = m - 1 >= firstM && (barHas[m - 1] ?? false) && bBefore < mStart
        var targetStart = canSearchPrev ? layout.starts[m - 1]! : mStart
        targetStart = max(targetStart, bBefore, prevG + 1)
        let targetEnd = min(mEnd, bAfter, nextBound)
        if targetEnd <= targetStart { return defaultG }

        var ctxStartM = canSearchPrev ? m - 1 : m
        let minCtxM = max(firstM, m - 3, prevM)
        while ctxStartM > minCtxM && (barHas[ctxStartM - 1] ?? false) {
            let ps = layout.starts[ctxStartM]!
            if ps <= bBefore || ps <= prevG { break }
            ctxStartM -= 1
        }
        var ctxEndM = m
        let maxCtxM = min(lastM, nextM.map { $0 - 1 } ?? lastM, m + 3)
        while ctxEndM < maxCtxM && (barHas[ctxEndM + 1] ?? false) {
            let ns = layout.starts[ctxEndM + 1]!
            if ns >= bAfter || ns >= nextBound { break }
            ctxEndM += 1
        }
        let ctxStart = max(layout.starts[ctxStartM]!, bBefore, prevG)
        let ctxEnd = min(layout.ends[ctxEndM]!, bAfter, nextBound)
        if ctxEnd <= ctxStart { return defaultG }
        let i0 = bisectLeft(times, ctxStart), i1 = bisectLeft(times, ctxEnd)
        let win = i1 > i0 ? Array(summaries[i0..<i1]) : []
        if win.count < 3 { return defaultG }
        let rhWin = win.filter(\.hasRH)
        let seq = rhWin.count >= 3 && Double(rhWin.count) >= 0.35 * Double(win.count) ? rhWin : win
        if seq.count < 3 { return defaultG }
        let dir = lvl > prevLvl ? 1.0 : -1.0
        let cPrev = centers[prevLvl], cNew = centers[lvl]
        let vs = seq.map(\.blend)
        // `sum()` of numpy float64 scalars adds left to right; each scalar `** 2` is libm's `pow`.
        var mseDefault = 0.0
        for (k, rec) in seq.enumerated() {
            mseDefault += pySquare(vs[k] - (rec.on < defaultG ? cPrev : cNew))
        }
        var bestSplit = -1
        var bestKey: (Double, Int, Int)?
        for sp in 1..<seq.count {
            let candG = seq[sp].on
            if !(targetStart <= candG && candG < targetEnd) { continue }
            if sp < 2 && seq.count - sp < 2 { continue }
            if crossesAnyBoundary(min(candG, defaultG), max(candG, defaultG), blocked) { continue }
            let pre = numpyPairwiseSum(vs[..<sp].map { ($0 - cPrev) * ($0 - cPrev) })
            let post = numpyPairwiseSum(vs[sp...].map { ($0 - cNew) * ($0 - cNew) })
            let key = (pyRoundDigits(pre + post, 9), abs(candG - defaultG), candG)
            if bestKey == nil || key < bestKey! {
                bestKey = key
                bestSplit = sp
            }
        }
        guard bestSplit >= 1, let best = bestKey else { return defaultG }
        let candG = best.2
        if candG == defaultG { return defaultG }
        let preMed = numpyMedian(Array(vs[..<bestSplit]))
        let postMed = numpyMedian(Array(vs[bestSplit...]))
        let totalStep = dir * (postMed - preMed)
        if totalStep < pyMax(12.0, 0.45 * abs(cNew - cPrev)) { return defaultG }
        if abs(preMed - cPrev) >= abs(preMed - cNew) { return defaultG }
        if abs(postMed - cNew) >= abs(postMed - cPrev) { return defaultG }
        let localJump = dir * (vs[bestSplit] - vs[bestSplit - 1])
        if localJump < pyMax(12.0, 0.55 * totalStep) { return defaultG }
        if best.0 >= mseDefault - 0.5 * pySquare(totalStep) { return defaultG }
        return candG
    }

    /// `estimate_dynamics_and_wedges(qnotes, layout)` with the upstream defaults.
    static func estimate(_ qnotes: [QuantizedNote], layout: Layout, blockedBoundaryDivs: [Int] = [],
                         minDwellBars: Int = 2, switchCost: Double = 2.4,
                         subitoCost: Double = 2.8) -> ([DynamicEvent], [WedgeEvent]) {
        let firstM = layout.firstMeasure, lastM = layout.lastMeasure
        if qnotes.isEmpty || lastM < firstM { return ([], []) }
        let totalStart = layout.starts[firstM]!
        let totalDivs = layout.totalDivs
        if totalDivs <= totalStart { return ([], []) }
        var prep: [PreparedNote] = []
        for n in qnotes where !n.isGrace {
            let onD = max(totalStart, min(totalDivs - 1, MusicXMLWriter.divs(n.onsetQuarter)))
            let durD = max(1, MusicXMLWriter.divs(n.durationQuarter))
            prep.append(PreparedNote(onD: onD, endD: min(totalDivs, onD + durD), pitch: n.pitch,
                                     vel: Double(max(1, min(127, n.velocity))), staff: n.staff == 1 || n.staff == 2 ? n.staff : 1,
                                     voice: max(1, n.voice), noteID: n.id))
        }
        if prep.isEmpty { return ([], []) }
        prep.sort { a, b in
            if a.onD != b.onD { return a.onD < b.onD }
            if a.pitch != b.pitch { return a.pitch < b.pitch }
            if a.staff != b.staff { return a.staff < b.staff }
            if a.voice != b.voice { return a.voice < b.voice }
            return a.noteID < b.noteID
        }
        let loud = beatAndBarLoudness(prep, layout)
        let times = loud.onsets.map(\.on)
        let sounding = (firstM...lastM).filter { loud.barHasAttack[$0] ?? false }
        if sounding.isEmpty { return ([], []) }
        let (centers, sigma) = calibrate(sounding.map { loud.barVel[$0]! })
        let levels = viterbiLevels(sounding, loud.barVel, layout, centers, sigma, minDwell: minDwellBars,
                                   switchCost: switchCost, subitoCost: subitoCost)
        let blocked = Set(blockedBoundaryDivs.filter { totalStart < $0 && $0 < totalDivs }).sorted()

        var raw: [(idx: Int, m: Int, g: Int, lvl: Int)] = []
        var prevRaw: Int?
        for (i, m) in sounding.enumerated() {
            let lvl = levels[i]
            if prevRaw == nil || lvl != prevRaw! {
                let mLen = layout.length(m)
                let onRel = max(0, min(max(0, mLen - 1), loud.barFirstRel[m]!))
                raw.append((i, m, layout.starts[m]! + onRel, lvl))
                prevRaw = lvl
            }
        }
        var events: [DynamicEvent] = []
        var points: [DynPoint] = []
        var prevG = totalStart - 1
        var prevEvM = firstM
        for (ti, r) in raw.enumerated() {
            var g = r.g
            if ti > 0 {
                g = snapAbruptStepOnset(m: r.m, defaultG: g, prevG: prevG, prevM: prevEvM,
                                        nextM: ti + 1 < raw.count ? raw[ti + 1].m : nil, prevLvl: raw[ti - 1].lvl,
                                        lvl: r.lvl, centers: centers, summaries: loud.onsets, times: times,
                                        barHas: loud.barHasAttack, blocked: blocked, layout: layout)
            }
            let (mEv, onRel) = layout.measureAndOffset(g)
            events.append(DynamicEvent(measure: mEv, onsetDiv: onRel, staff: 1, marking: markings[r.lvl]))
            points.append((mEv, onRel, g, r.lvl, r.idx))
            prevG = g
            prevEvM = mEv
        }
        let (sil, silStarts) = silenceIntervals(prep, totalStart, totalDivs)
        let trans = transitionWedges(points, loud.beats, layout, blocked, loud.onsets, times, sil, silStarts)
        let extra = standaloneWedges(trans, points, loud.beats, layout, blocked, loud.onsets, times, sil, silStarts)
        let allRaw = (trans + extra).enumerated().sorted { a, b in
            let x = a.element, y = b.element
            if x.0 != y.0 { return x.0 < y.0 }
            if x.1 != y.1 { return x.1 < y.1 }
            if x.2 != y.2 { return x.2 < y.2 }
            return a.offset < b.offset
        }.map(\.element)
        var wedges: [WedgeEvent] = []
        var lastEnd: (Int, Int)?
        for (gs, ge, kind) in allRaw {
            if ge <= gs { continue }
            if crossesAnyBoundary(gs, ge, blocked) { continue }
            let (sm, sRel) = layout.measureAndOffset(gs)
            let (em, eRel) = endDivToMeasureRel(layout, ge)
            if (em, eRel) <= (sm, sRel) { continue }
            if let le = lastEnd, (sm, sRel) < le { continue }
            wedges.append(WedgeEvent(startMeasure: sm, startDiv: sRel, endMeasure: em, endDiv: eRel, kind: kind))
            lastEnd = (em, eRel)
        }
        return (events, wedges)
    }
}

/// Port of midi-to-score v0.4.3 `scorer/ottava.py`: `8va` brackets over high treble passages and
/// `8vb` brackets over low bass passages, from a two-state Viterbi over ledger-line costs of
/// crossing-free intervals. The sounding pitches never change; the writer prints them an octave
/// lower (8va) or higher (8vb) inside a bracket.
enum ScoreOttava {
    struct Span: Sendable, Equatable {
        var staff: Int
        var startMeasure: Int
        var startDiv: Int
        var endMeasure: Int
        var endDiv: Int
        /// "down" (8va, treble) or "up" (8vb, bass).
        var shiftType: String
        var size: Int = 8
    }

    typealias Layout = MusicXMLWriter.MeasureLayout
    typealias Clef = MusicXMLWriter.Clef

    private static let stepToDiatonic: [String: Int] = ["C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6]
    private static let stepToPC: [String: Int] = ["C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11]
    private static let pcDefaultStep = ["C", "C", "D", "E", "E", "F", "F", "G", "A", "A", "B", "B"]

    private struct StaffNote { var on: Int; var end: Int; var pitch: Int; var diatonic: Int }
    private struct StaffGrace { var on: Int; var pitch: Int; var diatonic: Int }
    private struct Cell {
        var a: Int, b: Int
        var clef: Clef
        var durBeats: Double
        var isSilent: Bool
        var costNorm: Double
        var costOtt: Double
        var hardCutBefore: Bool
    }

    /// `_resolve_diatonic`: the written diatonic step (C4 = 28) of a note's spelling, or of its
    /// default spelling when the spelling does not match the pitch.
    static func diatonic(_ n: QuantizedNote) -> Int {
        let p = n.pitch
        if let pc = stepToPC[n.step], (-2...2).contains(n.alter), 12 * (n.octave + 1) + pc + n.alter == p {
            return n.octave * 7 + stepToDiatonic[n.step]!
        }
        let defOct = MusicXMLWriter.floorDiv(p, 12) - 1
        return defOct * 7 + stepToDiatonic[pcDefaultStep[MusicXMLWriter.floorMod(p, 12)]]!
    }

    private static func ledgerLines(_ d: Int, _ clef: Clef) -> Int {
        let (bottom, top) = clef.lineBounds
        if d > top { return MusicXMLWriter.floorDiv(d - top, 2) }
        if d < bottom { return MusicXMLWriter.floorDiv(bottom - d, 2) }
        return 0
    }

    private static func decodeRuns(_ cells: [Cell], switchCost: Double) -> [(Int, Int)] {
        let n = cells.count
        if n == 0 { return [] }
        let half = 0.5 * pyMax(0.0, switchCost)
        let inf = 1e18
        var dp0 = [Double](repeating: 0, count: n), dp1 = dp0
        var back0 = [Int](repeating: 0, count: n), back1 = back0
        dp0[0] = cells[0].costNorm
        dp1[0] = cells[0].costOtt < 1e11 ? cells[0].costOtt + half : inf
        let eps = 1e-11
        for i in 1..<max(1, n) {
            let c = cells[i], p = cells[i - 1]
            if c.hardCutBefore || c.clef != p.clef {
                let a = dp0[i - 1], b = dp1[i - 1] + half
                let prevBest = b < a ? b : a
                let prevSt = dp0[i - 1] <= dp1[i - 1] + half + eps ? 0 : 1
                dp0[i] = prevBest + c.costNorm
                back0[i] = prevSt
                if c.costOtt < 1e11 {
                    dp1[i] = prevBest + half + c.costOtt
                    back1[i] = prevSt
                } else {
                    dp1[i] = inf
                    back1[i] = 0
                }
                continue
            }
            let stay0 = dp0[i - 1] + c.costNorm
            let close0 = dp1[i - 1] + half + c.costNorm
            if close0 < stay0 - eps {
                dp0[i] = close0; back0[i] = 1
            } else {
                dp0[i] = stay0; back0[i] = 0
            }
            if c.costOtt >= 1e11 {
                dp1[i] = inf; back1[i] = 0
            } else {
                let open1 = dp0[i - 1] + half + c.costOtt
                let stay1 = dp1[i - 1] + c.costOtt
                if stay1 <= open1 + eps {
                    dp1[i] = stay1; back1[i] = 1
                } else {
                    dp1[i] = open1; back1[i] = 0
                }
            }
        }
        var cur = dp1[n - 1] + half < dp0[n - 1] - eps ? 1 : 0
        var states = [Int](repeating: 0, count: n)
        for i in stride(from: n - 1, through: 0, by: -1) {
            states[i] = cur
            if i > 0 { cur = cur == 1 ? back1[i] : back0[i] }
        }
        var runs: [(Int, Int)] = []
        var i = 0
        while i < n {
            if states[i] == 1 {
                var j = i + 1
                while j < n && states[j] == 1 && !cells[j].hardCutBefore && cells[j].clef == cells[i].clef { j += 1 }
                runs.append((i, j))
                i = j
            } else {
                i += 1
            }
        }
        return runs
    }

    /// `estimate_ottava_spans(qnotes, clef_segments, layout)` with the upstream defaults.
    static func estimate(_ qnotes: [QuantizedNote], clefSegments: [Int: [MusicXMLWriter.ClefSegment]]?, layout: Layout,
                         blockedBoundaryDivs: [Int] = []) -> [Span] {
        let minNotes = 4, minBeats = 1.5
        let trebleMinPitch = 72, trebleHighMedian = 86, trebleHighPeak = 88
        let bassMaxPitch = 48, bassLowMedian = 31, bassLowTrough = 31
        let switchCost = 4.0
        let firstM = layout.firstMeasure, lastM = layout.lastMeasure
        if qnotes.isEmpty || lastM < firstM { return [] }
        let totalStart = layout.starts[firstM]!
        let totalDivs = layout.totalDivs
        if totalDivs <= totalStart { return [] }
        let blocked = Set(blockedBoundaryDivs.filter { totalStart < $0 && $0 < totalDivs })

        var notesBy: [Int: [StaffNote]] = [1: [], 2: []]
        var gracesBy: [Int: [StaffGrace]] = [1: [], 2: []]
        for n in qnotes where n.staff == 1 || n.staff == 2 {
            let d = diatonic(n)
            let onD = max(totalStart, min(totalDivs - 1, MusicXMLWriter.divs(n.onsetQuarter)))
            if n.isGrace {
                gracesBy[n.staff]!.append(StaffGrace(on: onD, pitch: n.pitch, diatonic: d))
            } else {
                let durD = max(1, MusicXMLWriter.divs(n.durationQuarter))
                var endD = min(totalDivs, onD + durD)
                if endD <= onD { endD = min(totalDivs, onD + 1) }
                notesBy[n.staff]!.append(StaffNote(on: onD, end: endD, pitch: n.pitch, diatonic: d))
            }
        }

        var out: [Span] = []
        for staff in [1, 2] {
            let notes = notesBy[staff]!.enumerated().sorted { a, b in
                let x = a.element, y = b.element
                if x.on != y.on { return x.on < y.on }
                if x.end != y.end { return x.end < y.end }
                if x.pitch != y.pitch { return x.pitch < y.pitch }
                return a.offset < b.offset
            }.map(\.element)
            let graces = gracesBy[staff]!.enumerated().sorted { a, b in
                let x = a.element, y = b.element
                if x.on != y.on { return x.on < y.on }
                if x.pitch != y.pitch { return x.pitch < y.pitch }
                return a.offset < b.offset
            }.map(\.element)
            if notes.count < minNotes { continue }
            let segs = clefSegments?[staff] ?? []
            let defClef = Clef.defaultClef(staff: staff)
            var clefByM: [Int: Clef] = [:]
            for m in firstM...lastM { clefByM[m] = Clef.forBar(max(0, m - 1), default: defClef, segments: segs) }
            var hardCuts = blocked
            if lastM >= firstM + 1 {
                for m in (firstM + 1)...lastM where clefByM[m] != clefByM[m - 1] { hardCuts.insert(layout.starts[m]!) }
            }
            var candBps: Set<Int> = [totalStart, totalDivs]
            candBps.formUnion(hardCuts)
            for m in firstM...lastM {
                candBps.insert(layout.starts[m]!)
                candBps.insert(layout.ends[m]!)
            }
            for n in notes { candBps.insert(n.on); candBps.insert(n.end) }
            for g in graces { candBps.insert(g.on) }

            var safe: [Int] = []
            var nIdx = 0
            var active: [StaffNote] = []
            for t in candBps.sorted() {
                while nIdx < notes.count && notes[nIdx].on < t {
                    if notes[nIdx].end > t { active.append(notes[nIdx]) }
                    nIdx += 1
                }
                active = active.filter { $0.end > t }
                if t <= totalStart || t >= totalDivs || hardCuts.contains(t) || active.isEmpty { safe.append(t) }
            }
            if safe.count < 2 { continue }

            var cells: [Cell] = []
            nIdx = 0
            var gIdx = 0
            active = []
            for idx in 0..<(safe.count - 1) {
                let a = safe[idx], b = safe[idx + 1]
                if b <= a { continue }
                let mA = layout.measureAndOffset(a).measure
                let clef = clefByM[mA]!
                let durBeats = Double(b - a) / Double(max(1, layout.beatDivs(for: mA)))
                let hardCut = hardCuts.contains(a)
                while nIdx < notes.count && notes[nIdx].on < b {
                    if notes[nIdx].end > a { active.append(notes[nIdx]) }
                    nIdx += 1
                }
                active = active.filter { $0.end > a }
                while gIdx < graces.count && graces[gIdx].on < a { gIdx += 1 }
                var gIn: [StaffGrace] = []
                var gk = gIdx
                while gk < graces.count && graces[gk].on < b {
                    gIn.append(graces[gk])
                    gk += 1
                }
                if active.isEmpty {
                    var gOK = true
                    if !gIn.isEmpty {
                        gOK = clef == .treble ? gIn.map(\.pitch).min()! >= trebleMinPitch : gIn.map(\.pitch).max()! <= bassMaxPitch
                    }
                    cells.append(Cell(a: a, b: b, clef: clef, durBeats: durBeats, isSilent: true, costNorm: 0,
                                      costOtt: gOK && durBeats <= 2.0 ? 0.08 * durBeats : 1e12, hardCutBefore: hardCut))
                    continue
                }
                let pitches = active.map(\.pitch) + gIn.map(\.pitch)
                let diats = active.map(\.diatonic) + gIn.map(\.diatonic)
                let feasible: Bool
                let llNorm: [Int], llOtt: [Int]
                if clef == .treble {
                    feasible = pitches.min()! >= trebleMinPitch
                    llNorm = diats.map { ledgerLines($0, .treble) }
                    llOtt = diats.map { ledgerLines($0 - 7, .treble) }
                } else {
                    feasible = pitches.max()! <= bassMaxPitch
                    llNorm = diats.map { ledgerLines($0, .bass) }
                    llOtt = diats.map { ledgerLines($0 + 7, .bass) }
                }
                // `np.mean` of small ints: the float sum is exact.
                let normSc = 0.70 * Double(llNorm.max()!) + 0.30 * (Double(llNorm.reduce(0, +)) / Double(llNorm.count))
                let ottSc = 0.70 * Double(llOtt.max()!) + 0.30 * (Double(llOtt.reduce(0, +)) / Double(llOtt.count)) + 1.15
                cells.append(Cell(a: a, b: b, clef: clef, durBeats: durBeats, isSilent: false, costNorm: durBeats * normSc,
                                  costOtt: feasible ? durBeats * ottSc : 1e12, hardCutBefore: hardCut))
            }

            var rawSpans: [(Int, Int, String)] = []
            for (rs, re) in decodeRuns(cells, switchCost: switchCost) {
                var subRuns: [(Int, Int)] = []
                var curS: Int?
                var silentAcc = 0.0
                var lastSound = -1
                for k in rs..<re {
                    let c = cells[k]
                    if !c.isSilent {
                        if curS == nil {
                            curS = k
                        } else if silentAcc > 1.5 {
                            subRuns.append((curS!, lastSound + 1))
                            curS = k
                        }
                        silentAcc = 0
                        lastSound = k
                    } else if curS != nil {
                        silentAcc += c.durBeats
                    }
                }
                if let cs = curS, lastSound >= cs { subRuns.append((cs, lastSound + 1)) }

                for (cs, ce) in subRuns {
                    let aSpan = cells[cs].a, bSpan = cells[ce - 1].b
                    let clefSpan = cells[cs].clef
                    let spanBeats = pythonSum((cs..<ce).map { cells[$0].durBeats })
                    if spanBeats + 1e-9 < minBeats { continue }
                    let spanNotes = notes.filter { $0.on < bSpan && $0.end > aSpan }
                    let spanGraces = graces.filter { aSpan <= $0.on && $0.on < bSpan }
                    if spanNotes.count < minNotes { continue }
                    let allP = spanNotes.map(\.pitch) + spanGraces.map(\.pitch)
                    var byOn: [Int: [Int]] = [:]
                    for n in spanNotes { byOn[n.on, default: []].append(n.pitch) }
                    let shift: String
                    if clefSpan == .treble {
                        if allP.min()! < trebleMinPitch { continue }
                        let maxs = byOn.values.map { Double($0.max()!) }
                        if numpyMedian(maxs) < Double(trebleHighMedian) { continue }
                        if maxs.max()! < Double(trebleHighPeak) && spanNotes.count < 8 { continue }
                        shift = "down"
                    } else {
                        if allP.max()! > bassMaxPitch { continue }
                        let mins = byOn.values.map { Double($0.min()!) }
                        if numpyMedian(mins) > Double(bassLowMedian) { continue }
                        if mins.min()! > Double(bassLowTrough) { continue }
                        shift = "up"
                    }
                    rawSpans.append((aSpan, bSpan, shift))
                }
            }

            let trebleBridgeMin = max(69, trebleMinPitch - 3)
            let bassBridgeMax = min(50, bassMaxPitch + 2)
            var bridged: [(Int, Int, String)] = []
            for (aSp, bSp, st) in rawSpans {
                if let (pa, pb, pst) = bridged.last, pst == st, aSp >= pb,
                   !hardCuts.contains(where: { pb <= $0 && $0 <= aSp }),
                   ScoreDynamics.spanBeats(pb, aSp, layout) <= 1.0 + 1e-9 {
                    let gap = notes.filter { $0.on < aSp && $0.end > pb }.map(\.pitch)
                        + graces.filter { pb <= $0.on && $0.on < aSp }.map(\.pitch)
                    if gap.isEmpty || (st == "down" && gap.min()! >= trebleBridgeMin) || (st == "up" && gap.max()! <= bassBridgeMax) {
                        bridged[bridged.count - 1] = (pa, bSp, pst)
                        continue
                    }
                }
                bridged.append((aSp, bSp, st))
            }
            for (aSpan, bSpan, shift) in bridged {
                let (sm, sRel) = layout.measureAndOffset(aSpan)
                let (em, eRel) = ScoreDynamics.endDivToMeasureRel(layout, bSpan)
                if (em, eRel) <= (sm, sRel) { continue }
                out.append(Span(staff: staff, startMeasure: sm, startDiv: sRel, endMeasure: em, endDiv: eRel, shiftType: shift))
            }
        }
        return out.enumerated().sorted { a, b in
            let x = a.element, y = b.element
            if (x.staff, x.startMeasure, x.startDiv, x.endMeasure, x.endDiv) != (y.staff, y.startMeasure, y.startDiv, y.endMeasure, y.endDiv) {
                return (x.staff, x.startMeasure, x.startDiv, x.endMeasure, x.endDiv) < (y.staff, y.startMeasure, y.startDiv, y.endMeasure, y.endDiv)
            }
            return a.offset < b.offset
        }.map(\.element)
    }
}
