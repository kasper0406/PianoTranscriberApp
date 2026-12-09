//
//  MusicXMLLayout.swift
//  PianoTranscriber
//
//  Per-staff clef segments and section tempo segments for the MusicXML writer, ported from
//  midi-to-score v0.4.1 `scorer/musicxml.py` (`estimate_clef_segments`, `_parse_clef_segments_metadata`,
//  `estimate_tempo_segments`, `_segment_log_tempo_runs`).
//

import Foundation

extension MusicXMLWriter {
    enum Clef: String, Sendable {
        case treble, bass

        /// `_CLEF_XML_SPEC`.
        var sign: String { self == .treble ? "G" : "F" }
        var line: String { self == .treble ? "2" : "4" }

        /// `_CLEF_LINE_BOUNDS`: bottom/top staff-line diatonic steps (C4 = 28).
        var lineBounds: (bottom: Int, top: Int) { self == .treble ? (30, 38) : (18, 26) }

        /// `_DEFAULT_STAFF_CLEF`.
        static func defaultClef(staff: Int) -> Clef { staff == 1 ? .treble : .bass }

        /// `_clef_for_bar`.
        static func forBar(_ bar: Int, default fallback: Clef, segments: [ClefSegment]) -> Clef {
            if segments.isEmpty { return fallback }
            for s in segments where s.startBar <= bar && bar < s.endBar { return s.clef }
            return segments[segments.count - 1].clef
        }
    }

    /// Half-open 0-based bars `[startBar, endBar)`; bar 0 is measure 1 (a pickup shares bar 0's clef).
    struct ClefSegment: Sendable, Equatable {
        var startBar: Int
        var endBar: Int
        var clef: Clef
    }

    enum ClefSegmentError: Error, Equatable {
        case invalidStaff(Int)
        case empty(staff: Int)
        case invalidBounds(staff: Int, index: Int)
        case notStartingAtZero(staff: Int)
        case notContiguous(staff: Int, index: Int)
        case notCovering(staff: Int, numBars: Int)
    }

    /// `_parse_clef_segments_metadata`: validate explicit per-staff clef overrides.
    static func validatedClefSegments(_ raw: [Int: [ClefSegment]]?, numBars: Int) throws -> [Int: [ClefSegment]] {
        guard let raw else { return [:] }
        for (staff, segs) in raw.sorted(by: { $0.key < $1.key }) {
            guard staff == 1 || staff == 2 else { throw ClefSegmentError.invalidStaff(staff) }
            guard let last = segs.last else { throw ClefSegmentError.empty(staff: staff) }
            for (i, s) in segs.enumerated() {
                if s.startBar < 0 || s.endBar <= s.startBar { throw ClefSegmentError.invalidBounds(staff: staff, index: i) }
                if i == 0 && s.startBar != 0 { throw ClefSegmentError.notStartingAtZero(staff: staff) }
                if i > 0 && s.startBar != segs[i - 1].endBar { throw ClefSegmentError.notContiguous(staff: staff, index: i) }
            }
            if last.endBar < numBars { throw ClefSegmentError.notCovering(staff: staff, numBars: numBars) }
        }
        return raw
    }

    // MARK: - Clef estimation

    /// `_ledger_lines`.
    private static func ledgerLines(_ diatonic: Int, _ clef: Clef) -> Int {
        let (bottom, top) = clef.lineBounds
        if diatonic > top { return (diatonic - top) / 2 }
        if diatonic < bottom { return (bottom - diatonic) / 2 }
        return 0
    }

    /// `_sweepline_interval_costs`: duration-normalised mean ledger lines over `(s, e, pitch, diatonic)` intervals.
    private static func sweeplineCosts(_ intervals: [(s: Int, e: Int, pitch: Int, diatonic: Int)], denom: Double) -> (Double, Double) {
        struct Key: Hashable { var pitch: Int, diatonic: Int }
        if intervals.isEmpty || denom <= 0 { return (0, 0) }
        var events: [(t: Int, delta: Int, key: Key)] = []
        for iv in intervals where iv.e > iv.s {
            let key = Key(pitch: iv.pitch, diatonic: iv.diatonic)
            events.append((iv.s, 1, key))
            events.append((iv.e, -1, key))
        }
        if events.isEmpty { return (0, 0) }
        // Stable: a +1 and -1 of the same key at one time must apply in insertion order.
        events = stableSorted(events) { $0.t < $1.t }

        var active: [Key: Int] = [:]
        var costT = 0.0, costB = 0.0
        var idx = 0
        var tPrev = events[0].t
        while idx < events.count {
            let tCur = events[idx].t
            if tCur > tPrev && !active.isEmpty {
                let w = Double(tCur - tPrev) / denom
                let invN = 1.0 / Double(active.count)
                costT += w * invN * Double(active.keys.reduce(0) { $0 + ledgerLines($1.diatonic, .treble) })
                costB += w * invN * Double(active.keys.reduce(0) { $0 + ledgerLines($1.diatonic, .bass) })
            }
            while idx < events.count && events[idx].t == tCur {
                let (_, delta, key) = events[idx]
                let next = (active[key] ?? 0) + delta
                if next <= 0 { active[key] = nil } else { active[key] = next }
                idx += 1
            }
            tPrev = tCur
        }
        return (costT, costB)
    }

    /// Estimated clefs per staff (1, 2) for a result, as the writer prints them without overrides.
    static func estimateClefSegments(for result: ScoreResult) -> [Int: [ClefSegment]] {
        let layout = buildLayout(result)
        return estimateClefSegments(layout: layout, records: realisedRecords(result, layout: layout).records)
    }

    /// `estimate_clef_segments(notes, layout=, records_by_msv=)`: 2-state (treble/bass) Viterbi per staff
    /// over per-bar ledger-line costs of the realised chord records.
    static func estimateClefSegments(layout: MeasureLayout, records: [MSV: [ChordRecord]], switchCost: Double = 1.5,
                                     initPenalty: Double? = nil, terminalPenalty: Double? = nil) -> [Int: [ClefSegment]] {
        let sw = pyMax(0.0, switchCost)
        let initPen = initPenalty.map { pyMax(0.0, $0) } ?? sw
        let termPen = terminalPenalty.map { pyMax(0.0, $0) } ?? sw

        let nBars = max(1, layout.lastMeasure)
        // emissions[staff][bar] = (treble cost, bass cost)
        var emissions: [Int: [(Double, Double)]] = [1: Array(repeating: (0, 0), count: nBars),
                                                     2: Array(repeating: (0, 0), count: nBars)]
        let m1Len = Double(max(1, layout.length(1)))
        let lanes = lanesByMeasureStaff(records)
        for m in layout.firstMeasure...layout.lastMeasure {
            let bar = max(0, m - 1)
            let denom = m == 0 ? m1Len : Double(max(1, layout.length(m)))
            for staff in [1, 2] {
                var ivs: [(s: Int, e: Int, pitch: Int, diatonic: Int)] = []
                for voice in lanes[m]?[staff] ?? [] {
                    for rec in records[MSV(measure: m, staff: staff, voice: voice)] ?? [] {
                        for seg in rec.notes {
                            ivs.append((rec.onset, rec.onset + rec.duration, seg.pitch, seg.octave * 7 + stepToDiatonic[seg.step]!))
                        }
                    }
                }
                if !ivs.isEmpty {
                    let (ct, cb) = sweeplineCosts(ivs, denom: denom)
                    let prev = emissions[staff]![bar]
                    emissions[staff]![bar] = (prev.0 + ct, prev.1 + cb)
                }
            }
        }

        func isBetter(_ candCost: Double, _ candSw: Int, _ bestCost: Double, _ bestSw: Int, preferCandOnTie: Bool) -> Bool {
            let eps = 1e-9
            if candCost < bestCost - eps { return true }
            if candCost > bestCost + eps { return false }
            if candSw < bestSw { return true }
            if candSw > bestSw { return false }
            return preferCandOnTie
        }

        let states: [Clef] = [.treble, .bass]
        var result: [Int: [ClefSegment]] = [:]
        for staff in [1, 2] {
            let defaultState = staff == 1 ? 0 : 1
            let em = emissions[staff]!.map { [$0.0, $0.1] }
            var dpCost = Array(repeating: [0.0, 0.0], count: nBars)
            var dpSw = Array(repeating: [0, 0], count: nBars)
            var prevState = Array(repeating: [-1, -1], count: nBars)
            for c in 0..<2 {
                dpCost[0][c] = em[0][c] + (c == defaultState ? 0.0 : initPen)
            }
            if nBars > 1 {
                for b in 1..<nBars {
                    for c in 0..<2 {
                        let stayCost = dpCost[b - 1][c] + em[b][c]
                        let staySw = dpSw[b - 1][c]
                        let swCost = dpCost[b - 1][1 - c] + sw + em[b][c]
                        let swSw = dpSw[b - 1][1 - c] + 1
                        // Ties switch, so a switch across silence lands on the first sounding bar.
                        if isBetter(swCost, swSw, stayCost, staySw, preferCandOnTie: true) {
                            dpCost[b][c] = swCost
                            dpSw[b][c] = swSw
                            prevState[b][c] = 1 - c
                        } else {
                            dpCost[b][c] = stayCost
                            dpSw[b][c] = staySw
                            prevState[b][c] = c
                        }
                    }
                }
            }
            let finalCost = (0..<2).map { dpCost[nBars - 1][$0] + ($0 == defaultState ? 0.0 : termPen) }
            let finalSw = (0..<2).map { dpSw[nBars - 1][$0] }
            var best = defaultState
            let other = 1 - defaultState
            if isBetter(finalCost[other], finalSw[other], finalCost[defaultState], finalSw[defaultState], preferCandOnTie: false) {
                best = other
            }
            var path = Array(repeating: 0, count: nBars)
            var cur = best
            for b in stride(from: nBars - 1, through: 0, by: -1) {
                path[b] = cur
                if b > 0 { cur = prevState[b][cur] }
            }
            var segs: [ClefSegment] = []
            var runStart = 0
            var runState = path[0]
            for b in 1..<nBars where path[b] != runState {
                segs.append(ClefSegment(startBar: runStart, endBar: b, clef: states[runState]))
                runStart = b
                runState = path[b]
            }
            segs.append(ClefSegment(startBar: runStart, endBar: nBars, clef: states[runState]))
            result[staff] = segs
        }
        return result
    }

    // MARK: - Section tempo

    /// `estimate_tempo_segments(grid)`: sustained section tempo changes as half-open 0-based bar ranges
    /// with the beat BPM of each (bar 0 is measure 1; a pickup uses bar 0's tempo). The pipeline calls it
    /// on Model 2's effective grid before the trim shift (only beat spacing matters, so a shift does not change it).
    static func estimateTempoSegments(_ grid: BeatGrid, minSegmentBars: Int = 4, minRelJump: Double = 0.15,
                                      l2Penalty: Double = 0.060,
                                      metreQPBSegments: [(startBar: Int, endBar: Int, quartersPerBeat: Double)]? = nil) -> [TempoSegment] {
        let beats = grid.beatsSec
        let rawBPM = grid.tempoBPMMedian
        let defaultBPM = rawBPM.isFinite ? clamp(rawBPM, 20, 300) : 120.0

        let defaultTS = grid.timeSignature
        let qpbSegments: [(startBar: Int, endBar: Int, quartersPerBeat: Double)]
        if let metreQPBSegments {
            qpbSegments = metreQPBSegments.map { ($0.startBar, $0.endBar, pyMax(0.0625, $0.quartersPerBeat)) }
        } else if !grid.metreSegments.isEmpty {
            qpbSegments = grid.metreSegments.map { ($0.startBar, $0.endBar, pyMax(0.0625, $0.quartersPerBeat)) }
        } else {
            qpbSegments = [(0, 1_000_000, pyMax(0.0625, defaultTS.quartersPerBeat))]
        }

        let nBeats = beats.count
        var downbeats = Array(Set(grid.downbeatIndices.filter { $0 >= 0 && $0 < nBeats })).sorted()
        if nBeats < 2 { return [TempoSegment(startBar: 0, endBar: max(1, downbeats.count), bpm: defaultBPM)] }
        if downbeats.isEmpty {
            let bpb = max(1, defaultTS.beatsPerBar)
            let pickup = max(0, grid.pickupBeats)
            downbeats = pickup < nBeats ? Array(stride(from: pickup, to: nBeats, by: bpb)) : [0]
        }

        let nBars = downbeats.count
        let ibis = (0..<(nBeats - 1)).map { beats[$0 + 1] - beats[$0] }
        var barBeatBPM = Array(repeating: Double.nan, count: nBars)
        var hasEvidence = Array(repeating: false, count: nBars)
        for b in 0..<nBars {
            let dStart = downbeats[b]
            let dEnd = b + 1 < nBars ? downbeats[b + 1] : nBeats - 1
            if dEnd <= dStart { continue }
            let good = ibis[dStart..<dEnd].filter { $0.isFinite && $0 > 1e-3 }
            if !good.isEmpty {
                barBeatBPM[b] = clamp(60.0 / numpyMedian(good), 20, 300)
                hasEvidence[b] = true
            }
        }
        guard let firstValid = hasEvidence.firstIndex(of: true) else {
            return [TempoSegment(startBar: 0, endBar: nBars, bpm: defaultBPM)]
        }
        // Forward-fill bars without evidence, then back-fill the leading ones.
        var lastValue = Double.nan
        for b in 0..<nBars {
            if hasEvidence[b] {
                lastValue = barBeatBPM[b]
            } else if lastValue.isFinite {
                barBeatBPM[b] = lastValue
            }
        }
        for b in 0..<firstValid { barBeatBPM[b] = barBeatBPM[firstValid] }

        let barQPB = (0..<nBars).map { quartersPerBeat(forBar: $0, defaultQPB: defaultTS.quartersPerBeat, segments: qpbSegments) }
        let barQBPM = (0..<nBars).map { barBeatBPM[$0] * barQPB[$0] }
        let homogeneousQPB = barQPB.max()! - barQPB.min()! < 1e-6

        func emitRuns(_ runs: [(Int, Int)]) -> [TempoSegment] {
            if runs.count == 1 && homogeneousQPB { return [TempoSegment(startBar: 0, endBar: nBars, bpm: defaultBPM)] }
            var out: [TempoSegment] = []
            for (s, e) in runs {
                var subS = s
                while subS < e {
                    let q = barQPB[subS]
                    var subE = subS + 1
                    while subE < e && abs(barQPB[subE] - q) < 1e-6 { subE += 1 }
                    out.append(TempoSegment(startBar: subS, endBar: subE, bpm: clamp(numpyMedian(Array(barBeatBPM[subS..<subE])), 20, 300)))
                    subS = subE
                }
            }
            return out
        }

        return emitRuns(segmentLogTempoRuns(barQBPM, minSegmentBars: minSegmentBars, minRelJump: minRelJump,
                                            l2Penalty: l2Penalty))
    }

    /// `_segment_log_tempo_runs`: optimal delayed-PELT segmentation of per-bar quarter BPMs in log space
    /// (after a 3-bar running median that drops 1-bar fermatas), then a greedy merge of adjacent runs whose
    /// tempo jump is too small (whole-run medians, 2-bar boundary medians, and with `requireSmoothEdge` the
    /// smoothed boundary bars). Half-open bar runs.
    static func segmentLogTempoRuns(_ barQBPM: [Double], minSegmentBars: Int = 4, minRelJump: Double = 0.15,
                                    l2Penalty: Double = 0.060, requireSmoothEdge: Bool = false) -> [(Int, Int)] {
        let nBars = barQBPM.count
        if nBars <= 0 { return [] }
        let L = max(1, minSegmentBars)
        if nBars < 2 * L { return [(0, nBars)] }

        // 3-bar running median removes 1-bar fermatas but keeps step edges.
        var smooth = barQBPM
        if nBars >= 3 {
            smooth[0] = numpyMedian(Array(barQBPM[0..<3]))
            for b in 1..<(nBars - 1) { smooth[b] = numpyMedian(Array(barQBPM[(b - 1)...(b + 1)])) }
            smooth[nBars - 1] = numpyMedian(Array(barQBPM[(nBars - 3)...]))
        }
        let y = smooth.map { log($0 > 1e-3 ? $0 : 1e-3) }
        var p1 = Array(repeating: 0.0, count: nBars + 1)
        var p2 = Array(repeating: 0.0, count: nBars + 1)
        p1[1] = y[0]
        p2[1] = y[0] * y[0]
        if nBars > 1 {
            for i in 1..<nBars {
                p1[i + 1] = p1[i] + y[i]
                p2[i + 1] = p2[i] + y[i] * y[i]
            }
        }

        func segSSE(_ a: Int, _ b: Int) -> Double {
            let cnt = b - a
            if cnt <= 1 { return 0 }
            let s1 = p1[b] - p1[a]
            let s2 = p2[b] - p2[a]
            return pyMax(0.0, s2 - (s1 * s1) / Double(cnt))
        }
        // `np.maximum(0.0, s2 - s1 * s1 / np.maximum(1.0, cnt))`
        func vecSSE(_ a: Int, _ b: Int) -> Double {
            let s1 = p1[b] - p1[a]
            let s2 = p2[b] - p2[a]
            let v = s2 - (s1 * s1) / Swift.max(1.0, Double(b - a))
            return v > 0.0 ? v : 0.0
        }

        let pen = pyMax(0.0, l2Penalty)
        if segSSE(0, nBars) <= pen + 1e-12 { return [(0, nBars)] }

        // Optimal partitioning with delayed PELT pruning.
        let inf = 1e18
        var dp = Array(repeating: inf, count: nBars + 1)
        var prevIndex = Array(repeating: -1, count: nBars + 1)
        dp[0] = -pen
        var candidates = [0]
        for b in L...nBars {
            if b >= 2 * L {
                let k = b - L
                if dp[k] < inf * 0.5 {
                    candidates = candidates.filter { dp[$0] + vecSSE($0, k) <= dp[k] + 1e-12 }
                    candidates.append(k)
                }
            }
            var bestPos = 0
            var bestCost = Double.nan
            for (pos, a) in candidates.enumerated() {
                let cost = dp[a] + vecSSE(a, b) + pen
                if pos == 0 || cost < bestCost {
                    bestCost = cost
                    bestPos = pos
                }
            }
            dp[b] = bestCost
            prevIndex[b] = candidates[bestPos]
        }

        var segs: [(Int, Int)] = []
        var cur = nBars
        while cur > 0 {
            let a = prevIndex[cur]
            if a < 0 {
                segs = [(0, nBars)]
                break
            }
            segs.append((a, cur))
            cur = a
        }
        segs.reverse()

        // Greedy post-merge of adjacent segments whose tempo jump (whole-segment medians or the
        // 2-bar boundary medians) is too small, smallest SSE increase first.
        let minRatio = 1.0 + pyMax(0.0, minRelJump)
        let minLocalRatio = 1.0 + 0.65 * pyMax(0.0, minRelJump)
        while segs.count > 1 {
            let meds = segs.map { numpyMedian(Array(barQBPM[$0.0..<$0.1])) }
            var bestI = -1
            var bestDSSE = inf
            for i in 0..<(segs.count - 1) {
                let (s0, e0) = segs[i]
                let (s1, e1) = segs[i + 1]
                let loM = pyMin(meds[i], meds[i + 1])
                let hiM = pyMax(meds[i], meds[i + 1])
                let ratio = hiM / pyMax(loM, 1e-6)
                let locL = numpyMedian(Array(barQBPM[Swift.max(s0, e0 - 2)..<e0]))
                let locR = numpyMedian(Array(barQBPM[s1..<Swift.min(e1, s1 + 2)]))
                let localRatio = pyMax(locL, locR) / pyMax(pyMin(locL, locR), 1e-6)
                let edgeL = smooth[e0 - 1], edgeR = smooth[s1]
                let edgeRatio = pyMax(edgeL, edgeR) / pyMax(pyMin(edgeL, edgeR), 1e-6)
                if ratio < minRatio || localRatio < minLocalRatio || (requireSmoothEdge && edgeRatio < minRatio) {
                    let dsse = segSSE(s0, e1) - (segSSE(s0, e0) + segSSE(s1, e1))
                    if dsse < bestDSSE - 1e-12 {
                        bestDSSE = dsse
                        bestI = i
                    }
                }
            }
            if bestI < 0 { break }
            segs.replaceSubrange(bestI...(bestI + 1), with: [(segs[bestI].0, segs[bestI + 1].1)])
        }
        return segs
    }

    /// Python's built-in `min(a, b)`: returns `a` unless `b` is strictly smaller.
    @inline(__always) private static func pyMin(_ a: Double, _ b: Double) -> Double { b < a ? b : a }
}
