//
//  ScoreOrnaments.swift
//  PianoTranscriber
//
//  Port of midi-to-score v0.4.3 `scorer/ornaments.py`: rolled-chord (`<arpeggiate/>`) detection.
//  Same-staff notes are split into overlap-connected onset clusters; each cluster that reads as a
//  roll (a fast monotonic spread of a wide chord that rings together) is snapped onto one anchor
//  onset, and its notes get an arpeggio sign. The input notes are not changed.
//

import Foundation

/// Python `round(x, n)`: the correctly rounded `n`-decimal value of `x`.
@inline(__always) func pyRoundDigits(_ x: Double, _ n: Int) -> Double {
    Double(String(format: "%.\(n)f", x))!
}

/// One row of `build_measure_map`: where a written measure starts and ends in beats, quarter notes
/// and seconds of the performance (`metadata["measure_map"]`).
struct MeasureMapRow: Sendable, Equatable {
    var measure: Int
    var isPickup: Bool
    var displayTimeSignature: String
    var nominalTimeSignature: String
    var startBeat: Double
    var endBeat: Double
    var startQuarter: Double
    var endQuarter: Double
    var startSec: Double
    var endSec: Double
}

enum RolledChords {
    struct Group: Sendable, Equatable {
        var groupID: Int
        var staff: Int
        var direction: String
        var noteIndices: [Int]
        var anchorOnsetQuarter: Double
        var anchorMeasure: Int
        var anchorBeatInMeasure: Double
        var spanSec: Double
        var pitchSpan: Int
    }

    struct Result: Sendable {
        var groups: [Group]
        /// note index -> "up" / "down".
        var arpeggiateByIndex: [Int: String]
        /// note index -> group id.
        var groupByIndex: [Int: Int]
        var adjustedNotes: [QuantizedNote]
    }

    // RolledChordConfig defaults.
    static let minNotes = 3
    static let minStepSec = 0.012
    static let maxStepSec = 0.065
    static let maxSpanSec = 0.160
    static let maxIBIFraction = 0.35
    static let minPitchSpan = 7
    static let minMaxInterval = 3
    static let maxBarAnticipationSec = 0.080
    static let maxOnsetQuarterSpread = 0.50
    static let overlapTolSec = 0.010
    static let pedalOverlapTolSec = 0.005
    static let minHoldPastLastSec = 0.075
    static let minMedianHoldPastLastSec = 0.050

    private static let singleSymDivs: Set<Int> = [144, 96, 72, 48, 36, 24, 18, 16, 12, 9, 8, 6, 4, 3, 2, 1]
    private static let dpq = Double(MusicXMLWriter.divisionsPerQuarter)

    @inline(__always) private static func cleanFloat(_ v: Double) -> Double { v == 0 ? 0 : v }

    /// `_dt_ns`: elapsed time in integer nanoseconds.
    @inline(__always) static func dtNs(_ later: Double, _ earlier: Double) -> Int {
        Int(roundHalfEven(pyRoundDigits(later - earlier, 9) * 1_000_000_000))
    }

    /// `_dt_sec`.
    @inline(__always) static func dtSec(_ later: Double, _ earlier: Double) -> Double {
        pyRoundDigits(later - earlier, 9)
    }

    @inline(__always) private static func tick(_ q: Double) -> Int { MusicXMLWriter.pyRoundInt(q * dpq) }

    private static func medianSorted(_ vals: [Double]) -> Double {
        let n = vals.count
        if n == 0 { return 0 }
        let s = vals.sorted()
        let mid = n / 2
        if n % 2 == 1 { return s[mid] }
        return 0.5 * (s[mid - 1] + s[mid])
    }

    /// `bisect_right`.
    private static func bisectRight(_ a: [Double], _ x: Double) -> Int {
        var lo = 0, hi = a.count
        while lo < hi {
            let mid = (lo + hi) / 2
            if x < a[mid] { hi = mid } else { lo = mid + 1 }
        }
        return lo
    }

    /// `_estimate_local_ibi_sec` with a beat grid (the anchor-slope fallback needs no grid, which the
    /// app always has).
    private static func localIBI(_ t: Double, beats: [Double], defaultBPM: Double) -> Double {
        if beats.count >= 2 {
            let pos = bisectRight(beats, t)
            let ibi: Double
            if pos <= 0 {
                ibi = beats[1] - beats[0]
            } else if pos >= beats.count {
                ibi = beats[beats.count - 1] - beats[beats.count - 2]
            } else {
                ibi = beats[pos] - beats[pos - 1]
            }
            if ibi.isFinite && ibi > 0.05 { return ibi }
        }
        if defaultBPM.isFinite && defaultBPM > 0 {
            let clamped = defaultBPM < 300 ? defaultBPM : 300
            return 60.0 / (clamped > 20 ? clamped : 20)
        }
        return 0.50
    }

    private static func coveredByPedal(_ note: QuantizedNote, _ last: QuantizedNote, _ pedals: [PedalLine]) -> Bool {
        if note.underPedal { return true }
        for pl in pedals where pl.onsetQuarter - 0.05 <= note.onsetQuarter && pl.offsetQuarter + 0.05 >= last.onsetQuarter {
            return true
        }
        return false
    }

    private static func barlineSec(_ target: Int, anchor: QuantizedNote, grid: BeatGrid, measureMap: [MeasureMapRow]) -> Double {
        if !measureMap.isEmpty, let row = measureMap.first(where: { $0.measure == target }) {
            return row.startSec
        }
        let dbs = grid.downbeatsSec
        if target >= 1 && target <= dbs.count { return dbs[target - 1] }
        return grid.beatToSeconds(anchor.onsetBeat - anchor.beatInMeasure)
    }

    private static func metricRank(_ q: Double) -> Int {
        let t = tick(q)
        if t % 24 == 0 { return 0 }
        if t % 12 == 0 { return 1 }
        if t % 8 == 0 { return 2 }
        if t % 6 == 0 { return 3 }
        if t % 4 == 0 { return 4 }
        if t % 3 == 0 { return 5 }
        return 6
    }

    private static func selectAnchor(_ run: [QuantizedNote], crossesBar: Bool) -> QuantizedNote {
        let maxM = run.map(\.measure).max()!
        let cands = run.filter { crossesBar ? $0.measure == maxM : true }
        var tickCounts: [Int: Int] = [:]
        for n in cands { tickCounts[tick(n.onsetQuarter), default: 0] += 1 }
        func key(_ pos: Int) -> (Int, Int, Int, Int) {
            let n = cands[pos]
            return (abs(n.beatInMeasure) < 1e-4 ? 0 : 1, metricRank(n.onsetQuarter), -tickCounts[tick(n.onsetQuarter)]!, pos)
        }
        var best = 0
        for pos in 1..<cands.count where key(pos) < key(best) { best = pos }
        return cands[best]
    }

    private static func alignedTicks(_ note: QuantizedNote, _ anchor: QuantizedNote) -> (Int, Int) {
        let anchorOn = max(0, tick(anchor.onsetQuarter))
        let origOn = max(0, tick(note.onsetQuarter))
        let origDur = max(1, tick(note.durationQuarter))
        if origOn == anchorOn { return (anchorOn, origDur) }
        let origEnd = origOn + origDur
        let anchorDur = max(1, tick(anchor.durationQuarter))
        let anchorEnd = anchorOn + anchorDur
        if anchorOn > origOn {
            let rem = origEnd - anchorOn
            if rem >= 3 && (singleSymDivs.contains(rem) || rem == anchorDur) { return (anchorOn, rem) }
            if rem < 3 { return (anchorOn, anchorDur) }
            return (anchorOn, origDur)
        }
        let ext = origEnd - anchorOn
        if singleSymDivs.contains(ext) && origEnd == anchorEnd { return (anchorOn, ext) }
        return (anchorOn, origDur)
    }

    private static func overlapComponents(_ items: [(Int, QuantizedNote)], maxStepNs: Int, pedalTolNs: Int,
                                          pedals: [PedalLine]) -> [[(Int, QuantizedNote)]] {
        let m = items.count
        if m == 0 { return [] }
        var parent = Array(0..<m)
        func find(_ x0: Int) -> Int {
            var x = x0
            while parent[x] != x {
                parent[x] = parent[parent[x]]
                x = parent[x]
            }
            return x
        }
        func union(_ x: Int, _ y: Int) {
            let rx = find(x), ry = find(y)
            if rx != ry {
                if rx < ry { parent[ry] = rx } else { parent[rx] = ry }
            }
        }
        for b in 1..<max(1, m) {
            let nb = items[b].1
            var a = b - 1
            while a >= 0 {
                let na = items[a].1
                let dt = dtNs(nb.onsetSec, na.onsetSec)
                if dt > maxStepNs { break }
                let offGap = dtNs(na.offsetSec, nb.onsetSec)
                let dry = dt == 0 || offGap > 0
                let ped = offGap >= -pedalTolNs && coveredByPedal(na, nb, pedals)
                if dry || ped { union(a, b) }
                a -= 1
            }
        }
        var grouped: [Int: [(Int, QuantizedNote)]] = [:]
        for pos in 0..<m { grouped[find(pos), default: []].append(items[pos]) }
        return grouped.keys.sorted().map { grouped[$0]! }
    }

    /// `_evaluate_atomic_component`: `(direction, spanSec, pitchSpan)` when the cluster is a roll.
    private static func evaluate(_ comp: [(Int, QuantizedNote)], minStepNs: Int, maxStepNs: Int, maxSpanNs: Int,
                                 overlapTolNs: Int, pedalTolNs: Int, localIBI: Double,
                                 pedals: [PedalLine]) -> (Int, Double, Int)? {
        let k = comp.count
        if k < minNotes { return nil }
        let notes = comp.map(\.1)
        let pitches = notes.map(\.pitch)
        if Set(pitches).count != k { return nil }
        for i in 0..<(k - 1) where dtNs(notes[i + 1].onsetSec, notes[i].onsetSec) > maxStepNs { return nil }
        let tFirst = notes[0].onsetSec
        let tLast = notes[k - 1].onsetSec
        let spanNs = dtNs(tLast, tFirst)
        let spanSec = Double(spanNs) / 1_000_000_000.0
        if spanNs > maxSpanNs || spanSec > maxIBIFraction * localIBI + 1e-9 { return nil }
        let sortedP = pitches.sorted()
        let pitchSpan = sortedP[k - 1] - sortedP[0]
        if pitchSpan < minPitchSpan { return nil }
        if (0..<(k - 1)).map({ sortedP[$0 + 1] - sortedP[$0] }).max()! < minMaxInterval { return nil }
        let bigGaps = (0..<(k - 1)).filter { dtNs(notes[$0 + 1].onsetSec, notes[$0].onsetSec) >= minStepNs }.count
        if bigGaps < minNotes - 1 { return nil }
        var allUp = true, allDown = true, sawSep = false
        for a in 0..<k {
            for b in (a + 1)..<max(a + 1, k) where dtNs(notes[b].onsetSec, notes[a].onsetSec) >= minStepNs {
                sawSep = true
                if pitches[b] <= pitches[a] { allUp = false }
                if pitches[b] >= pitches[a] { allDown = false }
                if !allUp && !allDown { return nil }
            }
        }
        if !sawSep { return nil }
        let direction = allUp ? 1 : (allDown ? -1 : 0)
        if direction == 0 { return nil }
        let uniqTicks = Set(notes.map { max(0, tick($0.onsetQuarter)) }).sorted()
        if uniqTicks.count >= minNotes {
            let diffs = (0..<(uniqTicks.count - 1)).map { uniqTicks[$0 + 1] - uniqTicks[$0] }
            if !diffs.isEmpty && diffs.min()! >= 4 && diffs.max()! - diffs.min()! <= 1 { return nil }
        }
        let last = notes[k - 1]
        let rings = notes.map { dtSec($0.offsetSec, tLast) }
        if rings.max()! < minHoldPastLastSec - 1e-9 { return nil }
        if medianSorted(rings) < minMedianHoldPastLastSec - 1e-9 { return nil }
        for i in 0..<k {
            let nk = notes[i]
            if dtNs(tLast, nk.onsetSec) == 0 { continue }
            var nextDistinct = tLast
            for j in (i + 1)..<k where dtNs(notes[j].onsetSec, nk.onsetSec) > 0 {
                nextDistinct = notes[j].onsetSec
                break
            }
            let off = nk.offsetSec
            let dryOK = dtNs(off, tLast) >= -overlapTolNs && dtNs(off, nextDistinct) > 0
            let pedOK = dtNs(off, nextDistinct) >= -pedalTolNs && coveredByPedal(nk, last, pedals)
            if !(dryOK || pedOK) { return nil }
        }
        let qOns = notes.map(\.onsetQuarter)
        if qOns.max()! - qOns.min()! > maxOnsetQuarterSpread + 1e-6 { return nil }
        let measures = notes.map(\.measure)
        if measures.max()! - measures.min()! > 1 { return nil }
        return (direction, spanSec, pitchSpan)
    }

    /// `detect_rolled_chords(qnotes, beat_grid=grid, pedal_lines=pedals, measure_map=measureMap)`.
    static func detect(_ qnotes: [QuantizedNote], grid: BeatGrid, pedals: [PedalLine],
                       measureMap: [MeasureMapRow]) -> Result {
        guard !qnotes.isEmpty else { return Result(groups: [], arpeggiateByIndex: [:], groupByIndex: [:], adjustedNotes: []) }
        let minStepNs = Int(roundHalfEven(minStepSec * 1_000_000_000))
        let maxStepNs = Int(roundHalfEven(maxStepSec * 1_000_000_000))
        let maxSpanNs = Int(roundHalfEven(maxSpanSec * 1_000_000_000))
        let overlapTolNs = Int(roundHalfEven(overlapTolSec * 1_000_000_000))
        let pedalTolNs = Int(roundHalfEven(pedalOverlapTolSec * 1_000_000_000))

        var byStaff: [Int: [(Int, QuantizedNote)]] = [:]
        for (i, qn) in qnotes.enumerated() where !qn.isGrace { byStaff[qn.staff, default: []].append((i, qn)) }
        let beats = grid.beatsSec.count >= 2 ? grid.beatsSec : []
        let defaultBPM = grid.tempoBPMMedian

        struct StaffTick: Hashable { let staff: Int; let tick: Int }
        var staffTickPitches: [StaffTick: Set<Int>] = [:]
        for qn in qnotes where !qn.isGrace {
            staffTickPitches[StaffTick(staff: qn.staff, tick: tick(qn.onsetQuarter)), default: []].insert(qn.pitch)
        }

        var groups: [Group] = []
        var arpByIndex: [Int: String] = [:]
        var gidByIndex: [Int: Int] = [:]
        var adjusted = qnotes
        var anchorTicksUsed = Set<StaffTick>()
        var remainingPickup = qnotes.filter { $0.measure == 0 }.count
        var counter = 0

        for staff in byStaff.keys.sorted() {
            let items = byStaff[staff]!.sorted { a, b in
                let x = a.1, y = b.1
                if x.onsetSec != y.onsetSec { return x.onsetSec < y.onsetSec }
                if x.pitch != y.pitch { return x.pitch < y.pitch }
                if x.id != y.id { return x.id < y.id }
                return a.0 < b.0
            }
            let comps = overlapComponents(items, maxStepNs: maxStepNs, pedalTolNs: pedalTolNs, pedals: pedals)
            for comp in comps where comp.count >= minNotes {
                let run = comp.map(\.1)
                let ibi = localIBI(run[0].onsetSec, beats: beats, defaultBPM: defaultBPM)
                guard let (direction, spanSec, pitchSpan) = evaluate(
                    comp, minStepNs: minStepNs, maxStepNs: maxStepNs, maxSpanNs: maxSpanNs, overlapTolNs: overlapTolNs,
                    pedalTolNs: pedalTolNs, localIBI: ibi, pedals: pedals) else { continue }
                let measures = run.map(\.measure)
                let minM = measures.min()!, maxM = measures.max()!
                let crosses = maxM > minM
                let movedPickup = crosses && minM == 0 ? measures.filter { $0 == 0 }.count : 0
                let anchor: QuantizedNote
                if crosses {
                    if movedPickup > 0 && movedPickup >= remainingPickup && remainingPickup > 0 { continue }
                    anchor = selectAnchor(run, crossesBar: true)
                    let barSec = barlineSec(maxM, anchor: anchor, grid: grid, measureMap: measureMap)
                    if run.contains(where: { $0.measure == minM && dtSec(barSec, $0.onsetSec) > maxBarAnticipationSec + 1e-9 }) {
                        continue
                    }
                } else {
                    anchor = selectAnchor(run, crossesBar: false)
                }
                let anchorTick = max(0, tick(anchor.onsetQuarter))
                let anchorKey = StaffTick(staff: staff, tick: anchorTick)
                if anchorTicksUsed.contains(anchorKey) { continue }
                struct TickPitch: Hashable { let tick: Int; let pitch: Int }
                let runOrig = Set(run.map { TickPitch(tick: tick($0.onsetQuarter), pitch: $0.pitch) })
                let existing = staffTickPitches[anchorKey] ?? []
                if run.contains(where: {
                    tick($0.onsetQuarter) != anchorTick && existing.contains($0.pitch)
                        && !runOrig.contains(TickPitch(tick: anchorTick, pitch: $0.pitch))
                }) { continue }

                anchorTicksUsed.insert(anchorKey)
                if movedPickup > 0 { remainingPickup = max(0, remainingPickup - movedPickup) }
                let dir = direction > 0 ? "up" : "down"
                counter += 1
                let anchorOnQ = cleanFloat(Double(anchorTick) / dpq)
                let anchorOnB = cleanFloat(anchor.onsetBeat)
                let anchorM = anchor.measure
                let anchorBib = cleanFloat(anchor.beatInMeasure)
                let anchorSub = anchor.subdivision
                for (rIdx, rNote) in comp {
                    let (newOn, newDur) = alignedTicks(rNote, anchor)
                    let newDurQ = cleanFloat(Double(newDur) / dpq)
                    let oldDurQ = pyMax(1e-6, rNote.durationQuarter)
                    let newDurB = cleanFloat(rNote.durationBeat * (newDurQ / oldDurQ))
                    let oldTick = tick(rNote.onsetQuarter)
                    if oldTick != newOn {
                        staffTickPitches[StaffTick(staff: staff, tick: oldTick)]?.remove(rNote.pitch)
                        staffTickPitches[StaffTick(staff: staff, tick: newOn), default: []].insert(rNote.pitch)
                    }
                    arpByIndex[rIdx] = dir
                    gidByIndex[rIdx] = counter
                    adjusted[rIdx].onsetQuarter = anchorOnQ
                    adjusted[rIdx].durationQuarter = newDurQ
                    adjusted[rIdx].onsetBeat = anchorOnB
                    adjusted[rIdx].durationBeat = newDurB
                    adjusted[rIdx].measure = anchorM
                    adjusted[rIdx].beatInMeasure = anchorBib
                    adjusted[rIdx].subdivision = anchorSub
                }
                groups.append(Group(groupID: counter, staff: staff, direction: dir, noteIndices: comp.map(\.0),
                                    anchorOnsetQuarter: anchorOnQ, anchorMeasure: anchorM, anchorBeatInMeasure: anchorBib,
                                    spanSec: cleanFloat(spanSec), pitchSpan: pitchSpan))
            }
        }
        return Result(groups: groups, arpeggiateByIndex: arpByIndex, groupByIndex: gidByIndex, adjustedNotes: adjusted)
    }
}
