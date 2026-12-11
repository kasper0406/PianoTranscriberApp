import Foundation

/// `scorer/simplify.py` (midi-to-score v0.4.3): the "clean" and "easy" learner presets. Pure
/// transforms of a `ScoreResult`'s notes; the grid, key, pedal lines and everything else stay as they are.
///
/// The scorer hands `simplify_score_result` its legacy beat grid (`metadata` never carries
/// `beat_grid_v2`), which has no `quarter_to_beat` / `beat_to_bar_and_beat`, so durations in beats
/// are rescaled from each note's own quarters-per-beat and snapped grace notes move by the
/// grid's first time signature, exactly as the Python fallbacks do.
enum ScoreSimplify {
    enum Mode: String, CaseIterable, Sendable {
        case clean, easy
    }

    struct Config: Sendable {
        var mode: Mode
        var dropGhostNotes = true
        var ghostMinAbsVel = 22
        var ghostMaxAbsVel: Int? = 60
        var ghostPercentile = 15.0
        var ghostVelContrast = 18
        var ghostWindowSec = 0.25
        var ghostMaxDurQuarter = 0.25
        var ghostMaxDurSec = 0.14
        var capChords = true
        var maxRHChordNotes = 4
        var maxLHChordNotes = 4
        var maxHandSpanSemitones: Int?
        var maxVoicesPerStaff = 2

        static let clean = Config(mode: .clean)
        static let easy = Config(mode: .easy, maxRHChordNotes: 3, maxLHChordNotes: 2, maxHandSpanSemitones: 12,
                                 maxVoicesPerStaff: 1)
        static func preset(_ mode: Mode) -> Config { mode == .clean ? clean : easy }
    }

    typealias Item = (idx: Int, note: QuantizedNote)

    private static let dpq = Double(MusicXMLWriter.divisionsPerQuarter)

    @inline(__always) private static func cleanFloat(_ v: Double) -> Double { v == 0 ? 0 : v }

    static func percentileLinear(_ values: [Double], _ pct: Double) -> Double {
        if values.isEmpty { return 0 }
        let s = values.sorted()
        if s.count == 1 { return s[0] }
        let p = max(0.0, min(100.0, pct)) / 100.0
        let pos = p * Double(s.count - 1)
        let lo = Int(pos.rounded(.down)), hi = Int(pos.rounded(.up))
        if lo == hi { return s[lo] }
        let frac = pos - Double(lo)
        return s[lo] * (1.0 - frac) + s[hi] * frac
    }

    @inline(__always) static func onsetTick(_ n: QuantizedNote) -> Int { max(0, MusicXMLWriter.divs(n.onsetQuarter)) }
    @inline(__always) static func durTick(_ n: QuantizedNote) -> Int { max(1, MusicXMLWriter.divs(n.durationQuarter)) }

    private struct BeatBucket: Hashable { var staff: Int, measure: Int, beat: Int }
    private static func beatBucket(_ n: QuantizedNote) -> BeatBucket {
        BeatBucket(staff: n.staff, measure: n.measure, beat: Int((max(0.0, n.beatInMeasure) + 1e-6).rounded(.down)))
    }

    /// `_recompute_duration_beat` without a `quarter_to_beat` grid.
    private static func recomputeDurationBeat(_ n: QuantizedNote, _ newDurQ: Double) -> Double {
        let oldDurQ = n.durationQuarter
        if oldDurQ > 1e-6 && n.durationBeat > 1e-6 {
            let qpb = oldDurQ / n.durationBeat
            return cleanFloat(max(1e-4, newDurQ / qpb))
        }
        return cleanFloat(newDurQ)
    }

    static func setDurTicks(_ n: QuantizedNote, _ newTicks: Int) -> QuantizedNote {
        let d = max(1, newTicks)
        if d == durTick(n) { return n }
        var out = n
        let q = cleanFloat(Double(d) / dpq)
        out.durationBeat = recomputeDurationBeat(n, q)
        out.durationQuarter = q
        return out
    }

    // MARK: Ghost notes

    static func filterGhostNotes(_ items: [Item], _ cfg: Config) -> [Item] {
        if items.isEmpty || !cfg.dropGhostNotes { return items }
        let pVel = percentileLinear(items.map { Double($0.note.velocity) }, cfg.ghostPercentile)
        var velThresh = max(Double(cfg.ghostMinAbsVel), pVel)
        if let mx = cfg.ghostMaxAbsVel { velThresh = min(Double(mx), velThresh) }

        struct StaffTick: Hashable { var staff: Int, tick: Int }
        var beatCounts: [BeatBucket: Int] = [:]
        var onsetMax: [Int: Int] = [:], onsetMin: [Int: Int] = [:]
        var staffMax: [StaffTick: Int] = [:], staffMin: [StaffTick: Int] = [:]
        for (_, qn) in items {
            beatCounts[beatBucket(qn), default: 0] += 1
            let tk = onsetTick(qn), p = qn.pitch
            if onsetMax[tk].map({ p > $0 }) ?? true { onsetMax[tk] = p }
            if onsetMin[tk].map({ p < $0 }) ?? true { onsetMin[tk] = p }
            let sk = StaffTick(staff: qn.staff, tick: tk)
            if staffMax[sk].map({ p > $0 }) ?? true { staffMax[sk] = p }
            if staffMin[sk].map({ p < $0 }) ?? true { staffMin[sk] = p }
        }

        let byTime = items.indices.sorted { a, b in
            let x = items[a], y = items[b]
            if x.note.onsetSec != y.note.onsetSec { return x.note.onsetSec < y.note.onsetSec }
            if x.note.pitch != y.note.pitch { return x.note.pitch < y.note.pitch }
            return x.idx < y.idx
        }
        var nearbyMax = [Int](repeating: 0, count: items.count)
        var hasNeighbor = [Bool](repeating: false, count: items.count)
        let win = cfg.ghostWindowSec
        for k in byTime.indices {
            let pi = byTime[k]
            let t = items[pi].note.onsetSec
            var best = -1, found = false
            var l = k - 1
            while l >= 0 {
                let pj = byTime[l]
                if t - items[pj].note.onsetSec > win { break }
                found = true
                best = max(best, items[pj].note.velocity)
                l -= 1
            }
            var r = k + 1
            while r < byTime.count {
                let pj = byTime[r]
                if items[pj].note.onsetSec - t > win { break }
                found = true
                best = max(best, items[pj].note.velocity)
                r += 1
            }
            nearbyMax[pi] = best
            hasNeighbor[pi] = found
        }

        let evalOrder = items.indices.sorted { a, b in
            let x = items[a], y = items[b]
            if x.note.velocity != y.note.velocity { return x.note.velocity < y.note.velocity }
            if x.note.onsetSec != y.note.onsetSec { return x.note.onsetSec < y.note.onsetSec }
            if x.note.pitch != y.note.pitch { return x.note.pitch < y.note.pitch }
            return x.idx < y.idx
        }
        var drop = [Bool](repeating: false, count: items.count)
        for pos in evalOrder {
            let qn = items[pos].note
            if !hasNeighbor[pos] { continue }
            let vel = qn.velocity
            if Double(vel) >= velThresh { continue }
            if nearbyMax[pos] - vel < cfg.ghostVelContrast { continue }
            let durSec = max(0.0, qn.offsetSec - qn.onsetSec)
            if qn.durationQuarter > cfg.ghostMaxDurQuarter + 1e-6 { continue }
            if durSec > cfg.ghostMaxDurSec + 1e-6 { continue }
            let bk = beatBucket(qn)
            if beatCounts[bk]! <= 1 { continue }
            let tk = onsetTick(qn), p = qn.pitch
            if p == onsetMax[tk]! || p == onsetMin[tk]! { continue }
            if qn.staff == 1 && p == staffMax[StaffTick(staff: 1, tick: tk)]! { continue }
            if qn.staff == 2 && p == staffMin[StaffTick(staff: 2, tick: tk)]! { continue }
            drop[pos] = true
            beatCounts[bk]! -= 1
        }
        return items.indices.filter { !drop[$0] }.map { items[$0] }
    }

    // MARK: Chord caps

    /// `_harmonic_tone_score` as (total, pitch tie, -index), compared lexicographically.
    private static func harmonicToneScore(_ cand: QuantizedNote, _ idx: Int, anchor: QuantizedNote, selectedPCs: Set<Int>,
                                          refBass: Int, rhSolo: Bool, staff: Int) -> (Double, Int, Int) {
        let novel: Double = selectedPCs.contains(MusicXMLWriter.floorMod(cand.pitch, 12)) ? 0.0 : 10.0
        let rel = MusicXMLWriter.floorMod(cand.pitch - refBass, 12)
        let funcW: Double
        switch rel {
        case 3, 4: funcW = 3.0
        case 10, 11: funcW = 2.5
        case 7: funcW = 2.0
        case 0: funcW = rhSolo ? 2.2 : 1.4
        case 5, 8: funcW = 1.5
        case 2, 9: funcW = 1.2
        default: funcW = 1.0
        }
        let durW = 0.5 * min(cand.durationQuarter, 4.0)
        let velW = 0.3 * (Double(cand.velocity) / 127.0)
        let spanPen = -0.02 * Double(abs(anchor.pitch - cand.pitch))
        let total = novel + funcW + durW + velW + spanPen
        return (total, staff == 1 ? cand.pitch : -cand.pitch, -idx)
    }

    static func capChords(_ items: [Item], _ cfg: Config) -> [Item] {
        if items.isEmpty || !cfg.capChords { return items }
        struct StaffTick: Hashable, Comparable {
            var staff: Int, tick: Int
            static func < (a: StaffTick, b: StaffTick) -> Bool { (a.staff, a.tick) < (b.staff, b.tick) }
        }
        var graceItems: [Item] = []
        var buckets: [StaffTick: [Item]] = [:]
        var globalBass: [Int: Int] = [:]
        var hasLH: Set<Int> = []
        for item in items {
            let qn = item.note
            if qn.isGrace {
                graceItems.append(item)
                continue
            }
            let tk = onsetTick(qn)
            buckets[StaffTick(staff: qn.staff, tick: tk), default: []].append(item)
            if globalBass[tk].map({ qn.pitch < $0 }) ?? true { globalBass[tk] = qn.pitch }
            if qn.staff == 2 { hasLH.insert(tk) }
        }
        var kept: [Int: QuantizedNote] = [:]
        for (idx, qn) in graceItems { kept[idx] = qn }
        let maxSpan = cfg.maxHandSpanSemitones
        let maxV = max(1, cfg.maxVoicesPerStaff)
        let enforceHeldCap = maxV >= 2

        var byStaff: [Int: [(tick: Int, group: [Item])]] = [:]
        for key in buckets.keys.sorted() { byStaff[key.staff, default: []].append((key.tick, buckets[key]!)) }

        for staff in byStaff.keys.sorted() {
            let maxNotes = max(1, staff == 1 ? cfg.maxRHChordNotes : cfg.maxLHChordNotes)
            var activeHeld: [(idx: Int, on: Int, end: Int)] = []
            for (tk, group) in byStaff[staff]! {
                var byPitch: [Int: Item] = [:]
                for (idx, qn) in group {
                    if let prev = byPitch[qn.pitch] {
                        let cur = (qn.durationQuarter, qn.velocity, -qn.voice, -idx)
                        let old = (prev.note.durationQuarter, prev.note.velocity, -prev.note.voice, -prev.idx)
                        if cur > old { byPitch[qn.pitch] = (idx, qn) }
                    } else {
                        byPitch[qn.pitch] = (idx, qn)
                    }
                }
                let uniq = byPitch.values.sorted { ($0.note.pitch, $0.idx) < ($1.note.pitch, $1.idx) }
                if uniq.isEmpty { continue }
                let anchor: Item
                if staff == 1 {
                    anchor = uniq.max { a, b in
                        (a.note.pitch, a.note.durationQuarter, a.note.velocity, -a.idx) < (b.note.pitch, b.note.durationQuarter, b.note.velocity, -b.idx)
                    }!
                } else {
                    anchor = uniq.min { a, b in
                        (a.note.pitch, -a.note.durationQuarter, -a.note.velocity, a.idx) < (b.note.pitch, -b.note.durationQuarter, -b.note.velocity, b.idx)
                    }!
                }
                let anchorPitch = anchor.note.pitch
                var eligible = uniq
                if let maxSpan {
                    let lim = max(0, maxSpan)
                    eligible = staff == 1 ? uniq.filter { anchorPitch - $0.note.pitch <= lim } : uniq.filter { $0.note.pitch - anchorPitch <= lim }
                }

                let newPitches = Set(eligible.map(\.note.pitch))
                var nextActive: [(idx: Int, on: Int, end: Int)] = []
                for h in activeHeld {
                    guard let hq = kept[h.idx] else { continue }
                    let curEnd = h.on + durTick(hq)
                    if curEnd <= tk { continue }
                    if enforceHeldCap && newPitches.contains(hq.pitch) {
                        kept[h.idx] = setDurTicks(hq, max(1, tk - h.on))
                        continue
                    }
                    nextActive.append((h.idx, h.on, curEnd))
                }
                activeHeld = nextActive

                var budget = maxNotes
                var heldPCs: Set<Int> = []
                if enforceHeldCap && !activeHeld.isEmpty {
                    let capNewTarget = min(eligible.count, maxNotes)
                    if activeHeld.count + capNewTarget > maxNotes {
                        let targetHeld = min(activeHeld.count, max(1, maxNotes - min(capNewTarget, max(1, maxNotes / 2))))
                        func rank(_ e: (idx: Int, on: Int, end: Int)) -> (Int, Int, Int, Int) {
                            let hq = kept[e.idx]!
                            let pScore = staff == 1 ? hq.pitch : -hq.pitch
                            let pref = (staff == 1 && hq.voice == 1) || (staff == 2 && hq.voice >= 2) ? 1 : 0
                            return (pref, pScore, e.end - tk, -e.idx)
                        }
                        let ranked = activeHeld.sorted { rank($0) > rank($1) }
                        let keepHeld = Array(ranked.prefix(targetHeld))
                        let excess = ranked.dropFirst(targetHeld)
                        let keepSet = Set(keepHeld.map(\.idx))
                        for h in excess {
                            let hq = kept[h.idx]!
                            var occupied: Set<Int> = []
                            var keptMateSameVoice = false
                            let hVoice = min(maxV, max(1, hq.voice))
                            for (oIdx, oq) in kept where oq.staff == staff && !oq.isGrace && oIdx != h.idx {
                                let os = onsetTick(oq), oe = os + durTick(oq)
                                if os < tk && oe > h.on {
                                    let ov = min(maxV, max(1, oq.voice))
                                    occupied.insert(ov)
                                    if os == h.on && ov == hVoice && keepSet.contains(oIdx) { keptMateSameVoice = true }
                                }
                            }
                            if keptMateSameVoice && occupied.count >= maxV {
                                kept[h.idx] = nil
                            } else {
                                kept[h.idx] = setDurTicks(hq, max(1, tk - h.on))
                            }
                        }
                        activeHeld = keepHeld
                    }
                    budget = max(1, maxNotes - activeHeld.count)
                    heldPCs = Set(activeHeld.compactMap { kept[$0.idx].map { MusicXMLWriter.floorMod($0.pitch, 12) } })
                }

                var selected: [Item]
                if eligible.count <= budget {
                    selected = eligible
                } else {
                    selected = [anchor]
                    var selectedPCs = heldPCs.union([MusicXMLWriter.floorMod(anchorPitch, 12)])
                    var remaining = eligible.filter { $0.idx != anchor.idx }
                    let eligibleMin = eligible.map(\.note.pitch).min()!
                    let refBass = staff == 2 ? eligibleMin : (hasLH.contains(tk) ? globalBass[tk]! : eligibleMin)
                    let rhSolo = staff == 1 && !hasLH.contains(tk)
                    while !remaining.isEmpty && selected.count < budget {
                        var bestPos = 0
                        var bestScore: (Double, Int, Int)?
                        for (pos, c) in remaining.enumerated() {
                            let sc = harmonicToneScore(c.note, c.idx, anchor: anchor.note, selectedPCs: selectedPCs,
                                                       refBass: refBass, rhSolo: rhSolo, staff: staff)
                            if bestScore == nil || sc > bestScore! {
                                bestScore = sc
                                bestPos = pos
                            }
                        }
                        let chosen = remaining.remove(at: bestPos)
                        selected.append(chosen)
                        selectedPCs.insert(MusicXMLWriter.floorMod(chosen.note.pitch, 12))
                    }
                }
                for s in selected {
                    kept[s.idx] = s.note
                    activeHeld.append((s.idx, tk, tk + durTick(s.note)))
                }
            }
        }
        return kept.sorted { $0.key < $1.key }.map { ($0.key, $0.value) }
    }

    // MARK: Voice caps

    /// `_snap_grace_to_tick` with the legacy grid (no `quarter_to_beat`): moves by the grid's first time signature.
    private static func snapGrace(_ g: QuantizedNote, to tick: Int, refByTick: [Int: QuantizedNote],
                                  timeSignature ts: TimeSignature) -> QuantizedNote {
        var out = g
        out.voice = 1
        if let ref = refByTick[tick] {
            out.onsetQuarter = ref.onsetQuarter
            out.onsetBeat = ref.onsetBeat
            out.measure = ref.measure
            out.beatInMeasure = ref.beatInMeasure
            return out
        }
        let q = cleanFloat(Double(tick) / dpq)
        let dq = q - g.onsetQuarter
        var newMeasure = g.measure
        let qpb = max(0.0625, ts.quartersPerBeat)
        let bpb = max(1, ts.beatsPerBar)
        let db = dq / qpb
        var newBib = g.beatInMeasure + db
        if newBib >= Double(bpb) - 1e-4 {
            let stepM = Int(((newBib + 1e-4) / Double(bpb)).rounded(.down))
            newMeasure += stepM
            newBib -= Double(stepM * bpb)
        }
        out.onsetQuarter = q
        out.onsetBeat = cleanFloat(g.onsetBeat + db)
        out.measure = newMeasure
        out.beatInMeasure = cleanFloat(max(0.0, newBib))
        return out
    }

    private static func placeGraceNotes(_ graces: [Item], keptTimedByVoice: [Int: [Item]], maxV: Int,
                                        refByTick: [Int: QuantizedNote], timeSignature: TimeSignature) -> [Item] {
        if graces.isEmpty { return [] }
        var spans: [Int: [(Int, Int)]] = [:]
        for v in 1...maxV {
            spans[v] = (keptTimedByVoice[v] ?? []).map { (onsetTick($0.note), onsetTick($0.note) + durTick($0.note)) }
        }
        var placed: [Item] = []
        for (idx, g) in graces {
            let gt = onsetTick(g)
            let pref = min(maxV, max(1, g.voice))
            let cands = [pref] + (1...maxV).filter { $0 != pref }
            if let v = cands.first(where: { v in !spans[v]!.contains { $0.0 < gt && gt < $0.1 } }) {
                var n = g
                n.voice = v
                placed.append((idx, n))
                continue
            }
            let covering = (1...maxV).flatMap { spans[$0]! }.filter { $0.0 < gt && gt < $0.1 }
            let nearestEnd = covering.map(\.1).min()!
            let nearestStart = covering.map(\.0).max()!
            if 0 < nearestEnd - gt && nearestEnd - gt <= 4 {
                placed.append((idx, snapGrace(g, to: nearestEnd, refByTick: refByTick, timeSignature: timeSignature)))
            } else if 0 < gt - nearestStart && gt - nearestStart <= 4 {
                placed.append((idx, snapGrace(g, to: nearestStart, refByTick: refByTick, timeSignature: timeSignature)))
            }
            // Otherwise a grace note deep inside held notes in every lane is dropped.
        }
        return placed
    }

    static func capVoices(_ items: [Item], _ cfg: Config, timeSignature: TimeSignature) -> [Item] {
        if items.isEmpty { return [] }
        let maxV = max(1, cfg.maxVoicesPerStaff)
        var byStaff: [Int: [Item]] = [:]
        var refByTick: [Int: QuantizedNote] = [:]
        for item in items {
            byStaff[item.note.staff, default: []].append(item)
            if !item.note.isGrace {
                let tk = onsetTick(item.note)
                if refByTick[tk] == nil { refByTick[tk] = item.note }
            }
        }
        func withVoice(_ n: QuantizedNote, _ v: Int) -> QuantizedNote {
            var o = n
            o.voice = v
            return o
        }
        func groupByOnset(_ lane: [Item]) -> (ticks: [Int], groups: [Int: [Item]]) {
            var g: [Int: [Item]] = [:]
            for it in lane { g[onsetTick(it.note), default: []].append(it) }
            return (g.keys.sorted(), g)
        }
        func upperAnchor(_ grp: [Item]) -> QuantizedNote {
            grp.max { a, b in
                (a.note.pitch, durTick(a.note), a.note.velocity, -a.idx) < (b.note.pitch, durTick(b.note), b.note.velocity, -b.idx)
            }!.note
        }
        func lowerAnchor(_ grp: [Item]) -> QuantizedNote {
            grp.min { a, b in
                (a.note.pitch, -durTick(a.note), -a.note.velocity, a.idx) < (b.note.pitch, -durTick(b.note), -b.note.velocity, b.idx)
            }!.note
        }

        var out: [Item] = []
        for staff in byStaff.keys.sorted() {
            let stItems = byStaff[staff]!
            let grace = stItems.filter { $0.note.isGrace }
            let timed = stItems.filter { !$0.note.isGrace }
            if timed.isEmpty {
                out += grace.map { ($0.idx, withVoice($0.note, min(maxV, max(1, $0.note.voice)))) }
                continue
            }
            if maxV == 1 {
                var keptV1: [Item] = []
                let (ticks, groups) = groupByOnset(timed)
                for (k, tk) in ticks.enumerated() {
                    let grp = groups[tk]!
                    let anchor = staff == 1 ? upperAnchor(grp) : lowerAnchor(grp)
                    var target = durTick(anchor)
                    if k + 1 < ticks.count { target = min(target, max(1, ticks[k + 1] - tk)) }
                    for (idx, qn) in grp { keptV1.append((idx, setDurTicks(withVoice(qn, 1), target))) }
                }
                out += keptV1
                out += placeGraceNotes(grace, keptTimedByVoice: [1: keptV1], maxV: 1, refByTick: refByTick, timeSignature: timeSignature)
                continue
            }

            var lanes: [Int: [Item]] = [:]
            for v in 1...maxV { lanes[v] = [] }
            var overflow: [Item] = []
            for (idx, qn) in timed {
                let v = max(1, qn.voice)
                if v <= maxV { lanes[v]!.append((idx, withVoice(qn, v))) } else { overflow.append((idx, qn)) }
            }
            func laneFree(_ v: Int, _ s: Int, _ e: Int) -> Bool {
                for it in lanes[v]! {
                    let ls = onsetTick(it.note), le = ls + durTick(it.note)
                    if ls < e && le > s { return false }
                }
                return true
            }
            func hasExactSlot(_ v: Int, _ s: Int, _ d: Int, _ pitch: Int) -> Bool {
                var matched = false
                for it in lanes[v]! where onsetTick(it.note) == s {
                    if it.note.pitch == pitch { return false }
                    if durTick(it.note) == d { matched = true }
                }
                return matched
            }
            overflow.sort { (onsetTick($0.note), $0.note.pitch, $0.idx) < (onsetTick($1.note), $1.note.pitch, $1.idx) }
            for (idx, qn) in overflow {
                let s = onsetTick(qn), d = durTick(qn), p = qn.pitch
                let pref = maxV == 2 && p < 65 ? [2, 1] : Array(1...maxV)
                var chosen = pref.first { hasExactSlot($0, s, d, p) }
                if chosen == nil { chosen = pref.first { laneFree($0, s, s + d) } }
                let v = chosen ?? pref[0]
                lanes[v]!.append((idx, withVoice(qn, v)))
            }

            // Same-onset groups of unequal durations: move the off-anchor durations to a free lane.
            for vNum in 1...maxV {
                let (ticks, groups) = groupByOnset(lanes[vNum]!)
                var newLane: [Item] = []
                for tk in ticks {
                    let grp = groups[tk]!
                    if Set(grp.map { durTick($0.note) }).count <= 1 {
                        newLane += grp
                        continue
                    }
                    let anchorD: Int
                    if vNum == 1 {
                        anchorD = durTick(grp.max { (a, b) in (a.note.pitch, durTick(a.note), -a.idx) < (b.note.pitch, durTick(b.note), -b.idx) }!.note)
                    } else {
                        anchorD = durTick(grp.min { (a, b) in (a.note.pitch, -durTick(a.note), a.idx) < (b.note.pitch, -durTick(b.note), b.idx) }!.note)
                    }
                    for (idx, qn) in grp {
                        let d = durTick(qn)
                        if d == anchorD {
                            newLane.append((idx, qn))
                            continue
                        }
                        var moved = false
                        for alt in 1...maxV where alt != vNum {
                            if hasExactSlot(alt, tk, d, qn.pitch) || laneFree(alt, tk, tk + d) {
                                lanes[alt]!.append((idx, withVoice(qn, alt)))
                                moved = true
                                break
                            }
                        }
                        if !moved { newLane.append((idx, qn)) }
                    }
                }
                lanes[vNum] = newLane
            }

            // One duration per onset in each lane, trimmed to the next onset.
            var keptByV: [Int: [Item]] = [:]
            for vNum in 1...maxV {
                let (ticks, groups) = groupByOnset(lanes[vNum]!)
                var lane: [Item] = []
                for (k, tk) in ticks.enumerated() {
                    let grp = groups[tk]!
                    let anchor = vNum == 1 ? upperAnchor(grp) : lowerAnchor(grp)
                    var target = durTick(anchor)
                    if k + 1 < ticks.count { target = min(target, max(1, ticks[k + 1] - tk)) }
                    for (idx, qn) in grp { lane.append((idx, setDurTicks(qn, target))) }
                }
                keptByV[vNum] = lane
                out += lane
            }
            out += placeGraceNotes(grace, keptTimedByVoice: keptByV, maxV: maxV, refByTick: refByTick, timeSignature: timeSignature)
        }
        return out.sorted { $0.idx < $1.idx }
    }

    /// `simplify_score_result(result, mode)`.
    static func simplify(_ result: ScoreResult, config cfg: Config) -> ScoreResult {
        if result.notes.isEmpty { return result }
        let ts = result.grid.timeSignature
        var work: [Item] = result.notes.enumerated().map { ($0.offset, $0.element) }
        work = filterGhostNotes(work, cfg)
        work = capVoices(work, cfg, timeSignature: ts)
        if cfg.capChords {
            let capped = capChords(work, cfg)
            let same = capped.count == work.count && zip(capped, work).allSatisfy { $0.idx == $1.idx && $0.note == $1.note }
            if !same { work = capVoices(capped, cfg, timeSignature: ts) }
        }
        var out = result
        out.notes = work.sorted { $0.idx < $1.idx }.map(\.note)
        return out
    }

    static func simplify(_ result: ScoreResult, mode: Mode) -> ScoreResult { simplify(result, config: .preset(mode)) }
}
