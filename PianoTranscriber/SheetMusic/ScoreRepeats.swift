//
//  ScoreRepeats.swift
//  PianoTranscriber
//
//  `scorer/repeats.py` (midi-to-score v0.4.3): finds verbatim repeated sections of an unfolded
//  score (with optional one- or two-bar first and second endings) and describes how the printed,
//  folded score maps to the recording (`repeat_map`). Never changes the notes or the grid.
//
//  Arithmetic follows the Python: integer F1 counts and divisions as written, `L * mean - 0.15 * v`
//  in that order, the coarse cosine matrix as numpy computes it (row norms by pairwise summation,
//  `A @ A.T` through Accelerate's `cblas_dsyrk`, the upper triangle, which is what numpy's matmul
//  calls for a matrix times its own transpose), its diagonals' running sums left to right, and the
//  candidates in the order Python appends them (the DP's tie-breaks depend on it).
//
//  Only the path `build_musicxml_tree(detect_repeats=True)` takes on a fresh result is ported: no
//  cached `repeat_map` in the metadata (the app never has one), default `RepeatConfig`, dynamics on
//  (`max_bar_vel_diff = 28`).
//

import Accelerate
import Foundation

enum ScoreRepeats {
    /// `RepeatConfig` (defaults).
    struct Config: Sendable {
        var minBars = 4
        var maxVoltaBars = 2
        var minMeanNotesPerBar = 2.0
        var minTotalNotesPerPass = 16
        var coarseCosineThresh = 0.85
        var pitchOnsetF1Thresh = 0.90
        var pitchF1Thresh = 0.92
        var minBarPitchF1Thresh = 0.75
        var perStaffF1Thresh = 0.88
        var voltaDistinctF1Max = 0.70
    }

    /// `RepeatSection`, in 1-based unfolded measures (closed ranges).
    struct Section: Sendable, Equatable {
        var pass1: ClosedRange<Int>
        var pass2: ClosedRange<Int>
        var volta1: ClosedRange<Int>?
        var volta2: ClosedRange<Int>?
        /// pitch_onset_f1, pitch_f1, rh_f1, lh_f1, min_bar_f1 (unrounded).
        var pitchOnsetF1: Double
        var pitchF1: Double
        var rhF1: Double
        var lhF1: Double
        var minBarF1: Double
    }

    /// A stretch of the recording played from the printed measures `visual` (`playthrough_timeline`).
    struct Passage: Sendable, Equatable {
        /// 1 for the first time through a repeat (and everything outside repeats), 2 for the second.
        var pass: Int
        var unfolded: ClosedRange<Int>
        var visual: ClosedRange<Int>
        var startSec: Double
        var endSec: Double
    }

    /// One folded repeat as printed (`repeats[i]` of the map).
    struct Repeat: Sendable, Equatable {
        var section: Section
        var visualBody: ClosedRange<Int>
        var visualVolta1: ClosedRange<Int>?
        var visualVolta2: ClosedRange<Int>?
    }

    /// `repeat_map`: how the printed (visual) measures map to the unfolded ones and the recording.
    struct Map: Sendable, Equatable {
        var repeats: [Repeat]
        var timeline: [Passage]
        /// Every unfolded measure's printed measure (both passes of a body map to one).
        var unfoldedToVisual: [Int: Int]
        /// Every printed measure's unfolded measures: two for a repeated body bar (first and second
        /// time), one otherwise.
        var visualToUnfolded: [Int: [Int]]

        var isFolded: Bool { !repeats.isEmpty }
        static let none = Map(repeats: [], timeline: [], unfoldedToVisual: [:], visualToUnfolded: [:])

        /// 2 for an unfolded measure played the second time through a repeat body, 1 otherwise.
        func pass(ofUnfolded m: Int) -> Int {
            repeats.contains { $0.section.pass2.contains(m) } ? 2 : 1
        }
    }

    // MARK: - F1

    /// `_multiset_f1` (exact on integer counts).
    static func multisetF1(_ a: [Int: Int], _ na: Int, _ b: [Int: Int], _ nb: Int) -> Double {
        if na == 0 && nb == 0 { return 1.0 }
        if na == 0 || nb == 0 { return 0.0 }
        let (small, large) = a.count > b.count ? (b, a) : (a, b)
        var inter = 0
        for (p, count) in small {
            if let other = large[p], other != 0 { inter += count < other ? count : other }
        }
        return (2.0 * Double(inter)) / Double(na + nb)
    }

    /// `_pitch_onset_f1`: greedy ±1-slot matching per pitch over sorted slot lists.
    static func pitchOnsetF1(_ a: [Int: [Int]], _ na: Int, _ b: [Int: [Int]], _ nb: Int, tolerance: Int = 1) -> Double {
        if na == 0 && nb == 0 { return 1.0 }
        if na == 0 || nb == 0 { return 0.0 }
        let (small, large) = a.count > b.count ? (b, a) : (a, b)
        var matched = 0
        for (p, sa) in small {
            guard let sb = large[p], !sb.isEmpty else { continue }
            var i = 0, j = 0
            while i < sa.count && j < sb.count {
                let diff = sa[i] - sb[j]
                if -tolerance <= diff && diff <= tolerance {
                    matched += 1
                    i += 1
                    j += 1
                } else if diff < 0 {
                    i += 1
                } else {
                    j += 1
                }
            }
        }
        return (2.0 * Double(matched)) / Double(na + nb)
    }

    // MARK: - Velocity

    /// `(all_mean, top25_mean, rh_mean, lh_mean, mel_top_mean, rh_top_mean)`.
    struct VelocityFeatures {
        var all: Double, top: Double, rh: Double?, lh: Double?, melTop: Double?, rhTop: Double?
    }

    /// `_bar_velocity_features`. Velocities are integers, so every sum here is exact in any order.
    static func velocityFeatures(all: [Double], rh: [Double], lh: [Double], melTop: [Double], rhTop: [Double]) -> VelocityFeatures? {
        let n = all.count
        if n == 0 { return nil }
        let kTop = max(1, (n + 3) / 4)
        let top = all.sorted(by: >).prefix(kTop)
        func mean<C: Collection>(_ c: C) -> Double? where C.Element == Double {
            c.isEmpty ? nil : pythonSum(Array(c)) / Double(c.count)
        }
        return VelocityFeatures(all: pythonSum(all) / Double(n), top: pythonSum(Array(top)) / Double(kTop),
                                rh: mean(rh), lh: mean(lh), melTop: mean(melTop), rhTop: mean(rhTop))
    }

    /// `_bar_vel_pair_exceeds`.
    static func velocityPairExceeds(_ a: VelocityFeatures?, _ b: VelocityFeatures?, threshold: Double) -> Bool {
        guard let a, let b else { return false }
        if abs(a.all - b.all) >= threshold || abs(a.top - b.top) >= threshold { return true }
        for (x, y) in [(a.rh, b.rh), (a.lh, b.lh), (a.melTop, b.melTop), (a.rhTop, b.rhTop)] {
            if let x, let y, abs(x - y) >= threshold { return true }
        }
        return false
    }

    // MARK: - Timestamps

    /// `_compute_measure_timestamps` on the legacy grid (`metadata` carries no `beat_grid_v2`).
    static func measureTimestamps(_ result: ScoreResult, layout: MusicXMLWriter.MeasureLayout) -> (starts: [Int: Double], ends: [Int: Double]) {
        let firstM = layout.firstMeasure, lastM = layout.lastMeasure
        let dpq = Double(MusicXMLWriter.divisionsPerQuarter)
        var boundary: [Int: Double] = [:]
        let firstQPB = pyMax(0.0625, firstM == 1 ? layout.gridQPB(for: 0) : layout.gridQPB(for: firstM))
        var cur = (Double(layout.starts[firstM]!) / dpq) / firstQPB
        boundary[firstM] = cur
        for m in firstM...lastM {
            let quarters = Double(layout.length(m)) / dpq
            let qpb = pyMax(0.0625, layout.gridQPB(for: m))
            cur += quarters / qpb
            boundary[m + 1] = cur
        }
        var starts: [Int: Double] = [:], ends: [Int: Double] = [:]
        for m in firstM...lastM {
            starts[m] = MusicXMLWriter.legacyBeatToSec(result.grid, boundary[m]!)
            ends[m] = MusicXMLWriter.legacyBeatToSec(result.grid, boundary[m + 1]!)
        }
        return (starts, ends)
    }

    // MARK: - Map

    /// `_build_repeat_map_payload`.
    static func map(_ selected: [Section], layout: MusicXMLWriter.MeasureLayout, starts: [Int: Double], ends: [Int: Double]) -> Map {
        let firstM = layout.firstMeasure, lastM = layout.lastMeasure
        var u2v: [Int: Int] = [:]
        var v2u: [Int: [Int]] = [:]
        var repeats: [Repeat] = []
        var timeline: [Passage] = []
        var byStart: [Int: Section] = [:]
        for s in selected { byStart[s.pass1.lowerBound] = s }

        var nextVisual = 1
        if firstM == 0 {
            u2v[0] = 0
            v2u[0] = [0]
        }
        var run: (uStart: Int, vStart: Int, uEnd: Int, vEnd: Int)?
        func flush() {
            if let r = run {
                timeline.append(Passage(pass: 1, unfolded: r.uStart...r.uEnd, visual: r.vStart...r.vEnd,
                                        startSec: starts[r.uStart]!, endSec: ends[r.uEnd]!))
                run = nil
            }
        }
        if firstM == 0 { run = (0, 0, 0, 0) }

        var m = 1
        while m <= lastM {
            guard let rep = byStart[m] else {
                let v = nextVisual
                nextVisual += 1
                u2v[m] = v
                v2u[v] = [m]
                if let r = run { run = (r.uStart, r.vStart, m, v) } else { run = (m, v, m, v) }
                m += 1
                continue
            }
            flush()
            let bodyLength = rep.pass1.count
            let bodyStart = nextVisual
            let bodyEnd = nextVisual + bodyLength - 1
            nextVisual += bodyLength
            for k in 0..<bodyLength {
                let u1 = rep.pass1.lowerBound + k, u2 = rep.pass2.lowerBound + k
                u2v[u1] = bodyStart + k
                u2v[u2] = bodyStart + k
                v2u[bodyStart + k] = [u1, u2]
            }
            var visualVolta1: ClosedRange<Int>?
            if let v1 = rep.volta1 {
                let s = nextVisual
                nextVisual += v1.count
                visualVolta1 = s...(s + v1.count - 1)
                for k in 0..<v1.count {
                    u2v[v1.lowerBound + k] = s + k
                    v2u[s + k] = [v1.lowerBound + k]
                }
            }
            var visualVolta2: ClosedRange<Int>?
            if let v2 = rep.volta2 {
                let s = nextVisual
                nextVisual += v2.count
                visualVolta2 = s...(s + v2.count - 1)
                for k in 0..<v2.count {
                    u2v[v2.lowerBound + k] = s + k
                    v2u[s + k] = [v2.lowerBound + k]
                }
            }
            repeats.append(Repeat(section: rep, visualBody: bodyStart...bodyEnd, visualVolta1: visualVolta1, visualVolta2: visualVolta2))
            timeline.append(Passage(pass: 1, unfolded: rep.pass1, visual: bodyStart...bodyEnd,
                                    startSec: starts[rep.pass1.lowerBound]!, endSec: ends[rep.pass1.upperBound]!))
            if let v1 = rep.volta1, let vv1 = visualVolta1 {
                timeline.append(Passage(pass: 1, unfolded: v1, visual: vv1, startSec: starts[v1.lowerBound]!, endSec: ends[v1.upperBound]!))
            }
            timeline.append(Passage(pass: 2, unfolded: rep.pass2, visual: bodyStart...bodyEnd,
                                    startSec: starts[rep.pass2.lowerBound]!, endSec: ends[rep.pass2.upperBound]!))
            if let v2 = rep.volta2, let vv2 = visualVolta2 {
                timeline.append(Passage(pass: 2, unfolded: v2, visual: vv2, startSec: starts[v2.lowerBound]!, endSec: ends[v2.upperBound]!))
            }
            m = (rep.volta2?.upperBound ?? rep.pass2.upperBound) + 1
        }
        flush()
        return Map(repeats: repeats, timeline: timeline, unfoldedToVisual: u2v, visualToUnfolded: v2u)
    }

    // MARK: - Detection

    private struct Candidate {
        var start: Int
        var end: Int
        var length: Int
        var voltaBars: Int
        var weight: Double
        var section: Section
    }

    private struct ArpSignature: Hashable { var staff: Int, slot: Int, dir: String }

    /// `detect_repeat_sections(result, config, arpeggiate_by_index, max_bar_vel_diff)` on the
    /// writer's input (`result` with rolled chords snapped, and simplified if it is), laid out as
    /// `layout` (`_build_measure_layout(result)`).
    /// `keep` (the app's) can refuse sections the search selected; the map is built from the rest.
    static func detect(_ result: ScoreResult, layout: MusicXMLWriter.MeasureLayout, config: Config = Config(),
                       arpeggiateByIndex: [Int: String]?, maxBarVelocityDiff: Double? = 28.0,
                       keep: ((Section) -> Bool)? = nil) -> Map {
        let firstM = layout.firstMeasure, lastM = layout.lastMeasure
        let (startsSec, endsSec) = measureTimestamps(result, layout: layout)
        let minBars = max(1, config.minBars)
        let maxVolta = max(0, config.maxVoltaBars)
        if lastM < 2 * minBars || result.notes.isEmpty {
            return map([], layout: layout, starts: startsSec, ends: endsSec)
        }
        let numBars = lastM
        let dpqInt = MusicXMLWriter.divisionsPerQuarter
        let dpq = Double(dpqInt)

        // Step 1: structure per measure.
        let tempoByMeasure = MusicXMLWriter.resolveTempoByMeasure(result, layout: layout)
        struct StructSig: Equatable {
            var num: Int, den: Int, qpb: Double, fifths: Int, mode: String, unit: String, dotted: Bool, bpm: Int, sound: String
        }
        var isFullBar = [Bool](repeating: false, count: numBars + 1)
        var structSig = [StructSig?](repeating: nil, count: numBars + 1)
        for m in 1...numBars {
            let ts = layout.timeSignatures[m]!
            let nominal = max(1, MusicXMLWriter.pyRoundInt(ts.quartersPerBar * dpq))
            isFullBar[m] = layout.length(m) == nominal
            let (fifths, mode) = MusicXMLWriter.key(forBar: m - 1, defaultFifths: result.keyFifths, defaultMode: result.keyMode,
                                                    segments: result.keySegments)
            let qpb = layout.tempoQPB(for: m)
            let rawTempo = MusicXMLWriter.clamp(tempoByMeasure[m]!, 5.0, 1200.0)
            let (unit, dotted) = MusicXMLWriter.metronomeBeatUnit(ts, qpb: qpb)
            structSig[m] = StructSig(num: ts.numerator, den: ts.denominator, qpb: pyRoundDigits(qpb, 6), fifths: fifths, mode: mode,
                                     unit: unit, dotted: dotted, bpm: MusicXMLWriter.pyRoundInt(rawTempo),
                                     sound: MusicXMLWriter.formatSoundTempo(beatBPM: rawTempo, qpb: qpb))
        }
        var badBarPref = [Int](repeating: 0, count: numBars + 2)
        var changePref = [Int](repeating: 0, count: numBars + 2)
        for m in 1...numBars {
            badBarPref[m + 1] = badBarPref[m] + (isFullBar[m] ? 0 : 1)
            changePref[m + 1] = changePref[m] + ((m > 1 && structSig[m] != structSig[m - 1]) ? 1 : 0)
        }
        func structurallyUniform(_ s: Int, _ e: Int) -> Bool {
            if badBarPref[e] - badBarPref[s] > 0 { return false }
            if e - s > 1 && changePref[e] - changePref[s + 1] > 0 { return false }
            return true
        }

        // Notes per bar, ties across bar lines.
        var tieCrossesBefore = [Bool](repeating: false, count: numBars + 2)
        var coarse = [Double](repeating: 0, count: numBars * 48)
        var allPitch = [[Int: Int]](repeating: [:], count: numBars + 1)
        var rhPitch = [[Int: Int]](repeating: [:], count: numBars + 1)
        var lhPitch = [[Int: Int]](repeating: [:], count: numBars + 1)
        var slotsByPitch = [[Int: [Int]]](repeating: [:], count: numBars + 1)
        var nAll = [Int](repeating: 0, count: numBars + 1)
        var nRH = [Int](repeating: 0, count: numBars + 1)
        var nLH = [Int](repeating: 0, count: numBars + 1)
        let trackVelocity = maxBarVelocityDiff != nil
        var velAll = [[Double]](repeating: [], count: numBars + 1)
        var velRH = [[Double]](repeating: [], count: numBars + 1)
        var velLH = [[Double]](repeating: [], count: numBars + 1)
        // Slot -> (pitch, velocity), in first-insertion order (values are summed, exactly, in any order).
        var melTop = [[Int: (Int, Double)]](repeating: [:], count: numBars + 1)
        var rhTop = [[Int: (Int, Double)]](repeating: [:], count: numBars + 1)
        var arpSigs = [[ArpSignature: Int]](repeating: [:], count: numBars + 1)

        let totalDivs = layout.totalDivs
        let barEnds = (firstM...numBars).map { layout.ends[$0]! }
        let barStarts = (firstM...numBars).map { layout.starts[$0]! }
        let slotScale = 4.0 / dpq
        func bisectRight(_ a: [Int], _ x: Int) -> Int {
            var lo = 0, hi = a.count
            while lo < hi {
                let mid = (lo + hi) / 2
                if x < a[mid] { hi = mid } else { lo = mid + 1 }
            }
            return lo
        }
        for (index, note) in result.notes.enumerated() where !note.isGrace {
            var on = Int(note.onsetQuarter * dpq + 0.5)
            if on < 0 { on = 0 }
            if on >= totalDivs { continue }
            var dur = Int(note.durationQuarter * dpq + 0.5)
            if dur < 1 { dur = 1 }
            let end = on + dur
            let idxOn = bisectRight(barEnds, on)
            let mOn = firstM + idxOn
            if mOn > numBars { continue }
            if end > barEnds[idxOn] {
                let endClamped = end < totalDivs ? end - 1 : totalDivs - 1
                let mEndClamped = firstM + bisectRight(barEnds, endClamped)
                let bLo = mOn < 0 ? 1 : mOn + 1
                let bHi = mEndClamped > numBars ? numBars : mEndClamped
                if bLo <= bHi {
                    for b in bLo...bHi where on < layout.starts[b]! && layout.starts[b]! < end { tieCrossesBefore[b] = true }
                }
            }
            if mOn < 1 { continue }
            let rel = on - barStarts[idxOn]
            let barLen = (barEnds[idxOn] - barStarts[idxOn]) == 0 ? 1 : barEnds[idxOn] - barStarts[idxOn]
            let pitch = note.pitch, staff = note.staff
            let slot = Int(Double(rel) * slotScale + 0.5)
            let row = (mOn - 1) * 48
            coarse[row + (staff == 2 ? 12 : 0) + MusicXMLWriter.floorMod(pitch, 12)] += 1.0
            coarse[row + 24 + min(11, max(0, MusicXMLWriter.floorDiv(pitch, 12)))] += 1.0
            coarse[row + 36 + min(11, max(0, MusicXMLWriter.floorDiv(rel * 12, barLen)))] += 1.0

            nAll[mOn] += 1
            if trackVelocity {
                let v = Double(note.velocity)
                velAll[mOn].append(v)
                if let prev = melTop[mOn][slot] {
                    if pitch > prev.0 || (pitch == prev.0 && v > prev.1) { melTop[mOn][slot] = (pitch, v) }
                } else {
                    melTop[mOn][slot] = (pitch, v)
                }
                if staff == 2 {
                    velLH[mOn].append(v)
                } else {
                    velRH[mOn].append(v)
                    if let prev = rhTop[mOn][slot] {
                        if pitch > prev.0 || (pitch == prev.0 && v > prev.1) { rhTop[mOn][slot] = (pitch, v) }
                    } else {
                        rhTop[mOn][slot] = (pitch, v)
                    }
                }
            }
            allPitch[mOn][pitch, default: 0] += 1
            slotsByPitch[mOn][pitch, default: []].append(slot)
            if staff == 2 {
                nLH[mOn] += 1
                lhPitch[mOn][pitch, default: 0] += 1
            } else {
                nRH[mOn] += 1
                rhPitch[mOn][pitch, default: 0] += 1
            }
            if let arps = arpeggiateByIndex, let dir = arps[index], dir == "up" || dir == "down" {
                arpSigs[mOn][ArpSignature(staff: staff, slot: slot, dir: dir), default: 0] += 1
            }
        }
        for m in 0...numBars {
            for p in slotsByPitch[m].keys { slotsByPitch[m][p]!.sort() }
        }
        let velocityFeaturesByBar: [VelocityFeatures?] = trackVelocity
            ? (0...numBars).map { b in
                velocityFeatures(all: velAll[b], rh: velRH[b], lh: velLH[b], melTop: melTop[b].values.map(\.1),
                                 rhTop: rhTop[b].values.map(\.1))
            }
            : []
        var prefAll = [Int](repeating: 0, count: numBars + 2)
        var prefRH = [Int](repeating: 0, count: numBars + 2)
        var prefLH = [Int](repeating: 0, count: numBars + 2)
        for m in 1...numBars {
            prefAll[m + 1] = prefAll[m] + nAll[m]
            prefRH[m + 1] = prefRH[m] + nRH[m]
            prefLH[m + 1] = prefLH[m] + nLH[m]
        }

        // Coarse cosine matrix: rows L2-normalised (norm by numpy's pairwise sum of squares), then
        // `coarse @ coarse.T` as numpy computes it (Accelerate `dsyrk`, upper triangle).
        for r in 0..<numBars {
            let squares = (0..<48).map { coarse[r * 48 + $0] * coarse[r * 48 + $0] }
            let norm = numpyPairwiseSum(squares).squareRoot()
            if norm > 1e-12 {
                for c in 0..<48 { coarse[r * 48 + c] /= norm }
            }
        }
        var sim = [Double](repeating: 0, count: numBars * numBars)
        coarse.withUnsafeBufferPointer { a in
            sim.withUnsafeMutableBufferPointer { c in
                cblas_dsyrk(CblasRowMajor, CblasUpper, CblasNoTrans, __LAPACK_int(numBars), 48, 1.0, a.baseAddress, 48, 0.0,
                            c.baseAddress, __LAPACK_int(numBars))
            }
        }

        struct PairMetrics { var po: Double, p: Double, rh: Double, lh: Double }
        var pairCache: [Int: PairMetrics] = [:]
        func pairMetrics(_ m1: Int, _ m2: Int) -> PairMetrics {
            let key = m1 <= m2 ? m1 * (numBars + 2) + m2 : m2 * (numBars + 2) + m1
            if let hit = pairCache[key] { return hit }
            let value = PairMetrics(po: pitchOnsetF1(slotsByPitch[m1], nAll[m1], slotsByPitch[m2], nAll[m2]),
                                    p: multisetF1(allPitch[m1], nAll[m1], allPitch[m2], nAll[m2]),
                                    rh: multisetF1(rhPitch[m1], nRH[m1], rhPitch[m2], nRH[m2]),
                                    lh: multisetF1(lhPitch[m1], nLH[m1], lhPitch[m2], nLH[m2]))
            pairCache[key] = value
            return value
        }

        // Stages 1 and 2.
        var candidatesByEnd: [Int: [Candidate]] = [:]
        let maxLag = numBars / 2
        if minBars <= maxLag {
            for d in minBars...maxLag {
                let diagLength = numBars - d
                if diagLength < minBars { break }
                var diagPref = [Double](repeating: 0, count: diagLength + 1)
                for i in 0..<diagLength { diagPref[i + 1] = diagPref[i] + sim[i * numBars + i + d] }
                for v in 0...maxVolta {
                    let L = d - v
                    if L < minBars { continue }
                    let spanLength = 2 * L + 2 * v
                    let maxS = numBars - spanLength + 1
                    if maxS < 1 { continue }
                    for s0 in 0..<maxS {
                        let meanCos = (diagPref[s0 + L] - diagPref[s0]) / Double(L)
                        guard meanCos >= config.coarseCosineThresh - 1e-12 else { continue }
                        let s = s0 + 1
                        let spanEnd = s + spanLength
                        if !structurallyUniform(s, spanEnd) { continue }
                        let p1End = s + L, p2Start = s + d, p2End = s + d + L
                        if tieCrossesBefore[s] || tieCrossesBefore[p1End] || tieCrossesBefore[p2Start]
                            || tieCrossesBefore[p2End] || tieCrossesBefore[spanEnd] { continue }
                        let n1 = prefAll[p1End] - prefAll[s]
                        let n2 = prefAll[p2End] - prefAll[p2Start]
                        if n1 < config.minTotalNotesPerPass || n2 < config.minTotalNotesPerPass
                            || Double(n1) / Double(L) < config.minMeanNotesPerBar
                            || Double(n2) / Double(L) < config.minMeanNotesPerBar { continue }

                        var sumPO = 0.0, sumP = 0.0, sumRH = 0.0, sumLH = 0.0
                        var minBarP = 1.0
                        var failed = false
                        for k in 0..<L {
                            if arpeggiateByIndex != nil && arpSigs[s + k] != arpSigs[p2Start + k] { failed = true; break }
                            if let maxDiff = maxBarVelocityDiff,
                               velocityPairExceeds(velocityFeaturesByBar[s + k], velocityFeaturesByBar[p2Start + k], threshold: maxDiff) {
                                failed = true
                                break
                            }
                            let pm = pairMetrics(s + k, p2Start + k)
                            if pm.p < config.minBarPitchF1Thresh { failed = true; break }
                            if pm.p < minBarP { minBarP = pm.p }
                            sumPO += pm.po
                            sumP += pm.p
                            sumRH += pm.rh
                            sumLH += pm.lh
                        }
                        if failed { continue }
                        let invL = 1.0 / Double(L)
                        let meanPO = sumPO * invL, meanP = sumP * invL, meanRH = sumRH * invL, meanLH = sumLH * invL
                        if meanPO < config.pitchOnsetF1Thresh { continue }
                        if meanP < config.pitchF1Thresh { continue }
                        let rhMeanN = pyMax(Double(prefRH[p1End] - prefRH[s]) * invL, Double(prefRH[p2End] - prefRH[p2Start]) * invL)
                        let lhMeanN = pyMax(Double(prefLH[p1End] - prefLH[s]) * invL, Double(prefLH[p2End] - prefLH[p2Start]) * invL)
                        if rhMeanN >= config.minMeanNotesPerBar && meanRH < config.perStaffF1Thresh { continue }
                        if lhMeanN >= config.minMeanNotesPerBar && meanLH < config.perStaffF1Thresh { continue }
                        if v > 0 {
                            var voltaSum = 0.0
                            for j in 0..<v { voltaSum += pairMetrics(p1End + j, p2End + j).p }
                            if voltaSum / Double(v) >= config.voltaDistinctF1Max { continue }
                        }
                        let weight = Double(L) * meanP - 0.15 * Double(v) + ((s - 1) % 4 == 0 ? 0.02 : 0.0)
                        let section = Section(pass1: s...(p1End - 1), pass2: p2Start...(p2End - 1),
                                              volta1: v > 0 ? p1End...(p1End + v - 1) : nil,
                                              volta2: v > 0 ? p2End...(p2End + v - 1) : nil,
                                              pitchOnsetF1: meanPO, pitchF1: meanP, rhF1: meanRH, lhF1: meanLH, minBarF1: minBarP)
                        candidatesByEnd[spanEnd, default: []].append(
                            Candidate(start: s, end: spanEnd, length: L, voltaBars: v, weight: weight, section: section))
                    }
                }
            }
        }
        if candidatesByEnd.isEmpty { return map([], layout: layout, starts: startsSec, ends: endsSec) }

        // Stage 3: weighted interval scheduling.
        func tieKeyGreater(_ a: Candidate, _ b: Candidate) -> Bool {
            if a.length != b.length { return a.length > b.length }
            if a.voltaBars != b.voltaBars { return -a.voltaBars > -b.voltaBars }
            if a.section.pitchF1 != b.section.pitchF1 { return a.section.pitchF1 > b.section.pitchF1 }
            if a.section.pitchOnsetF1 != b.section.pitchOnsetF1 { return a.section.pitchOnsetF1 > b.section.pitchOnsetF1 }
            return -a.start > -b.start
        }
        var dp = [Double](repeating: 0, count: numBars + 2)
        var choice = [Candidate?](repeating: nil, count: numBars + 2)
        for e in 2..<(numBars + 2) {
            var bestW = dp[e - 1]
            var best: Candidate?
            for cand in candidatesByEnd[e] ?? [] {
                let w = dp[cand.start] + cand.weight
                if w > bestW + 1e-12 {
                    bestW = w
                    best = cand
                } else if abs(w - bestW) <= 1e-12, let current = best, tieKeyGreater(cand, current) {
                    bestW = w
                    best = cand
                }
            }
            dp[e] = bestW
            choice[e] = best
        }
        var selected: [Section] = []
        var cur = numBars + 1
        while cur > 1 {
            if let c = choice[cur] {
                selected.append(c.section)
                cur = c.start
            } else {
                cur -= 1
            }
        }
        let kept = selected.reversed().filter { keep?($0) ?? true }
        return map(kept, layout: layout, starts: startsSec, ends: endsSec)
    }
}
